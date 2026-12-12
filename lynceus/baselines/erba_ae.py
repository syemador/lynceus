"""The reconstruction autoencoder that Erba et al. attacked ("Constrained Concealment Attacks
against Reconstruction-based Anomaly Detectors in Industrial Control Systems", ACSAC 2020),
reimplemented in numpy without TensorFlow.

Source: github.com/scy-phy/ICS-Evasion-Attacks at commit
56ce09031ed8d480fc2a34313009ba534e7c12ec. The model class is `AEED` in
`Attacked_Model/autoencoder_BATADAL.py` (forked from github.com/rtaormina/aeed, Taormina and
Galelli, J. Water Resour. Plann. Manage. 2018); the attacked model's parameters are in
`Attacked_Model/BATADAL/autoencoder.json` and `autoencoder.h5`; the evaluation notebooks
(`Evaluation/Evaluation BATADAL: ... .ipynb`) call `detect(X, theta, window=3, average=True)`.

What this module reproduces from that code:

- Scaling: a min-max scaler fitted on all training rows; a column that is constant in training
  keeps scale 1, as in scikit-learn's MinMaxScaler.
- Architecture: nI inputs, nH = 3 hidden layers in the encoder and the decoder, compression
  factor cf = 2.5, layer sizes `np.linspace(nI, nI / cf, nH + 1).astype(int)`, so
  43-34-25-17-25-34-43 for the 43 BATADAL readings; tanh on every layer, the output layer
  included; Glorot-uniform weights and zero biases (the Keras defaults stored in the .h5 file).
- Training: a random two-thirds and one-third split of the training rows into training and
  validation (`train_test_split(test_size=0.33)`), mean squared error, Adam with learning rate
  0.001 (Keras defaults: beta1 0.9, beta2 0.999, epsilon 1e-7), batches of 32 in the order of
  the split (`shuffle=False`), up to 500 epochs, early stopping on the validation loss with
  patience 3 and minimum improvement 1e-4, and the learning rate halved after every epoch
  without an improvement of 1e-4 (ReduceLROnPlateau with patience 1).
- Score: the mean squared reconstruction error of an hour over all readings, averaged over a
  rolling window of three hours (`window=3, average=True`).
- The upstream threshold, kept as `Model.theta_upstream`: the 99.5th percentile of the
  per-hour mean squared error on the validation rows.

Differences from the attacked model that a reviewer may notice:

- Threshold: an hour is flagged when its score exceeds `Model.threshold`, set the way
  redteam/blue.py sets its own (highest score on held-out normal data times 1.15), as the
  build plan requires for every baseline; `theta_upstream` is not used for flagging, and
  `baselines.batadal_benchmark` reports the scores under both rules.
- Warm-up: as redteam/blue.py does, `score` leaves out the first 12 hours of a frame.
- Random draws: the split and the initial weights come from `numpy.random.default_rng(seed)`
  instead of scikit-learn's `random_state=42` and Keras's unseeded initializer, and the
  arithmetic is float64 instead of float32, so trained weights differ from the published .h5.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import after_warmup, held_out_threshold, split_normal

N_HIDDEN, COMPRESSION = 3, 2.5
LEARNING_RATE, BETA1, BETA2, EPSILON = 1e-3, 0.9, 0.999, 1e-7
BATCH, MAX_EPOCHS, MIN_DELTA = 32, 500, 1e-4
STOP_PATIENCE, LR_PATIENCE, LR_FACTOR = 3, 1, 0.5
VALIDATION_SHARE, THETA_QUANTILE, SMOOTH_HOURS = 0.33, 0.995, 3


@dataclass
class Model:
    columns: list[str]
    x_min: np.ndarray
    x_scale: np.ndarray
    layers: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    theta_upstream: float = float("nan")
    threshold: float = float("nan")
    epochs: int = 0


def layer_sizes(n_inputs: int, n_hidden: int = N_HIDDEN, compression: float = COMPRESSION
                ) -> list[int]:
    """Input, encoder and decoder sizes, computed as in AutoEncoder.create_model."""
    temp = np.linspace(n_inputs, n_inputs / compression, n_hidden + 1).astype(int)
    return [int(n_inputs)] + [int(v) for v in temp[1:]] + [int(v) for v in temp[:-1][::-1]]


def _forward(layers, x: np.ndarray) -> list[np.ndarray]:
    acts = [x]
    for W, b in layers:
        acts.append(np.tanh(acts[-1] @ W + b))
    return acts


def _mse_rows(layers, x: np.ndarray) -> np.ndarray:
    return ((_forward(layers, x)[-1] - x) ** 2).mean(axis=1)


def _train(x_fit: np.ndarray, x_val: np.ndarray, sizes: list[int], rng: np.random.Generator
           ) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    layers = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        layers.append((rng.uniform(-limit, limit, (fan_in, fan_out)), np.zeros(fan_out)))
    m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in layers]
    v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in layers]
    lr, step = LEARNING_RATE, 0
    best_stop = best_lr = math.inf
    wait_stop = wait_lr = 0
    epoch = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        for start in range(0, len(x_fit), BATCH):
            xb = x_fit[start:start + BATCH]
            acts = _forward(layers, xb)
            grad = 2.0 * (acts[-1] - xb) / xb.size  # d mean((out - x)^2) / d out
            step += 1
            lr_t = lr * math.sqrt(1.0 - BETA2 ** step) / (1.0 - BETA1 ** step)
            for i in range(len(layers) - 1, -1, -1):
                W, b = layers[i]
                dz = grad * (1.0 - acts[i + 1] ** 2)
                gW, gb = acts[i].T @ dz, dz.sum(axis=0)
                grad = dz @ W.T
                (mW, mb), (vW, vb) = m[i], v[i]
                mW, mb = BETA1 * mW + (1 - BETA1) * gW, BETA1 * mb + (1 - BETA1) * gb
                vW, vb = BETA2 * vW + (1 - BETA2) * gW ** 2, BETA2 * vb + (1 - BETA2) * gb ** 2
                m[i], v[i] = (mW, mb), (vW, vb)
                layers[i] = (W - lr_t * mW / (np.sqrt(vW) + EPSILON),
                             b - lr_t * mb / (np.sqrt(vb) + EPSILON))
        val = float(_mse_rows(layers, x_val).mean())
        # EarlyStopping(monitor="val_loss", patience=3, min_delta=1e-4)
        if val < best_stop - MIN_DELTA:
            best_stop, wait_stop = val, 0
        else:
            wait_stop += 1
            if wait_stop >= STOP_PATIENCE:
                break
        # ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, epsilon=1e-4)
        if val < best_lr - MIN_DELTA:
            best_lr, wait_lr = val, 0
        else:
            wait_lr += 1
            if wait_lr >= LR_PATIENCE:
                lr, wait_lr = lr * LR_FACTOR, 0
    return layers, epoch


def fit(normal: list[pd.DataFrame], seed: int, holdout: list[pd.DataFrame] | None = None
        ) -> Model:
    """Scale, split and train on the training frames, then set the threshold on the held-out
    frames (see `baselines.split_normal`)."""
    train, held = split_normal(normal, holdout)
    data = pd.concat(train)
    cols = list(data.columns)
    x = data.to_numpy(dtype=float)
    lo, span = x.min(axis=0), x.max(axis=0) - x.min(axis=0)
    model = Model(cols, lo, np.where(span > 0, 1.0 / np.where(span > 0, span, 1.0), 1.0))
    xs = (x - model.x_min) * model.x_scale
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xs))
    n_val = math.ceil(VALIDATION_SHARE * len(xs))
    x_val, x_fit = xs[order[:n_val]], xs[order[n_val:]]
    model.layers, model.epochs = _train(x_fit, x_val, layer_sizes(len(cols)), rng)
    model.theta_upstream = float(np.quantile(_mse_rows(model.layers, x_val), THETA_QUANTILE))
    model.threshold = held_out_threshold(lambda f: score(model, f), held)
    return model


def score(model: Model, df: pd.DataFrame) -> pd.Series:
    """Three-hour mean of the hourly mean squared reconstruction error, after the warm-up."""
    return after_warmup(lambda d: _score(model, d), df)


def _score(model: Model, df: pd.DataFrame) -> pd.Series:
    xs = (df[model.columns].to_numpy(dtype=float) - model.x_min) * model.x_scale
    err = pd.Series(_mse_rows(model.layers, xs), index=df.index)
    return err.rolling(SMOOTH_HOURS).mean()
