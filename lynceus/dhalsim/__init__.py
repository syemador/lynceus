"""DHALSIM ingest: C-Town emulated with EtherNet/IP traffic, as a second, recorded test set.

DHALSIM (Murillo et al., TU Delft and SUTD) runs the C-Town water network in EPANET and its
control network in Mininet, with PLCs and a SCADA server built on MiniCPS that read tags over
EtherNet/IP with CIP (cpppo). The Zenodo archive holds 53 batches of normal operation and eight
recorded scenarios. This package downloads the archive, reads the CIP tag traffic of its
captures, calibrates the modeled control network of the WNTR cases against the normal batches,
and builds a case set in the shared format under the datasets `dh:` and `dhw:`.

    fetch.py      download with resume and MD5, member extraction, range requests
    enip.py       EtherNet/IP and CIP reader for Read Tag and Write Tag traffic
    plant.py      PLCs, tags, zones, addresses and the plant clock of the emulation
    calibrate.py  packet loss, link delay, jitter and the poll period for NetParams
    detect.py     residual, historian-wire and IP-to-MAC detectors over DHALSIM tags
    cases.py      the case builder
"""
