import json
from types import SimpleNamespace

import openai
import pytest

from lynceus.agents import chat as C
from lynceus.agents.llm import RoleConfig


def test_strip_reasoning():
    assert C.strip_reasoning('<think>plan</think>\n{"a": 1}') == '{"a": 1}'
    assert C.strip_reasoning("stray</think>answer") == "answer"
    assert C.strip_reasoning("answer<think>never closed") == "answer"
    assert C.strip_reasoning(None) == ""


def test_parse_text_tool_calls_json_form():
    text = '<tool_call>\n{"name": "get_alert", "arguments": {"alert_id": "A-1"}}\n</tool_call>'
    rest, calls = C.parse_text_tool_calls(text)
    assert rest == ""
    assert [(c.name, c.arguments, c.error) for c in calls] == [("get_alert", {"alert_id": "A-1"}, None)]


def test_parse_text_tool_calls_xml_form():
    text = ("<tool_call>\n<function=telemetry_window>\n<parameter=dataset>\nbatadal:test\n"
            "</parameter>\n<parameter=hours>\n12\n</parameter>\n</function>\n</tool_call>")
    rest, calls = C.parse_text_tool_calls(text)
    assert rest == ""
    assert calls[0].name == "telemetry_window"
    assert calls[0].arguments == {"dataset": "batadal:test", "hours": 12}


def test_parse_arguments_repairs_fences_and_trailing_commas():
    assert C.parse_arguments('```json\n{"a": 1,}\n```') == ({"a": 1}, None)
    assert C.parse_arguments("{'a': 1}") == ({"a": 1}, None)
    args, err = C.parse_arguments("not json")
    assert args is None and "not valid JSON" in err


def test_fit_messages_elides_oldest_tool_results():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for i in range(3):
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": str(i)}]},
                 {"role": "tool", "tool_call_id": str(i), "content": str(i) * 5000}]
    out = C.fit_messages(msgs, 8000)
    tool = [m["content"] for m in out if m["role"] == "tool"]
    assert tool[0] == C.ELIDED and tool[1] == C.ELIDED and tool[2] == "2" * 5000
    assert out[:2] == msgs[:2]
    assert msgs[3]["content"] == "0" * 5000  # the caller's list is left as it was


class _Capture:
    def __init__(self, failures=0):
        self.kwargs, self.calls, self.failures = None, 0, failures
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        if self.calls <= self.failures:
            err = openai.APIConnectionError.__new__(openai.APIConnectionError)
            Exception.__init__(err, "Connection error.")
            raise err
        self.kwargs = kw
        msg = SimpleNamespace(content="<think>x</think>ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


LOCAL = RoleConfig(model="m", temperature=0.7, top_p=0.8, presence_penalty=1.5, seed=7, max_tokens=4096,
                   extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}})


def test_complete_sends_sampling_and_extra_body():
    client = _Capture()
    reply = C.complete(client, LOCAL, [{"role": "user", "content": "hi"}], None)
    assert reply.content == "ok" and reply.tool_calls == []
    kw = client.kwargs
    assert kw["temperature"] == 0.7 and kw["seed"] == 7 and kw["top_p"] == 0.8
    assert kw["max_tokens"] == 4096
    assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in kw and "tools" not in kw


def test_complete_retries_connection_errors():
    client = _Capture(failures=2)
    reply = C.complete(client, LOCAL, [{"role": "user", "content": "hi"}], None, backoff=0)
    assert reply.content == "ok" and client.calls == 3


def test_complete_gives_up_after_the_last_retry():
    client = _Capture(failures=5)
    with pytest.raises(openai.APIConnectionError):
        C.complete(client, LOCAL, [{"role": "user", "content": "hi"}], None, retries=2, backoff=0)


class _Reply:
    """Answers every request with the same content and structured tool calls."""

    def __init__(self, content="", calls=()):
        tc = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=a))
              for i, (n, a) in enumerate(calls)]
        msg = SimpleNamespace(content=content, tool_calls=tc or None)
        resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: resp))


ALERT = {"type": "function", "function": {"name": "get_alert", "parameters": {"type": "object"}}}
HI = [{"role": "user", "content": "hi"}]


def test_complete_marks_repaired_arguments_and_can_refuse_to_repair():
    client = _Reply(calls=[("get_alert", '{"alert_id": "A-1",}'), ("get_alert", '{"alert_id": "A-2"}')])
    calls = C.complete(client, LOCAL, HI, [ALERT]).tool_calls
    assert [(c.arguments, c.repaired) for c in calls] == [({"alert_id": "A-1"}, True),
                                                          ({"alert_id": "A-2"}, False)]
    calls = C.complete(client, LOCAL, HI, [ALERT], repair=False).tool_calls
    assert calls[0].arguments is None and "not valid JSON" in calls[0].error
    assert (calls[1].arguments, calls[1].repaired) == ({"alert_id": "A-2"}, False)


def test_text_tool_calls_count_as_repaired_only_when_the_request_sent_tools():
    text = '<tool_call>{"name": "get_alert", "arguments": {"alert_id": "A-1"}}</tool_call>'
    with_tools = C.complete(_Reply(text), LOCAL, HI, [ALERT]).tool_calls
    assert [(c.name, c.arguments, c.repaired) for c in with_tools] == [("get_alert", {"alert_id": "A-1"}, True)]
    in_prompt = C.complete(_Reply(text), LOCAL, HI, None).tool_calls  # tools described in the prompt
    assert [(c.name, c.repaired) for c in in_prompt] == [("get_alert", False)]
    refused = C.complete(_Reply(text), LOCAL, HI, [ALERT], repair=False)
    assert refused.tool_calls == [] and refused.text_calls == 1


def test_complete_trims_harder_when_the_server_reports_a_full_context():
    class _Full(_Capture):
        def _create(self, **kw):
            self.calls += 1
            if self.calls == 1:
                err = openai.BadRequestError.__new__(openai.BadRequestError)
                Exception.__init__(err, "the request exceeds the available context size")
                raise err
            self.kwargs = kw
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None))])
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for i in range(4):
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": str(i)}]},
                 {"role": "tool", "tool_call_id": str(i), "content": "x" * 40000}]
    cfg = RoleConfig(model="m", context_tokens=16384 + 8192)
    client = _Full()
    assert C.complete(client, cfg, msgs, None, backoff=0).content == "ok"
    sent = [m["content"] for m in client.kwargs["messages"] if m["role"] == "tool"]
    assert client.calls == 2 and sent.count(C.ELIDED) == 3 and sent[-1] == "x" * 40000


class _Stopped(_Capture):
    def __init__(self, finish):
        super().__init__()
        self.finish = finish

    def _create(self, **kw):
        resp = super()._create(**kw)
        resp.choices[0].finish_reason = self.finish
        return resp


def test_complete_reports_a_reply_cut_off_at_the_answer_limit():
    msgs = [{"role": "user", "content": "hi"}]
    assert C.complete(_Stopped("length"), LOCAL, msgs, None).truncated is True
    assert C.complete(_Stopped("stop"), LOCAL, msgs, None).truncated is False
    assert C.complete(_Capture(), LOCAL, msgs, None).truncated is False


def test_a_fresh_request_turns_off_the_prompt_cache_and_keeps_the_extra_body():
    client = _Capture()
    C.complete(client, LOCAL, [{"role": "user", "content": "hi"}], None, fresh=True)
    assert client.kwargs["extra_body"]["cache_prompt"] is False
    assert client.kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    C.complete(client, LOCAL, [{"role": "user", "content": "hi"}], None)
    assert "cache_prompt" not in client.kwargs["extra_body"]
    assert "cache_prompt" not in LOCAL.extra_body  # the role's settings stay as they were


def test_the_context_reserve_covers_every_configured_answer_limit():
    from lynceus.agents.llm import load_roles
    for role, cfg in load_roles().items():
        assert cfg.max_tokens and cfg.max_tokens <= C._RESERVED_TOKENS, role
