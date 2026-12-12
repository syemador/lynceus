from types import SimpleNamespace

from lynceus import doctor as D
from lynceus.agents.llm import RoleConfig


class _Answer:
    def __init__(self, content):
        msg = SimpleNamespace(content=content, tool_calls=None)
        resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: resp))


def test_tool_call_smoke_accepts_text_tool_call():
    client = _Answer('<tool_call>{"name": "add", "arguments": {"a": 2, "b": 3}}</tool_call>')
    assert D.tool_call_smoke(client, RoleConfig(model="m")).ok


def test_tool_call_smoke_fails_on_plain_answer():
    check = D.tool_call_smoke(_Answer("5"), RoleConfig(model="m"))
    assert not check.ok and "--jinja" in check.fix


def test_dataset_check_names_the_fetch_command(tmp_path):
    check = D._datasets(tmp_path)
    assert not check.ok and check.fix == "python -m lynceus fetch"
