import json
from types import SimpleNamespace as NS

from app.agent import run_agent
from app.logging_utils import read_log
from app.rag import RAGIndex


class FakeClient:
    """Scripted LLM: first asks for the calculator, then answers."""
    def __init__(self, script):
        self.script = list(script)
        self.chat = NS(completions=NS(create=self._create))
        self.calls = 0

    def _create(self, **kw):
        self.calls += 1
        return NS(choices=[NS(message=self.script.pop(0))])


def _index(embed):
    return RAGIndex.from_chunks(["RAG retrieves documents"], [{"source": "d.txt", "section": "S", "chunk_index": 0}], embed)


def test_tool_call_then_answer(embed, tmp_path, monkeypatch):
    monkeypatch.setattr("app.agent.log_query", lambda *a, **k: None)
    tc = NS(id="1", function=NS(name="calculator", arguments=json.dumps({"expression": "15*3"})))
    client = FakeClient([NS(content=None, tool_calls=[tc]), NS(content="It is 45.", tool_calls=None)])
    res = run_agent("what is 15*3?", _index(embed), client=client)
    assert res["answer"] == "It is 45."
    assert res["tool_calls"][0]["result"] == "45"
    assert res["sources"] == ["d.txt"]


def test_bad_tool_args_do_not_crash(embed, monkeypatch):
    monkeypatch.setattr("app.agent.log_query", lambda *a, **k: None)
    tc = NS(id="1", function=NS(name="calculator", arguments="not json"))
    client = FakeClient([NS(content=None, tool_calls=[tc]), NS(content="ok", tool_calls=None)])
    assert run_agent("q", _index(embed), client=client)["answer"] == "ok"


def test_step_limit(embed, monkeypatch):
    monkeypatch.setattr("app.agent.log_query", lambda *a, **k: None)
    tc = NS(id="1", function=NS(name="calculator", arguments='{"expression":"1+1"}'))
    client = FakeClient([NS(content=None, tool_calls=[tc])] * 10)
    res = run_agent("q", _index(embed), client=client)
    assert "couldn't finish" in res["answer"] and client.calls == 4


def test_query_is_logged(embed, tmp_path, monkeypatch):
    log = tmp_path / "q.jsonl"
    import app.agent as agent
    orig = agent.log_query
    monkeypatch.setattr(agent, "log_query", lambda *a, **k: orig(*a, path=log, **k))
    run_agent("hi", _index(embed), client=FakeClient([NS(content="hello", tool_calls=None)]))
    entries = read_log(log)
    assert entries[0]["question"] == "hi" and entries[0]["answer"] == "hello"
