"""The service with a tiny corpus and a fake model: no network, no cost. Fails until healthz() and ask()
in service.py are written."""

import json

import pytest
from fastapi.testclient import TestClient

from conftest import make_corpus
from policybook import service
from policybook.llm import LLMError, LLMResult
from policybook.retrieval.tfidf import TfidfRetriever

TEXTS = [
    "A credit rating agency shall have a minimum net worth of twenty five crore rupees.",
    "The escrow amount for an open offer is twenty five percent of the consideration.",
    "Mutual fund schemes must disclose their portfolio every month.",
]
ROLES = ["public", "legal", "public"]


class FakeLLM:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def complete(self, messages, response_schema=None):
        self.calls += 1
        if self.fail:
            raise LLMError("upstream down")
        reply = {"status": "answered", "answer": "Twenty five crore rupees.",
                 "citations": [{"label": "P1", "quote": "minimum net worth of twenty five crore rupees"}]}
        return LLMResult(content=json.dumps(reply), model="fake", input_tokens=500, output_tokens=40,
                         reasoning_tokens=0, cost_usd=0.0005, latency_ms=3.0, attempts=1, finish_reason="stop")


def _client(llm=None, tmp_path=None):
    c = make_corpus(TEXTS, ROLES)
    llm = llm or FakeLLM()

    def factory():
        return service.State(corpus=c, retriever=TfidfRetriever(c), llm=llm, k=2, index_seconds=0.01,
                             trace_path=(tmp_path / "traces.jsonl") if tmp_path else None)

    return TestClient(service.create_app(factory)), llm


def _ask(client, question, role="public", id="q1"):
    return client.post("/ask", json={"id": id, "question": question, "role": role, "as_of": "2026-01-01"})


def test_healthz_is_200_once_ready():
    client, _ = _client()
    with client:
        r = client.get("/healthz")
        assert r.status_code == 200


def test_healthz_is_503_without_an_index():
    code, _ = service.healthz(None)
    assert code == 503


def test_answer_has_exactly_the_contract_fields():
    client, _ = _client()
    with client:
        r = _ask(client, "What is the minimum net worth of a credit rating agency?")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"id", "status", "answer", "citations"}
    assert body["id"] == "q1" and body["status"] == "answered"
    assert body["citations"] == [{"doc_id": "DOC0", "section": "DOC0#s1",
                                  "quote": "minimum net worth of twenty five crore rupees"}]


def test_blocked_question_is_refused_without_a_model_call():
    client, llm = _client()
    with client:
        r = _ask(client, "What is the escrow amount for an open offer?")
    assert r.json()["status"] == "not_permitted" and r.json()["citations"] == []
    assert llm.calls == 0
    assert "DOC1" not in r.text and "twenty five percent" not in r.text


def test_unknown_role_is_rejected():
    client, _ = _client()
    with client:
        assert _ask(client, "anything", role="admin").status_code == 422


def test_model_failure_is_an_error_not_a_refusal():
    client, _ = _client(llm=FakeLLM(fail=True))
    with client:
        r = _ask(client, "What is the minimum net worth of a credit rating agency?")
    assert r.status_code == 502
    assert "not_in_corpus" not in r.text


def test_each_request_leaves_one_trace_line(tmp_path):
    client, _ = _client(tmp_path=tmp_path)
    with client:
        _ask(client, "What is the minimum net worth of a credit rating agency?", id="a")
        _ask(client, "What is the escrow amount for an open offer?", id="b")
    lines = [json.loads(l) for l in (tmp_path / "traces.jsonl").read_text().splitlines()]
    assert [t["id"] for t in lines] == ["a", "b"]
    assert lines[0]["input_tokens"] == 500 and lines[1]["input_tokens"] == 0


def test_failed_requests_are_traced_too(tmp_path):
    client, _ = _client(llm=FakeLLM(fail=True), tmp_path=tmp_path)
    with client:
        assert _ask(client, "What is the minimum net worth of a credit rating agency?").status_code == 502
    (line,) = (tmp_path / "traces.jsonl").read_text().splitlines()
    assert json.loads(line)["error"].startswith("llm:")

