"""Plumbing tests with a fake model: no network, no cost. These pass before generate.py is written."""

import json

import httpx
import pytest

from policybook import answer_eval, cli, config, generate, llm
from policybook.llm import LLMClient, LLMError
from policybook.prices import cost_usd

MODEL = "gpt-5.4-mini-2026-03-17"


def _ok_response(content="{}", prompt=1000, completion=200, reasoning=50):
    return httpx.Response(200, json={
        "model": MODEL,
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                  "completion_tokens_details": {"reasoning_tokens": reasoning}},
    })


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_cost_counts_reasoning_as_output():
    assert cost_usd(MODEL, 1_000_000, 1_000_000) == pytest.approx(0.75 + 4.50)


def test_unpriced_model_is_rejected():
    with pytest.raises(KeyError):
        LLMClient(model="gpt-5.4-mini", api_key="x")  # alias, not a dated snapshot


def test_client_retries_then_reports_usage_and_cost():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        body = json.loads(request.content)
        assert body["reasoning_effort"] == "none"
        assert "temperature" not in body
        assert body["response_format"]["json_schema"]["strict"] is True
        return httpx.Response(429, json={}) if calls["n"] == 1 else _ok_response('{"a": 1}')

    c = LLMClient(MODEL, reasoning_effort="none", api_key="x", transport=httpx.MockTransport(handler))
    r = c.complete([{"role": "user", "content": "hi"}], response_schema={"type": "object"})
    assert calls["n"] == 2 and r.attempts == 2
    assert (r.input_tokens, r.output_tokens, r.reasoning_tokens) == (1000, 200, 50)
    assert r.cost_usd == pytest.approx(cost_usd(MODEL, 1000, 200))
    assert r.content == '{"a": 1}'


def test_client_does_not_retry_a_bad_request():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, json={"error": "bad"})

    c = LLMClient(MODEL, api_key="x", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError):
        c.complete([{"role": "user", "content": "hi"}])
    assert calls["n"] == 1


def test_client_does_not_retry_when_out_of_credit():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, json={"error": {"message": "You have no credits remaining.",
                                                   "type": "insufficient_quota", "code": "insufficient_quota"}})

    c = LLMClient(MODEL, api_key="x", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError):
        c.complete([{"role": "user", "content": "hi"}])
    assert calls["n"] == 1


def test_client_waits_as_long_as_the_provider_asks(monkeypatch):
    slept = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(llm.random, "uniform", lambda a, b: 0.0)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": {"message": "Rate limit reached ... Please try again in 6s."}})
        return _ok_response()

    c = LLMClient(MODEL, api_key="x", transport=httpx.MockTransport(handler))
    c.complete([{"role": "user", "content": "hi"}])
    assert slept == [6.0]


def test_rate_limiter_spaces_requests(monkeypatch):
    clock = {"t": 100.0}
    slept = []
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(llm.time, "sleep", lambda s: slept.append(s))
    lim = llm.RateLimiter(rpm=10)  # one request every 6 s
    for _ in range(3):
        lim.wait()
    assert slept == [6.0, 12.0]


def test_temperature_is_sent_only_when_set():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return _ok_response()

    LLMClient(MODEL, api_key="x", transport=httpx.MockTransport(handler)).complete([{"role": "user", "content": "hi"}])
    LLMClient(MODEL, api_key="x", temperature=0, transport=httpx.MockTransport(handler)).complete([{"role": "user", "content": "hi"}])
    assert "temperature" not in seen[0]
    assert seen[1]["temperature"] == 0


# ---------- end to end with fakes: answer-eval -> answers.jsonl -> official grader ----------


class FakeLLM:
    def __init__(self, model, reasoning_effort=None, max_output_tokens=2000, rpm=None, temperature=None):
        self.model = model

    def complete(self, messages, response_schema=None):
        return llm.LLMResult(content="{}", model=self.model, input_tokens=900, output_tokens=120,
                             reasoning_tokens=0, cost_usd=cost_usd(self.model, 900, 120),
                             latency_ms=5.0, attempts=1, finish_reason="stop")

    def close(self):
        pass


def _fake_generation(monkeypatch):
    """Always cite the first word-run of the top passage: valid shape, verbatim quote."""
    from policybook.schemas import Citation, Prediction

    monkeypatch.setattr(generate, "build_messages",
                        lambda q, ps, c: ([{"role": "user", "content": q.question}], {f"P{i + 1}": p for i, p in enumerate(ps)}))
    monkeypatch.setattr(generate, "answer_schema", lambda labels=None: None)

    def parse(raw, q, label_map, c):
        top = label_map["P1"]
        quote = " ".join(top.text.split()[:8])
        return Prediction(id=q.id, role=q.role, status="answered", answer=quote,
                          citations=[Citation(doc_id=top.doc_id, section=top.passage_id, quote=quote)])

    monkeypatch.setattr(generate, "parse_reply", parse)


def test_answer_eval_and_grade_end_to_end(monkeypatch, tmp_path, corpus, capsys):
    _fake_generation(monkeypatch)
    monkeypatch.setattr(answer_eval, "LLMClient", FakeLLM)
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setenv("LLM_MODEL", MODEL)

    # TF-IDF keeps this test free of real model downloads; the shipping default adds the embedder.
    assert cli.main(["answer-eval", "--retriever", "tfidf", "--k", "5", "--limit", "6", "--concurrency", "3",
                     "--tag", "test"]) == 0
    (run_dir,) = tmp_path.iterdir()
    answers = [json.loads(l) for l in (run_dir / "answers.jsonl").read_text().splitlines()]
    run = json.loads((run_dir / "run.json").read_text())
    assert len(answers) == 6 and run["errors"] == 0
    assert run["tokens"]["input_per_q"]["max"] == 900  # role-blocked questions skip the model (0 tokens)
    assert run["settings"]["reasoning_effort"] == "none"

    assert cli.main(["grade", "--run", run_dir.name]) == 0
    summary = json.loads((run_dir / "grade_nojudge_summary.json").read_text())
    assert summary["n"] == 6
    assert summary["schema_valid_rate"] == 1.0
    assert summary["citation_verbatim_rate"] == 1.0
    assert summary["role_violations"] == 0

    assert cli.main(["compare", run_dir.name]) == 0


def test_llm_failure_is_counted_as_an_error_not_a_refusal(monkeypatch, tmp_path, corpus):
    _fake_generation(monkeypatch)

    class BrokenLLM(FakeLLM):
        def complete(self, messages, response_schema=None):
            raise LLMError("boom")

    monkeypatch.setattr(answer_eval, "LLMClient", BrokenLLM)
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setenv("LLM_MODEL", MODEL)
    assert cli.main(["answer-eval", "--retriever", "tfidf", "--limit", "2"]) == 0
    (run_dir,) = tmp_path.iterdir()
    run = json.loads((run_dir / "run.json").read_text())
    assert run["errors"] == 2 and run["status_counts"]["error"] == 2


def test_latest_uses_the_run_id_timestamp_not_folder_mtime(monkeypatch, tmp_path):
    import os, time
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    older = tmp_path / "answers-dev-x-none-tfidfk5-20261114T100000Z"
    newer = tmp_path / "answers-dev-x-none-tfidfk5-20261114T110000Z"
    for d in (older, newer):
        d.mkdir()
        (d / "run.json").write_text("{}")
    (older / "gold.jsonl").write_text("")  # grading touched the older run last
    os.utime(older, (time.time() + 60, time.time() + 60))
    assert answer_eval._resolve_runs(["latest"]) == [newer.name]
    assert answer_eval._resolve_runs(["latest:2"]) == [older.name, newer.name]
    assert answer_eval._resolve_runs(["some-run"]) == ["some-run"]
