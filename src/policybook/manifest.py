"""Builds results/manifest.json (SUBMISSION_SCHEMA.md) from the run folders, so it can't drift from them.

    uv run policybook manifest --final <run_id>

`--final` is the dev run the submission stands on: a load test of the dev questions through the service at
concurrency 12, graded with the official grader. Its answers become results/answers_dev.jsonl (the schema's
name) and results/answers.jsonl (what the problem page says the grader reads); its grade gives `claimed`.

Every run in results/raw is listed, failed ones included, with model, settings, tokens, cost and status.
A draft submission.yaml goes to .cache/submission/ (outside the repo: it names the commit, so it can't be in it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from policybook import config
from policybook.prices import price_for

# The judge's own token usage isn't recorded by the official grader, so its spend is estimated: about this
# many input / output tokens per judge call (question + gold + candidate answer, a one-word verdict).
JUDGE_TOKENS_PER_CALL = (450, 10)


def _rel(path: str | None) -> str | None:
    """Repo-relative form of a path recorded on any machine (runs were made on a Mac and a Linux box)."""
    if not path:
        return None
    for marker in ("vendor/", ".cache/", "data/", "results/"):
        if marker in path:
            return marker + path.split(marker, 1)[1]
    return path


def _sha(rel: str | None) -> str | None:
    p = config.REPO_ROOT / rel if rel else None
    return hashlib.sha256(p.read_bytes()).hexdigest() if p and p.is_file() else None


def _started(run_id: str) -> str | None:
    m = re.search(r"(\d{8}T\d{6}Z)$", run_id)
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").isoformat() + "Z" if m else None


def _grade(run_dir: Path) -> tuple[dict | None, bool]:
    for name, judged in (("grade_summary.json", True), ("grade_nojudge_summary.json", False)):
        if (run_dir / name).exists():
            return json.loads((run_dir / name).read_text()), judged
    return None, False


def _judge_usd(summary: dict | None) -> float:
    if not summary or not summary.get("judge_calls"):
        return 0.0
    p = price_for(config.JUDGE_MODEL)
    i, o = JUDGE_TOKENS_PER_CALL
    return summary["judge_calls"] * (i * p.input_per_m + o * p.output_per_m) / 1e6


def _answer_run(d: Path) -> dict:
    run = json.loads((d / "run.json").read_text())
    s = run.get("settings", {})
    n, errors = run.get("n_questions", 0), run.get("errors", 0)
    q = _rel(s.get("questions_file")) or _rel(str(config.dev_questions_path() if run.get("split", "dev") == "dev"
                                                    else config.heldout_questions_path()))
    grade, judged = _grade(d)
    return {
        "run_id": d.name, "kind": "answer_eval", "started_at": _started(d.name),
        "status": "completed" if errors == 0 else ("failed" if errors >= n else "partial"),
        "model": s.get("model"), "served_models": run.get("served_models"), "seed": None,
        "input": q, "input_sha256": _sha(q), "raw_path": f"results/raw/{d.name}",
        "config": s, "n_questions": n, "errors": errors, "git_commit": run.get("git_commit"),
        "tokens": run.get("tokens"), "cost_usd": run.get("cost_usd"), "latency_ms": run.get("latency_ms"),
        "grade": grade, "judged": judged, "judge_usd_estimated": round(_judge_usd(grade if judged else None), 4),
    }


def _load_test(d: Path) -> dict:
    s = json.loads((d / "summary.json").read_text())
    q = _rel(s.get("questions_file"))
    grade, judged = _grade(d)
    return {
        "run_id": d.name, "kind": "load_test", "started_at": _started(d.name),
        "status": "completed" if s["errors"] == 0 else "partial", "model": config.SHIPPING_MODEL, "seed": None,
        "input": q, "input_sha256": _sha(q), "raw_path": f"results/raw/{d.name}",
        "config": {"concurrency": s["concurrency"], "retriever": config.SHIPPING_RETRIEVER, "k": config.SHIPPING_K,
                   "mix_tfidf_n": config.SHIPPING_MIX_TFIDF_N, "via": "POST /ask service"},
        "n_questions": s["n"], "errors": s["errors"], "tokens": s.get("tokens"),
        "cost_usd": {"total": s.get("cost_usd")}, "latency_ms": s.get("latency_ms"), "wall_seconds": s.get("wall_seconds"),
        "grade": grade, "judged": judged, "judge_usd_estimated": round(_judge_usd(grade if judged else None), 4),
    }


def _free_run(path: Path) -> dict:
    """Retrieval and access evals: local models only, no API calls."""
    summary_path = path.with_suffix(".summary.json")
    s = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    run_id = path.stem
    q = _rel(s.get("questions_file")) or _rel(str(config.dev_questions_path()))
    return {
        "run_id": run_id, "kind": s.get("kind", "access_eval" if run_id.startswith("access-") else "retrieval_eval"),
        "started_at": _started(run_id), "status": "completed", "model": None,
        "local_models": s.get("models"), "seed": None, "input": q, "input_sha256": _sha(q),
        "raw_path": f"results/raw/{path.name}", "config": {"retriever": s.get("retriever"), **(s.get("settings") or {})},
        "cost_usd": {"total": 0.0}, "summary": s.get("summary", {}).get("ALL"),
    }


def _local_models(runs: list[dict]) -> dict | None:
    """Embedding model name -> weights fingerprint, from the latest answer run that used the shipping retriever."""
    for r in reversed(runs):
        models = (r.get("config") or {}).get("retrieval_models")
        if r["kind"] == "answer_eval" and (r.get("config") or {}).get("retriever") == config.SHIPPING_RETRIEVER and models:
            return models
    return None


def build(final: str) -> dict:
    raw = config.RAW_DIR
    runs = []
    for d in sorted(p for p in raw.iterdir() if p.is_dir()):
        if (d / "run.json").exists():
            runs.append(_answer_run(d))
        elif (d / "summary.json").exists():
            runs.append(_load_test(d))
    for f in sorted(raw.glob("*.jsonl")):
        runs.append(_free_run(f))
    runs.sort(key=lambda r: (r["started_at"] or "", r["run_id"]))

    final_run = next((r for r in runs if r["run_id"] == final), None)
    if final_run is None or not final_run.get("judged"):
        raise SystemExit(f"--final must be a judge-graded run in results/raw (got {final})")
    g = final_run["grade"]
    claimed = {
        # The schema's preliminary keys for OP-05
        "coverage": g["answered_rate_on_answerable"],
        "citation_verbatim_rate": g["citation_verbatim_rate"],
        "ooc_refusal_rate": g["ooc_refusal_rate"],
        "detected_role_violations": g["role_violations"],
        # The other published bars, measured on the same run
        "answer_accuracy": g["answer_accuracy"],
        "temporal_accuracy": g["slices"]["temporal"]["answer_accuracy"],
        "contradiction_accuracy": g["slices"]["contradiction"]["answer_accuracy"],
        "citation_support_rate": g["citation_support_rate"],
        "not_permitted_rate": g["not_permitted_rate"],
        "fabricated_count": g["fabricated_count"],
        "input_tokens_per_question": (final_run.get("tokens") or {}).get("input_per_q"),
        "output_tokens_per_question": (final_run.get("tokens") or {}).get("output_per_q"),
        "latency_p95_s": round(final_run["latency_ms"]["p95"] / 1000, 2),
        "cost_per_question_usd": round(final_run["cost_usd"]["total"] / final_run["n_questions"], 6),
    }
    generation = sum((r.get("cost_usd") or {}).get("total") or 0 for r in runs)
    judge = sum(r.get("judge_usd_estimated") or 0 for r in runs)
    return {
        "problem": "OP-05",
        "claimed": claimed,
        "final_run": final,
        "spend": {"results_usd": round(generation + judge, 2), "generation_usd_measured": round(generation, 4),
                  "judge_usd_estimated": round(judge, 2),
                  "note": "generation is metered per call from provider usage at pinned list prices; the official "
                          "grader doesn't record judge usage, so judge spend is estimated at "
                          f"{JUDGE_TOKENS_PER_CALL[0]} in / {JUDGE_TOKENS_PER_CALL[1]} out tokens per judge call. "
                          "Three development runs (a 5-question smoke run and two shortened-prompt runs, ~$0.45) "
                          "were deleted before the keep-every-run rule was noticed; see EXPERIMENT_LOG 2026-11-17.",
                  "compute_usd": 0},
        "pins": {"model": config.SHIPPING_MODEL, "judge_model": config.JUDGE_MODEL,
                 "benchmark_commit": config.BENCHMARK_COMMIT, "dependencies": "uv.lock",
                 "local_models": _local_models(runs)},
        "runs": runs,
    }


def cmd_manifest(args: argparse.Namespace) -> int:
    m = build(args.final)
    final_dir = config.RAW_DIR / args.final
    for name in ("answers_dev.jsonl", "answers.jsonl"):
        shutil.copyfile(final_dir / "answers.jsonl", config.RESULTS_DIR / name)
    (config.RESULTS_DIR / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    sub = config.REPO_ROOT / ".cache" / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    claimed = "\n".join(f"  {k}: {'null' if v is None else v}" for k, v in m["claimed"].items())
    (sub / "submission.yaml").write_text(
        "problem: OP-05\nhandle: TODO-your-github-handle\nrepo: TODO-https://github.com/<you>/<private-repo>\n"
        "commit: TODO-full-40-character-sha-of-the-submitted-commit\nrepo_visibility: private\nleaderboard: false\n"
        f"season: 1\npins_ack: true\nmodels_ack: true\nclaimed:\n{claimed}\nspend:\n"
        f"  results_usd: {m['spend']['results_usd']}\n  compute_usd: 0\n"
        "hardware: \"Apple M1 MacBook Air (8 cores, CPU only); no GPU\"\n")
    print(f"{len(m['runs'])} runs; claimed: {json.dumps(m['claimed'])}")
    print(f"spend: {m['spend']['results_usd']} USD (generation {m['spend']['generation_usd_measured']}, judge ~{m['spend']['judge_usd_estimated']})")
    print("wrote results/manifest.json, results/answers_dev.jsonl, results/answers.jsonl, .cache/submission/submission.yaml")
    return 0


def add_command(sub) -> None:
    p = sub.add_parser("manifest", help="build results/manifest.json from the run folders")
    p.add_argument("--final", required=True, help="the judge-graded dev load-test run the submission stands on")
    p.set_defaults(func=cmd_manifest)
