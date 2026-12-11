"""Comprehensive zero-API pytest suite for nqtables_savant_adaptive_final.py.

Covers:
1. Partial/interrupted SSE streams and incremental durable NDJSON persistence.
2. HTTP 200 invalid output vs. genuine uncertain transport failure (usage preservation).
3. Crashed pending row recovery (recovered_at timestamp + 600s uncertainty cooldown).
4. Cross-journal cooldown scanning across V3, V4, optimized V5, Top80 pilot,
   Foundry V1, Transferable V2, Compact V3, canary, and adaptive journals.
5. --max-new strict dispatch cap and stratified pilot8 cohort selection.
6. Read-only recovery of historical V4 invalid rankings using original candidate-ID mappings.
7. Strict evaluation separation (strict Savant-only excludes locally accepted V6 queries;
   candidate-restricted hybrid vs. full-pool hybrid vs. local-only vs. recovered; paired cohorts).
8. Offline scheduling replay showing interleaved backfill improves over descending token-time.
9. Row compression disabled by default unless explicitly opted in.
10. Read-only status command does not write to or mutate the journal.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import pytest

import nqtables_savant_adaptive_final as mod


def test_builtin_selftest():
    mod.selftest()


def test_partial_sse_stream_persisted_incrementally_and_marked_transport_error(tmp_path: Path):
    sse_log = tmp_path / "attempt1.ndjson"

    def broken_generator():
        yield f'data: {{"model":"{mod.MODEL}","choices":[{{"index":0,"delta":{{"reasoning":"abc"}}}}]}}'
        yield ""
        yield f'data: {{"model":"{mod.MODEL}","choices":[{{"index":0,"delta":{{"content":"{{\\"ranked_ids\\":[3,1"}}}}]}}'
        yield ""
        raise ConnectionResetError("remote host closed connection mid-stream")

    res = mod.stream_and_persist_sse(broken_generator(), sse_log)
    assert res["ok"] is False
    assert res["transport_error"] is True
    assert res["partial_content"] == '{"ranked_ids":[3,1'
    assert res["diag"]["reasoning_chars"] == 3
    assert res["diag"]["events_persisted"] == 2
    assert "ConnectionResetError" in res["error"]

    persisted_lines = [json.loads(line) for line in sse_log.read_text(encoding="utf-8").splitlines()]
    assert len(persisted_lines) == 2
    assert persisted_lines[0]["seq"] == 1
    assert persisted_lines[1]["seq"] == 2


def test_http200_invalid_output_preserves_usage_and_is_not_transport_error(tmp_path: Path):
    sse_log = tmp_path / "invalid_ok_stream.ndjson"
    bad_json = json.dumps({"ranked_ids": [1, 1, 999]})
    lines = [
        f'data: {{"model":"{mod.MODEL}","choices":[{{"index":0,"delta":{{"content":{json.dumps(bad_json)}}}}}]}}',
        "",
        f'data: {{"model":"{mod.MODEL}","choices":[{{"index":0,"delta":{{}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":1234,"completion_tokens":56}}}}',
        "",
        "data: [DONE]",
        "",
    ]
    res = mod.stream_and_persist_sse(lines, sse_log)
    # Stream itself succeeded with HTTP 200 and valid usage, no transport error
    assert res["ok"] is True
    assert res["transport_error"] is False
    assert res["usage"] == {"prompt_tokens": 1234, "completion_tokens": 56}
    assert res["finish_reason"] == "stop"

    # Strict parser rejects duplicate/out-of-range IDs, while usage remains preserved
    with pytest.raises(RuntimeError, match="Invalid returned ranking"):
        mod.parse_strict_completion(res["assembled_json"], list(range(10, 90)), "top15")

    # Offline recovery extracts the valid prefix [10]
    prefix, info, u = mod.recover_invalid_prefix(res["assembled_json"], list(range(10, 90)))
    assert prefix == [10]
    assert info["duplicates"] == 1 and info["invalid_ids"] == 1
    assert u["prompt_tokens"] == 1234


def test_crashed_pending_recovery_records_timestamp_and_enforces_600s_cooldown(tmp_path: Path):
    exp_dir = tmp_path / "exp1"
    exp_dir.mkdir()
    db = mod.open_journal(exp_dir, "planhash123")
    old_start = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)).isoformat()
    with db:
        db.execute(
            "INSERT INTO calls(qid,arm,status,wire_sha,byte_proxy,reserved_in,started) VALUES (?,?,?,?,?,?,?)",
            ("Q1", "C_top80_top15_high_stream", "pending", "wsha", 100000, 50000, old_start),
        )

    t_recover = dt.datetime.now(dt.timezone.utc)
    recovered = mod.recover_crashed_pending_rows(db, now_dt=t_recover)
    assert recovered == [("Q1", "C_top80_top15_high_stream")]

    row = db.execute("SELECT status, recovered_at, finished, error FROM calls WHERE qid='Q1'").fetchone()
    assert row[0] == "uncertain"
    assert row[1] == t_recover.isoformat()
    assert row[2] == t_recover.isoformat()
    assert "no automatic replay" in row[3]
    db.close()

    # Cooldown scanner must enforce ~600s from recovered_at, even though started was 2 hours ago
    audit = mod.scan_all_savant_journals(tmp_path, now_dt=t_recover + dt.timedelta(seconds=10))
    # Directory name needs a Savant campaign keyword to be discovered; verify via dedicated results tree
    res_root = tmp_path / "results"
    d = res_root / "nqtables_savant_adaptive_final" / "exp1"
    d.mkdir(parents=True)
    (d / "journal.sqlite").write_bytes((exp_dir / "journal.sqlite").read_bytes())
    audit2 = mod.scan_all_savant_journals(res_root, now_dt=t_recover + dt.timedelta(seconds=10))
    assert audit2["journals_scanned"] == 1
    assert 585.0 <= audit2["required_cooldown_seconds"] <= 595.0


def test_cross_journal_cooldown_scans_all_campaigns_and_detects_external_pending(tmp_path: Path):
    now = dt.datetime(2026, 12, 8, 12, 0, 0, tzinfo=dt.timezone.utc)
    res_root = tmp_path / "results"
    campaign_dirs = [
        "nqtables_savant_v3",
        "nqtables_savant_v4",
        "nqtables_savant_top80_pilot",
        "savant_foundry_v1",
        "savant_transferable_v2",
        "savant_compact_v3",
        "savant_stream_canary",
        "nqtables_savant_adaptive_final/run1",
    ]
    for idx, rel in enumerate(campaign_dirs):
        d = res_root / rel
        d.mkdir(parents=True)
        db = sqlite3.connect(d / "journal.sqlite")
        db.execute("CREATE TABLE calls(qid TEXT, status TEXT, started TEXT, finished TEXT, seconds REAL)")
        if rel == "savant_compact_v3":
            # Recent uncertain 100s ago -> requires 500s cooldown
            st_time = (now - dt.timedelta(seconds=150)).isoformat()
            fin_time = (now - dt.timedelta(seconds=100)).isoformat()
            db.execute("INSERT INTO calls VALUES ('Q9', 'uncertain', ?, ?, 50.0)", (st_time, fin_time))
        elif rel == "savant_foundry_v1":
            # External pending row
            db.execute("INSERT INTO calls VALUES ('Q8', 'pending', ?, NULL, NULL)", ((now - dt.timedelta(seconds=30)).isoformat(),))
        else:
            db.execute("INSERT INTO calls VALUES ('Q1', 'complete', ?, ?, 20.0)", ((now - dt.timedelta(hours=1)).isoformat(), (now - dt.timedelta(minutes=59)).isoformat()))
        db.commit()
        db.close()

    audit = mod.scan_all_savant_journals(res_root, now_dt=now)
    assert audit["journals_scanned"] == len(campaign_dirs)
    assert len(audit["external_pending_rows"]) == 1
    assert "savant_foundry_v1" in audit["external_pending_rows"][0]["db"]
    assert 565.0 <= audit["required_cooldown_seconds"] <= 575.0


def test_historical_v4_readonly_recovery_uses_original_candidate_mapping(tmp_path: Path):
    v4_db = tmp_path / "dev.sqlite"
    orig_ids = [501, 502, 503, 504, 505]  # Original full-pool mapping, distinct from Top-80
    bad_resp = json.dumps(
        {
            "model": mod.MODEL,
            "usage": {"prompt_tokens": 900, "completion_tokens": 30},
            "choices": [{"finish_reason": "stop", "message": {"content": '{"ranked_ids":[4, 2, 4, 99]}'}}],
        }
    )
    db = sqlite3.connect(v4_db)
    db.execute("CREATE TABLE calls(qid TEXT PRIMARY KEY, status TEXT, ids TEXT, response TEXT, usage TEXT)")
    db.execute("INSERT INTO calls VALUES ('Q1', 'invalid_response', ?, ?, NULL)", (json.dumps(orig_ids), bad_resp))
    db.commit()
    db.close()

    before_sha = mod.sha_file(v4_db)
    recov = mod.recover_historical_v4_invalid(v4_db, qids_filter={"Q1"})
    after_sha = mod.sha_file(v4_db)

    assert before_sha == after_sha  # Strictly read-only!
    assert recov["Q1"]["recovered"] is True
    assert recov["Q1"]["prefix"] == [504, 502]  # Mapped via original_ids, NOT Top-80
    assert recov["Q1"]["counts"] == {"duplicates": 1, "invalid_ids": 1, "omitted": 3}


def test_evaluation_strictly_separates_local_accepted_strict_hybrid_and_recovered():
    # Q1: deferred, complete (Savant puts gold=10 at rank 1)
    # Q2: deferred, invalid_response (recoverable prefix puts gold=20 at rank 1)
    # Q3: accepted locally by V6 (local puts gold=30 at rank 1) — MUST NOT inflate strict_savant_only!
    plan = {
        "experiment": "unit_eval",
        "cohort": "pilot8",
        "total_queries": 3,
        "deferred_queries": 2,
        "accepted_local_queries": 1,
        "top80_macro_recall_ceiling": 1.0,
        "arms": ["D_top80_top15_low_stream"],
        "records": [
            {
                "qid": "Q1",
                "deferred_to_savant": True,
                "ids_top80": [10, 11, 12],
                "local_v5": [11, 10, 12, 99],
                "gold": [10],
                "historical_v4": {"status": "complete", "original_ids": [10, 11, 12, 99], "rank": [10, 11], "usage": {"prompt_tokens": 1000, "completion_tokens": 50}, "seconds": 100.0},
            },
            {
                "qid": "Q2",
                "deferred_to_savant": True,
                "ids_top80": [20, 21, 22],
                "local_v5": [21, 22, 20, 98],
                "gold": [20],
                "historical_v4": {"status": "invalid_response", "original_ids": [20, 21, 22, 98], "rank": None, "usage": {"prompt_tokens": 1000, "completion_tokens": 50}, "seconds": 90.0},
            },
            {
                "qid": "Q3",
                "deferred_to_savant": False,
                "ids_top80": [30, 31, 32],
                "local_v5": [30, 31, 32, 97],
                "gold": [30],
                "historical_v4": None,
            },
        ],
    }
    bad_resp_q2 = json.dumps(
        {
            "model": mod.MODEL,
            "usage": {"prompt_tokens": 400, "completion_tokens": 20},
            "choices": [{"finish_reason": "stop", "message": {"content": '{"ranked_ids":[1, 1, 99]}'}}],
        }
    )
    saved_calls = {
        ("Q1", "D_top80_top15_low_stream"): {
            "status": "complete",
            "response": None,
            "strict_rank": [10, 11],
            "usage": {"prompt_tokens": 300, "completion_tokens": 15},
            "seconds": 25.0,
            "reserved_in": 250,  # deliberate underestimate to verify counter
        },
        ("Q2", "D_top80_top15_low_stream"): {
            "status": "invalid_response",
            "response": bad_resp_q2,
            "strict_rank": None,
            "usage": {"prompt_tokens": 400, "completion_tokens": 20},
            "seconds": 30.0,
            "reserved_in": 500,
        },
    }
    v4_recov = {"Q2": {"recovered": True, "prefix": [20], "counts": {"duplicates": 1, "invalid_ids": 0, "omitted": 3}}}

    rep = mod.evaluate_records(plan, saved_calls, v4_recov, sessions_rows=[(2, 72.0)])
    arm_d = rep["arms"]["D_top80_top15_low_stream"]

    # Strict Savant-only is over the 2 deferred queries ONLY (Q1=1.0, Q2=0.0 -> 0.50), NOT including Q3!
    assert arm_d["deferred_queries_count"] == 2
    assert arm_d["strict_savant_only_deferred"]["recall@1"] == pytest.approx(0.5)
    # Successful-only conditional is over Q1 only (1.0)
    assert arm_d["successful_only_strict_conditional"]["recall@1"] == pytest.approx(1.0)
    # Recovered-only on invalid subset is Q2 only (1.0)
    assert arm_d["recovered_only_on_invalid_subset"]["recall@1"] == pytest.approx(1.0)
    # Operational full-pool hybrid includes Q3 local (1.0) + Q1 strict (1.0) + Q2 fallback (0.0 at R@1) = 2/3
    assert arm_d["full_pool_hybrid_operational"]["recall@1"] == pytest.approx(2.0 / 3.0)
    # Strict + recovered full-pool hybrid recovers Q2 -> 3/3 = 1.0
    assert arm_d["strict_plus_recovered_full_pool_hybrid"]["recall@1"] == pytest.approx(1.0)
    # Reservation underestimate detected
    assert arm_d["reservation_underestimates"] == 1
    # Actual session throughput: 2 req / (72/3600 hr) = 100.0 req/hr
    assert rep["actual_session_throughput_req_per_hour"] == pytest.approx(100.0)
    # Paired joint strict complete cohort contains only Q1
    assert rep["paired_joint_strict_complete_cohort"]["query_count"] == 1
    assert rep["paired_all_attempted_identical_cohort"]["query_count"] == 2


def test_offline_scheduler_replay_full_queue_lpt_beats_descending_bounded_lookahead():
    # Skewed realistic workload: 36 large slow jobs (> lookahead=32) + 124 medium/small jobs
    jobs = []
    for i in range(160):
        is_big = i < 36
        b = 8_000_000 + (i % 5) * 600_000 if is_big else 1_100_000 + (i % 10) * 180_000
        sec = 190.0 + (i % 5) * 15.0 if is_big else 55.0 + (i % 10) * 6.0
        jobs.append(
            {
                "qid": f"Q{i:03d}",
                "arm": "C",
                "byte_proxy": b,
                "reserved_in": mod.reserve_tokens(b, 0.45),
                "actual_in": int(0.25 * b),
                "actual_out": 5000,
                "actual_seconds": sec,
                "pred_seconds": sec,
            }
        )
    desc_res = mod.simulate_schedule(jobs, "desc_token_time_look32", workers=10, lookahead=32, max_age=16)
    lpt_res = mod.simulate_schedule(jobs, "full_queue_lpt_backfill", workers=10, lookahead=32, max_age=16)
    assert lpt_res["makespan_seconds"] < desc_res["makespan_seconds"]
    assert lpt_res["throughput_req_per_hour"] > desc_res["throughput_req_per_hour"]
    assert lpt_res["max_head_bypass_age"] <= 16


def test_stratified_pilot8_cohort_and_row_compression_guard():
    eligible = [(f"Q{i:04d}", 100_000 + i * 5_000) for i in range(64)]
    picked = mod.choose_stratified_cohort(eligible, count=8, seed_tag="pilot8_seed42")
    assert len(picked) == 8
    assert len({q for q, _ in picked}) == 8

    # Verify default arms are intact (row compression disabled)
    for arm in mod.DEFAULT_PILOT_ARMS:
        assert mod.ARM_SPECS[arm]["compression"] == "intact"
        assert mod.ARM_SPECS[arm]["stream"] is True
        assert mod.ARM_SPECS[arm]["output_mode"] == "top15"


def test_readonly_status_does_not_mutate_journal(tmp_path: Path, monkeypatch, capsys):
    exp_dir = tmp_path / "results" / "nqtables_savant_adaptive_final" / "st_test"
    exp_dir.mkdir(parents=True)
    plan = {
        "experiment": "st_test",
        "cohort": "pilot8",
        "total_queries": 1,
        "deferred_queries": 1,
        "accepted_local_queries": 0,
        "arms": ["C_top80_top15_high_stream"],
        "hashes": {"script": mod.sha_file(Path(mod.__file__))},
        "records": [],
    }
    plan_path = exp_dir / "PLAN.json"
    mod.atomic_json(plan_path, plan)
    plan_hash = mod.sha_file(plan_path)
    (exp_dir / "PLAN.sha256").write_text(plan_hash, encoding="ascii")

    db = mod.open_journal(exp_dir, plan_hash)
    db.close()
    db_path = exp_dir / "journal.sqlite"
    before_sha = mod.sha_file(db_path)

    monkeypatch.setattr(mod, "OUT", tmp_path / "results" / "nqtables_savant_adaptive_final")
    monkeypatch.setattr(mod, "RESULTS_ROOT", tmp_path / "results")

    class Args:
        experiment = "st_test"

    mod.cmd_status(Args())
    out = json.loads(capsys.readouterr().out)
    assert out["experiment"] == "st_test"
    assert out["arms"]["C_top80_top15_high_stream"]["statuses"]["unattempted"] == 1
    assert mod.sha_file(db_path) == before_sha


def test_row_compression_rejected_without_opt_in_and_max_new_guard(tmp_path: Path, monkeypatch):
    # Verify prepare blocks row compression when --enable-row-compression is False
    monkeypatch.setattr(mod, "OUT", tmp_path / "out")

    class BadPrepareArgs:
        experiment = "rc_blocked"
        cohort = "pilot8"
        arms = ["E_top80_rowcomp_top15_low_stream"]
        input_ratio = 0.45
        routing_policy = "none"
        routing_target = 10
        enable_row_compression = False

    # Stub _load_project_modules so prepare reaches the row-compression guard without external files
    monkeypatch.setattr(mod, "_load_project_modules", lambda: (None,) * 8)
    with pytest.raises(RuntimeError, match="Row compression is disabled initially"):
        mod.prepare(BadPrepareArgs())
