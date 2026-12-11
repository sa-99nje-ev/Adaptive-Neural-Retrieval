"""Offline copy-forward migration for the frozen adaptive Savant plan.
No network calls. Existing plan, journal and SSE logs remain authoritative history.
Run only after all Savant collectors have stopped. Never resume the source afterward.
"""
from __future__ import annotations
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import nqtables_savant_adaptive_final as runner


def migrate(src: Path, dst: Path, ratio: float, expected_complete: int) -> dict:
    check = runner.check
    check(src.is_dir() and not dst.exists(), 'Source missing or destination already exists')
    plan, old_hash = runner.load_experiment_plan(src)
    check(plan['experiment'] == src.name, 'Source experiment identity mismatch')
    check(plan['cohort'] == 'dev' and plan['arms'] == ['D_top80_top15_low_stream'], 'Unexpected source protocol')
    check(math.isfinite(ratio) and float(plan['input_ratio']) < ratio <= 1.0, 'New ratio must exceed original and be <= 1')
    old_ratio = plan['input_ratio']
    entries = {(r['qid'], a): (r, e) for r in plan['records'] if r['deferred_to_savant'] for a,e in r['arms'].items()}
    check(len(entries) == plan['deferred_queries'] == 522, 'Unexpected deferred count')
    dbpath = src / 'journal.sqlite'
    tmp = None
    try:
        with contextlib.closing(runner.connect_ro(dbpath)) as old:
            old.execute('BEGIN')
            check(old.execute('PRAGMA integrity_check').fetchone() == ('ok',), 'Source journal integrity failure')
            check(old.execute("SELECT v FROM meta WHERE k='plan_sha256'").fetchone() == (old_hash,), 'Source journal/plan mismatch')
            rows = old.execute('SELECT qid,arm,status,wire_sha,byte_proxy,reserved_in,strict_rank,usage,http_status,finish_reason FROM calls').fetchall()
            check(len(rows) == expected_complete, f'Expected {expected_complete} completed rows, found {len(rows)}; inspect status first')
            check(not old.execute('SELECT 1 FROM sessions WHERE finished IS NULL').fetchone(), 'Unfinished session detected')
            attempted = set()
            historic_under = 0
            for q,a,st,h,b,res,rk,u,http,finish in rows:
                key = (q,a)
                check(key in entries and key not in attempted, 'Unexpected historical row')
                rec,e = entries[key]
                check(st == 'complete' and http == 200 and finish == 'stop', f'Noncomplete historical call: {key}')
                check((h,b,res) == (e['wire_sha'],e['byte_proxy'],e['reserved_in']), f'Historical request mismatch: {key}')
                rank = json.loads(rk)
                check(len(rank) == 15 and len(set(rank)) == 15 and set(rank) <= set(rec['ids_top80']), f'Invalid historical rank: {key}')
                usage = runner.extract_valid_usage({'usage':json.loads(u)})
                check(usage is not None, f'Missing historical usage: {key}')
                historic_under += usage['prompt_tokens'] > res
                attempted.add(key)
            count = 0
            for key,(rec,e) in entries.items():
                if key in attempted:
                    continue
                res = runner.reserve_tokens(e['byte_proxy'], ratio)
                check(res >= e['reserved_in'] and res + runner.MAX_OUTPUT <= runner.CONTEXT_WINDOW, f'New reservation exceeds context for {key}')
                e['reserved_in'] = res
                count += 1
            check(count == 522 - expected_complete, 'Remaining count mismatch')
            plan['experiment'] = dst.name
            plan['input_ratio'] = ratio
            plan['reservation_migration'] = {'source_experiment':src.name,'source_plan_sha256':old_hash,'old_ratio':old_ratio,'new_ratio':ratio,'preserved_complete':len(rows),'historical_underestimates':historic_under,'migrated_utc':runner.now_utc().isoformat(),'scope':'Unattempted reservations only; all wire hashes and historical calls unchanged'}
            tmp = Path(tempfile.mkdtemp(prefix='.reservation_migration_',dir=dst.parent))
            runner.atomic_json(tmp/'PLAN.json',plan)
            new_hash = runner.sha_file(tmp/'PLAN.json')
            (tmp/'PLAN.sha256').write_text(new_hash,encoding='ascii')
            with contextlib.closing(sqlite3.connect(tmp/'journal.sqlite')) as new:
                old.backup(new)
                with new:
                    cur = new.execute("UPDATE meta SET v=? WHERE k='plan_sha256' AND v=?", (new_hash,old_hash))
                    check(cur.rowcount == 1,'Copied journal identity mismatch')
                check(new.execute('PRAGMA integrity_check').fetchone() == ('ok',),'Copied journal integrity failure')
                check(new.execute('SELECT qid,arm,status,wire_sha,byte_proxy,reserved_in,strict_rank,usage,http_status,finish_reason FROM calls').fetchall() == rows,'Copied calls differ')
                # Retain the original SSE paths; their files remain in the source experiment.
                new.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            receipt = {'source':str(src),'destination':str(dst),'source_plan_sha256':old_hash,'new_plan_sha256':new_hash,'complete_preserved':len(rows),'unattempted':count,'historical_underestimates':historic_under,'new_ratio':ratio,'api_calls_sent':0,'source_sse_logs_retained':True,'do_not_aggregate_source_and_destination_usage':True}
            runner.atomic_json(tmp/'MIGRATION_RECEIPT.json',receipt)
        check(not dst.exists(), 'Destination appeared during migration')
        os.rename(tmp,dst)
        tmp = None
        return receipt
    finally:
        if tmp is not None:
            shutil.rmtree(tmp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='dev_final_adaptive_v1')
    p.add_argument('--destination',default='dev_final_adaptive_r055_v1')
    p.add_argument('--ratio',type=float,default=0.55)
    p.add_argument('--expected-complete',type=int,default=253)
    a = p.parse_args()
    for name in (a.source,a.destination):
        runner.check(Path(name).name == name and name not in ('','.','..'),'Use simple experiment names')
    src,dst = runner.OUT/a.source, runner.OUT/a.destination
    runner.check(src != dst and src.is_dir() and not dst.exists(),'Invalid source/destination')
    _,_,v3,v4,*_ = runner._load_project_modules()
    with v3.exclusive(),v4.exclusive(),runner.exclusive_lock(src/'RUN.guard'):
        audit = runner.scan_all_savant_journals(runner.RESULTS_ROOT)
        runner.check(not audit['external_pending_rows'] and not any(j.get('scan_error') for j in audit['journals']),'Pending/unreadable campaign journal; abort')
        runner.check(audit['required_cooldown_seconds'] == 0,'Cooldown required; run status before migrating again')
        print(json.dumps(migrate(src,dst,a.ratio,a.expected_complete),indent=2))

if __name__ == '__main__':
    main()
