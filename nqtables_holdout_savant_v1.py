"""Frozen holdout adapter for the existing Savant runner; no training or test tuning.
Prepare/run/status/seal do not read test qrels. Score reads qrels only after seal.
Run from C:\\Projects\\ProbabilisticRetrieval. Existing development files stay unchanged.
"""
from __future__ import annotations
import argparse, collections, contextlib, json, math, os, statistics, time
from pathlib import Path
import nqtables_holdout_local_v1 as h
import nqtables_savant_adaptive_final as s

NAME='test_final_adaptive_v1'
OUT=s.OUT/NAME
ARM=h.ARM
RATIO=.55
LOCAL=h.OUT/'rankings_test.jsonl'
RECEIPT=h.OUT/'LOCAL_COMPLETE.json'
FROZEN=h.OUT/'FROZEN_INPUTS.json'
QUERY=h.DATA/'test_queries.jsonl'
DEV_RANK=h.DEV/'PLAN.json'
K=(1,5,10,20,50,100)

def check(ok,msg): h.check(ok,msg)
def ids(row,method):
    r=[p[0] for p in row['rankings'][method]]
    check(all(type(d) is int and 1<=d<=169898 for d in r) and len(r)==len(set(r)), 'Invalid ranking: '+method)
    return r

def inputs(full=False):
    rec=h.load(RECEIPT); f=h.load(FROZEN)
    h.verify(LOCAL,rec['rankings_sha256']); h.verify(FROZEN,rec['frozen_inputs_sha256']); h.verify(QUERY,rec['test_queries_sha256'])
    check(rec['revision']==h.REV and f['revision']==h.REV and rec['test_qrels_accessed'] is False and rec['api_calls_sent']==0,'Unexpected local provenance')
    check(rec['id_overlap']==rec['normalized_text_overlap']==0,'Holdout overlap')
    check(h.load(h.OUT/'DEV_PARITY.json')['passed'] is True,'Dev parity failed')
    check(f['primary']==h.PRIMARY and f['arm']==ARM and f['input_ratio']==RATIO and f['routing_policy']=='coverage_50' and f['routing_target']==10,'Frozen configuration mismatch')
    if full:
        for p,digest in f['files'].items(): h.verify(p,digest)
    q=dict(h.queries(QUERY,966)); rows={}
    for r in h.lines(LOCAL):
        k=r['qid']; check(k not in rows and q.get(k)==r['query'],'Local query identity mismatch'); rows[k]=r
        check(type(r['deferred']) is bool and r['deferred']==(r['p_hit10']<f['threshold']),'Routing drift')
        check(len(ids(r,h.PRIMARY))>=80,'Too few candidates')
    check(set(rows)==set(q) and len(rows)==rec['local_ranked']==959,'Wrong test ID count')
    check(len(set(q.values()))==rec['unique_exact_texts']==919,'Wrong text grouping')
    check(sum(r['deferred'] for r in rows.values())==rec['deferred_to_savant']==470,'Wrong deferred count')
    return rows,f,rec

def representatives(rows):
    result={}
    for qid in sorted(rows): result.setdefault(rows[qid]['query'],qid)
    return result

def identity(rec):
    return {'local_rankings':rec['rankings_sha256'],'frozen_inputs':rec['frozen_inputs_sha256'],'test_queries':rec['test_queries_sha256'],'adapter':h.sha(Path(__file__)),'local_receipt':h.sha(RECEIPT)}

def prepare():
    check(not OUT.exists(),'Experiment already exists; use status/run, never prepare again')
    rows,f,rec=inputs(True)
    base,v2,v3,v4,*_=s._load_project_modules()
    v4_ident,_,_,_,_,hashes=s.load_frozen_sources()
    check(hashes['script']==h.sha(s.__file__),'Runner mismatch')
    # Dev identity loader verifies the original full-table store via its inherited lock.
    records=[]
    with contextlib.closing(s.connect_ro(v2.STORE)) as store:
        for qid,r in rows.items():
            local=ids(r,h.PRIMARY); top=sorted(local[:80],key=lambda d:(s.sha_bytes(s.enc([qid,d])),d)); arms={}
            if r['deferred']:
                raw,b,stats=s.build_request_wire(store,r['query'],top,s.ARM_SPECS[ARM]); est=s.reserve_tokens(b,RATIO)
                check(est+s.MAX_OUTPUT<=s.CONTEXT_WINDOW,'Estimated context overflow: '+qid)
                arms[ARM]={'wire_sha':s.sha_bytes(raw),'byte_proxy':b,'reserved_in':est,**stats}
            records.append({'qid':qid,'deferred_to_savant':r['deferred'],'ids_top80':top,'local_v5':local,'v6_p_hit1':r['p_hit1'],'v6_p_hit10':r['p_hit10'],'historical_v4':None,'arms':arms})
    p={'experiment':NAME,'created_utc':s.now_utc().isoformat(),'cohort':'official_test','total_queries':len(records),'deferred_queries':470,'accepted_local_queries':489,'routing':{'policy':'coverage_50','target':10,'threshold':f['threshold']},'input_ratio':RATIO,'arms':[ARM],'arm_specs':{ARM:s.ARM_SPECS[ARM]},'hashes':{**hashes,**identity(rec)},'records':records,'text_representatives':representatives(rows),'scoring_protocol':{'unique_text':'exact text, union of qrels, lexicographically first query ID ranking','unique_id':'union of qrels for each ID','original_records':'each original qrel row, one relevant table; multiplicities retained','metrics':'macro recall, hit, MRR@10, nDCG@5/10; binary relevance'},'qrels_accessed':False}
    OUT.mkdir(parents=True,exist_ok=False); s.atomic_json(OUT/'PLAN.json',p); (OUT/'PLAN.sha256').write_text(h.sha(OUT/'PLAN.json'),encoding='ascii')
    print(json.dumps({'experiment':NAME,'total_queries':959,'unique_texts':919,'deferred_queries':470,'accepted_local':489,'max_api_calls':470,'total_byte_proxy':sum(r['arms'][ARM]['byte_proxy'] for r in records if r['deferred_to_savant']),'plan_sha256':h.sha(OUT/'PLAN.json'),'test_qrels_accessed':False,'api_calls_sent':0},indent=2))

def plan_inputs(full=False):
    p,ph=s.load_experiment_plan(OUT); rows,f,rec=inputs(full)
    check(p['cohort']=='official_test' and p['arms']==[ARM] and p['arm_specs']=={ARM:s.ARM_SPECS[ARM]} and p['input_ratio']==RATIO,'Wrong experiment protocol')
    check(all(p['hashes'][k]==v for k,v in identity(rec).items()),'Holdout artifact changed')
    check(p['text_representatives']==representatives(rows),'Text representative drift')
    check(len(p['records'])==len(rows) and {r['qid'] for r in p['records']}==set(rows),'Plan coverage mismatch')
    for r in p['records']:
        qid=r['qid']; local=ids(rows[qid],h.PRIMARY)
        check(r['local_v5']==local and r['deferred_to_savant']==rows[qid]['deferred'] and r['ids_top80']==sorted(local[:80],key=lambda d:(s.sha_bytes(s.enc([qid,d])),d)),'Plan ranking drift')
    return p,ph,rows

def run(args):
    check(not (OUT/'SEALED.json').exists(),'Holdout sealed; no more inference')
    check(not (OUT/'SCORED.json').exists(),'Holdout already scored')
    p,ph,rows=plan_inputs(True)
    # Adapt only the source lookup, in this process. Original runner source, wire,
    # scheduler, locks, journal and response parser remain unchanged.
    original=s.load_frozen_sources; scan=s.scan_all_savant_journals
    def holdout_sources():
        check(not (OUT/'SEALED.json').exists(),'Holdout sealed; no more inference')
        v4_ident,_,_,policy,_,hashes=original()
        check(hashes['v5_rankings']==p['hashes']['v5_rankings'],'Dev reference drift')
        return v4_ident,{q:(r['query'],None,None) for q,r in rows.items()},{q:ids(r,h.PRIMARY) for q,r in rows.items()},policy,{},hashes
    def strict_scan(*a,**kw):
        result=scan(*a,**kw)
        check(not any(j.get('scan_error') for j in result['journals']),'Unreadable Savant journal; do not send')
        return result
    args.experiment=NAME; args.lookahead=32; args.retry_rate_rejected=False; args.skip_exit_cooldown=False
    s.load_frozen_sources=holdout_sources; s.scan_all_savant_journals=strict_scan
    try:
        s.selftest(); s.run_experiment(args)
    finally:
        s.load_frozen_sources=original; s.scan_all_savant_journals=scan

def seal():
    # Only after all planned attempts have terminal states. Failed attempts use
    # local fallback without any label-dependent choice or resend.
    p,ph,rows=plan_inputs(True)
    with s.exclusive_lock(OUT/'RUN.guard'):
        check(not (OUT/'SEALED.json').exists(),'Already sealed; use score')
        with contextlib.closing(s.connect_ro(OUT/'journal.sqlite')) as db:
            check(db.execute("SELECT v FROM meta WHERE k='plan_sha256'").fetchone()==(ph,),'Journal identity mismatch')
            check(db.execute('PRAGMA quick_check').fetchone()==('ok',),'Journal integrity failure')
            calls={q:(a,st,w,rank,u,res,response) for q,a,st,w,rank,u,res,response in db.execute('SELECT qid,arm,status,wire_sha,strict_rank,usage,reserved_in,response FROM calls')}
        check(set(calls)=={r['qid'] for r in p['records'] if r['deferred_to_savant']},'Incomplete or unexpected calls; finish first')
        out=[]; statuses=collections.Counter(); tokens=collections.Counter()
        for r in p['records']:
            q=r['qid']; prefix=[]; state='accepted_local'
            if q in calls:
                a,state,w,rank,u,res,response=calls[q]
                e=r['arms'][ARM]; check(a==ARM and w==e['wire_sha'] and res==e['reserved_in'],'Journal wire/reservation mismatch')
                check(state in ('complete','invalid_response','uncertain','rate_rejected','rejected'),'Nonterminal request')
                if u:
                    usage=json.loads(u); tokens['input']+=usage['prompt_tokens']; tokens['output']+=usage['completion_tokens']; tokens['underestimates']+=int(usage['prompt_tokens']>res)
                else: tokens['unknown_usage']+=1
                if state=='complete':
                    prefix,usage=s.parse_strict_completion(response,r['ids_top80'],'top15'); check(prefix==json.loads(rank) and usage==json.loads(u),'Stored ranking/response mismatch')
            statuses[state]+=1
            local=r['local_v5']; methods={m:ids(rows[q],m)[:100] for m in rows[q]['rankings']}
            methods['adaptive_full_pool']=s.append_tail(prefix,local)[:100]
            methods['adaptive_top80_only']=s.append_tail(prefix,local,set(r['ids_top80']))[:100] if q in calls else local[:100]
            out.append({'qid':q,'query':rows[q]['query'],'status':state,'rankings':methods,'savant_prefix':prefix})
        dst=OUT/'SEALED_RANKINGS.jsonl'; check(not dst.exists(),'Interrupted seal artifact exists; inspect before proceeding')
        tmp=dst.with_suffix('.partial'); check(not tmp.exists(),'Interrupted seal; inspect')
        with tmp.open('x',encoding='utf-8',newline='\n') as f:
            for r in out: f.write(json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n')
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,dst)
        receipt={'plan_sha256':ph,'rankings_sha256':h.sha(dst),'statuses':dict(statuses),'usage':dict(tokens),'qrels_accessed':False,'unique_ids':len(out),'scoring_protocol':p['scoring_protocol']}
        h.save(OUT/'SEALED.json',receipt); print(json.dumps(receipt,indent=2))

def metrics(rank,gold):
    check(gold and len(rank)==len(set(rank)),'Invalid metric inputs')
    pos=[i for i,d in enumerate(rank,1) if d in gold]; out={}
    for k in K:
        n=sum(i<=k for i in pos); out[f'recall@{k}']=n/len(gold); out[f'hit@{k}']=float(n>0)
    out['mrr@10']=1/pos[0] if pos and pos[0]<=10 else 0.
    for k in (5,10): out[f'ndcg@{k}']=sum(1/math.log2(i+1) for i in pos if i<=k)/sum(1/math.log2(i+1) for i in range(1,min(k,len(gold))+1))
    return out

def score_group(cases,rankings,methods):
    return {m:s.avg_metrics([metrics(rankings[q][m],gold) for q,gold in cases]) for m in methods}

def score():
    from huggingface_hub import hf_hub_download
    p,ph,rows=plan_inputs(True); sealed=h.load(OUT/'SEALED.json'); dst=OUT/'SEALED_RANKINGS.jsonl'
    check(sealed['plan_sha256']==ph,'Sealed plan mismatch'); h.verify(dst,sealed['rankings_sha256'])
    if (OUT/'SCORED.json').exists(): print(json.dumps(h.load(OUT/'SCORED.json'),indent=2)); return
    base,*_=s._load_project_modules()
    with contextlib.closing(s.connect_ro(base.OUT/'index.sqlite')) as db:
        mapping=dict(db.execute('SELECT id,did FROM docs'))
    check(len(mapping)==169898 and len(set(mapping.values()))==len(mapping),'Corpus mapping mismatch')
    ranks={r['qid']:{m:[mapping[d] for d in ids_] for m,ids_ in r['rankings'].items()} for r in h.lines(dst)}
    check(set(ranks)==set(rows),'Sealed ranking coverage mismatch')
    methods=sorted(next(iter(ranks.values())))
    check(all(set(r)==set(methods) for r in ranks.values()),'Method coverage mismatch')
    # First test judgment access. All inference outputs are already sealed.
    qp=Path(hf_hub_download(repo_id='ibm-research/NQTablesRetrieval',repo_type='dataset',revision=h.REV,filename='test_qrels.jsonl',local_dir=h.DATA))
    qrels=list(h.lines(qp)); check(len(qrels)==966,'Unexpected qrel record count')
    by_id=collections.defaultdict(set); by_text=collections.defaultdict(set); original=[]
    for r in qrels:
        q,d=r['qid'],r['did']; check(q in rows and isinstance(d,str) and r['score']==1,'Invalid test qrel')
        by_id[q].add(d); by_text[rows[q]['query']].add(d); original.append((q,{d}))
    check(set(by_id)==set(rows) and len(by_text)==919,'Qrel coverage mismatch')
    text=[(p['text_representatives'][t],g) for t,g in by_text.items()]
    report={'revision':h.REV,'plan_sha256':ph,'rankings_sha256':sealed['rankings_sha256'],'qrels_sha256':h.sha(qp),'statuses':sealed['statuses'],'usage':sealed['usage'],'protocol':p['scoring_protocol'],'counts':{'original_qrel_records':966,'unique_ids':len(by_id),'unique_texts':len(by_text),'unique_positive_pairs':sum(map(len,by_id.values())),'multi_positive_ids':sum(len(g)>1 for g in by_id.values()),'multi_positive_texts':sum(len(g)>1 for g in by_text.values()),'missing_positive_pairs':0},'tracks':{'unique_text_919':score_group(text,ranks,methods),'unique_id_959':score_group(list(by_id.items()),ranks,methods),'original_qrel_record_966':score_group(original,ranks,methods)},'api_calls_sent_by_scoring':0}
    corpus=set(mapping.values()); report['counts']['missing_positive_pairs']=sum(d not in corpus for g in by_id.values() for d in g)
    import numpy as np
    rng=np.random.default_rng(42)
    keys=('recall@1','recall@10','recall@50','ndcg@10','mrr@10')
    diff=np.array([[metrics(ranks[q]['adaptive_full_pool'],g)[k]-metrics(ranks[q][h.PRIMARY],g)[k] for k in keys] for q,g in text])
    # Paired query-level bootstrap, on the exact-text deduplicated track only.
    sample=rng.integers(0,len(text),size=(2000,len(text)))
    means=diff[sample].mean(axis=1)
    report['paired_bootstrap_unique_text']={'seed':42,'resamples':2000,'comparison':'adaptive_full_pool minus frozen V5','metrics':{k:{'delta':float(diff[:,i].mean()),'ci95':[float(x) for x in np.quantile(means[:,i],[.025,.975])]} for i,k in enumerate(keys)}}
    h.save(OUT/'SCORED.json',report)
    # Emit compact table while keeping every metric in the JSON report.
    for track,rs in report['tracks'].items():
        print('\n'+track+' (percent):'); print('method                         R@1     R@5    R@10    R@50   R@100  nDCG@10')
        for m,v in sorted(rs.items(),key=lambda x:-x[1]['recall@10']): print(f'{m:28s} '+' '.join(f'{100*v[k]:7.2f}' for k in ('recall@1','recall@5','recall@10','recall@50','recall@100','ndcg@10')))
    print(json.dumps({k:v for k,v in report.items() if k!='tracks'},indent=2)); print('Full report:',OUT/'SCORED.json')

def selftest():
    x=metrics([2,3,1],{1,2}); check(x['recall@1']==.5 and x['hit@1']==1 and x['recall@5']==1 and x['mrr@10']==1,'Metric test failed')
    check(metrics([2],{3})['ndcg@10']==0,'Missing relevance test failed')
    check(representatives({'z':{'query':'same'},'a':{'query':'same'}})=={'same':'a'},'Representative test failed')
    check(s.append_tail([2],[1,2,3])==[2,1,3],'Hybrid test failed'); s.selftest(); print('HOLDOUT ADAPTER SELFTEST PASSED (zero API, zero test access)')

def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='cmd',required=True)
    for c in ('selftest','prepare','status','seal','score'): sub.add_parser(c)
    r=sub.add_parser('run'); r.add_argument('--workers',type=int,default=8); r.add_argument('--max-new',type=int,default=470); r.add_argument('--timeout-seconds',type=int,default=600); r.add_argument('--read-idle-seconds',type=int,default=600); r.add_argument('--until',required=True)
    for flag in ('allow-send','confirmed-free','authorized-research'): r.add_argument('--'+flag,action='store_true')
    a=ap.parse_args(); a.experiment=NAME
    if a.cmd=='selftest': selftest()
    elif a.cmd=='prepare': prepare()
    elif a.cmd=='run': run(a)
    elif a.cmd=='status': s.cmd_status(a)
    elif a.cmd=='seal': seal()
    elif a.cmd=='score': score()
if __name__=='__main__': main()
