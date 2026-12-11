"""Read-only development audit: top-K prefilter context/ceiling and response recovery.
No API, no changes to prior journals, no test, no model fitting.
"""
import argparse, collections, contextlib, datetime as dt, json, math, statistics
from pathlib import Path
OUT=Path('results/nqtables_prefilter_recovery_audit')

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def read_ranks(path):
    out={}
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip(): continue
            x=json.loads(line); check(x['qid'] not in out,'duplicate qid'); out[x['qid']]=x['rankings']
    return out

def recover(response, ids, model):
    # Require all non-ranking validation conditions from the original parser.
    r=json.loads(response); check(r.get('model')==model,'unexpected model')
    u=r.get('usage'); check(isinstance(u,dict) and all(type(u.get(k)) is int and u[k]>=0 for k in ('prompt_tokens','completion_tokens')),'invalid usage')
    c=r['choices']; check(len(c)==1 and c[0]['finish_reason']=='stop','incomplete completion')
    a=json.loads(c[0]['message']['content'])['ranked_ids']; check(isinstance(a,list),'not an array')
    seen=set(); kept=[]; bad=dup=0
    for x in a:
        if type(x) is not int or not 1<=x<=len(ids): bad+=1; continue
        if x in seen: dup+=1; continue
        seen.add(x); kept.append(ids[x-1])
    check(kept,'no valid IDs')
    check(bad+dup>0,'not a ranking-ID error; no repair')
    return kept,{'duplicates':dup,'invalid_ids':bad,'omitted':len(ids)-len(kept)},u

def tail(prefix,local,ids):
    # Any unreturned positions are hybrid fallback, NOT inferred Savant ranks.
    keep=list(prefix); seen=set(keep); allowed=set(ids)
    for d in local+ids:
        if d in allowed and d not in seen: keep.append(d); seen.add(d)
    check(len(keep)==len(ids) and set(keep)==allowed,'tail mismatch')
    return keep

def selftest():
    ids=[10,20,30,40,50,60]; model='test'
    r={'model':model,'usage':{'prompt_tokens':5,'completion_tokens':2},'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'ranked_ids':[3,1,3,5,99,2,True]})}}]}
    p,a,u=recover(json.dumps(r),ids,model); check(p==[30,10,50,20] and a=={'duplicates':1,'invalid_ids':2,'omitted':2},'repair fixture')
    check(tail(p,[60,40],ids)==[30,10,50,20,60,40],'tail fixture')
    r['choices'][0]['finish_reason']='length'
    try: recover(json.dumps(r),ids,model)
    except RuntimeError: pass
    else: raise RuntimeError('accepted incomplete response')
    print('SOFTWARE SELFTEST PASSED; no corpus or API access',flush=True)

def run():
    import nqtables_savant_v4 as v4
    import nqtables_savant_v2 as wire
    import nqtables_lab_v3 as base
    import nqtables_corpus_adaptive_v2 as v2
    qs,ident=v4.locked(); plan=list(wire.plan_rows(qs,'dev')); expected={q[0] for q in plan}; check(len(plan)==len(expected)==1067,'dev identity')
    p2=v2.OUT/'rankings_dev.jsonl'; r2=base.load(v2.OUT/'RANKER_REPORT.json'); check(base.digest(p2)==r2['dev_rankings_sha256'],'V2 ranking hash')
    p5=Path('results/nqtables_corpus_adaptive_v5'); f5=base.load(p5/'FUSION_REPORT.json'); pp=p5/'rankings_dev.jsonl'; check(base.digest(pp)==f5['rankings_sha256'],'V5 ranking hash')
    primary=f5['selection']['selected']; rr2=read_ranks(p2); rr5=read_ranks(pp); check(set(rr2)==set(rr5)==expected,'local qids mismatch')
    sd=Path('results/nqtables_lossless_serialization_v1'); reports=sorted(sd.glob('SERIALIZATION_REPORT_*.json'),reverse=True); s=None
    for rp in reports:
        t=base.load(rp)
        if t['queries']==1067: s=t; break
    check(s is not None,'full serialization audit missing'); sf=sd/s['rows_file']; check(base.digest(sf)==s['rows_sha256'] and s['source_lock_sha256']==base.digest(v4.OUT/'LOCK.json'),'serialization hash mismatch')
    sizes={r['qid']:r for r in base.load(sf)}; check(set(sizes)==expected,'serialization qids mismatch')
    with contextlib.closing(v4.ro(v4.OUT/'dev.sqlite')) as db:
        db.execute('PRAGMA query_only=ON'); db.execute('BEGIN'); check(db.execute("SELECT v FROM meta WHERE k='lock'").fetchone()==(v4.digest(ident),),'journal lock mismatch')
        saved={qid:(st,h,json.loads(ids),resp,json.loads(rank) if rank else None) for qid,st,h,ids,resp,rank in db.execute('SELECT qid,status,wire_sha,ids,response,ranking FROM calls')}; db.rollback()
    check(set(saved)<=expected,'journal qids mismatch')
    rows=[]; recovery=[]; aggregate=collections.defaultdict(list); repmetrics=collections.defaultdict(list)
    def metric(rank,gold): return v2.metric([(d,0.) for d in rank],gold)
    with contextlib.closing(base.connect(wire.STORE,True)) as store:
        store.execute('PRAGMA query_only=ON')
        for qid,q,gold,rs,ids in plan:
            orig=sizes[qid]; check(orig['candidate_count']==len(ids),'original candidate count')
            baseline=orig['sizes']['baseline']['message_bytes']; origwire=orig['sizes']['baseline']['wire_bytes']
            rankers={'struct_hgb':[d for d,_ in rr2[qid]['struct_hgb']], 'v5_fusion':[d for d,_ in rr5[qid][primary]]}
            detail={'qid':qid,'baseline_message_bytes':baseline,'baseline_wire_bytes':origwire,'arms':{}}
            for name,rank in rankers.items():
                check(len(rank)==len(set(rank)) and len(rank)>0 and all(type(d)==int for d in rank),'local rank invalid')
                for k in (50,80):
                    # Use expanded local pool, not intersection with original three-way Savant pool.
                    selected=rank[:k]; ordered=sorted(selected,key=lambda d:(wire.sha(wire.enc([qid,d])),d)); raw,_=wire.wire(store,q,ordered)
                    body=json.loads(raw); b=sum(len(m['content'].encode('utf-8')) for m in body['messages']); key=f'{name}_top{k}'
                    a={'candidates':len(selected),'message_bytes':b,'wire_bytes':len(raw),'reference_recall_ceiling':len(set(selected)&gold)/len(gold),'reference_hit_ceiling':int(bool(set(selected)&gold)),'original_reference_lost':int(bool(set(ids)&gold) and not bool(set(selected)&gold)),'original_reference_recovered':int(not bool(set(ids)&gold) and bool(set(selected)&gold)),'original_pool_overlap':len(set(selected)&set(ids))}
                    detail['arms'][key]=a; aggregate[key].append(a)
            detail['original_reference_recall_ceiling']=len(set(ids)&gold)/len(gold); detail['original_reference_hit_ceiling']=int(bool(set(ids)&gold)); rows.append(detail)
            if qid in saved:
                st,h,stored,resp,rank=saved[qid]; check(stored==ids and h==orig['baseline_wire_sha256'],'journal wire/order mismatch')
                if st=='invalid_response':
                    # Verify actual original bytes for every recovered response.
                    raw,_=wire.wire(store,q,ids); check(wire.sha(raw)==h,'repair source wire mismatch')
                    item={'qid':qid,'original_status':st,'recovered':False}
                    try: p,info,u=recover(resp,ids,wire.MODEL)
                    except (ValueError,KeyError,TypeError,IndexError,RuntimeError) as e: item['reason']=str(e)
                    else:
                        item.update({'recovered':True,'counts':info,'prefix':p,'hybrid_tail':tail(p,rankers['v5_fusion'],ids),'usage':u})
                        item['metrics']={'strict_no_result':metric([],gold),'local_fallback':metric(rankers['v5_fusion'],gold),'recovered_prefix':metric(p,gold),'hybrid_tail':metric(item['hybrid_tail'],gold)}
                        for n,m in item['metrics'].items(): repmetrics[n].append(m)
                    recovery.append(item)
            if len(rows)%50==0: print('AUDITED',len(rows),'/',len(plan),flush=True)
    total=sum(x['baseline_message_bytes'] for x in rows); totalwire=sum(x['baseline_wire_bytes'] for x in rows)
    arms={}
    for n,a in aggregate.items():
        b=sum(x['message_bytes'] for x in a); w=sum(x['wire_bytes'] for x in a)
        arms[n]={'mean_candidates':statistics.mean(x['candidates'] for x in a),'macro_recall_ceiling':statistics.mean(x['reference_recall_ceiling'] for x in a),'hit_ceiling':statistics.mean(x['reference_hit_ceiling'] for x in a),'message_bytes':b,'wire_bytes':w,'message_byte_reduction':1-b/total,'wire_byte_reduction':1-w/totalwire,'median_query_byte_reduction':statistics.median(1-x['message_bytes']/r['baseline_message_bytes'] for x,r in zip(a,rows)),'queries_original_hit_lost':sum(x['original_reference_lost'] for x in a),'queries_original_miss_recovered':sum(x['original_reference_recovered'] for x in a),'queries_larger':sum(x['message_bytes']>r['baseline_message_bytes'] for x,r in zip(a,rows)),'max_message_bytes':max(x['message_bytes'] for x in a)}
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); OUT.mkdir(parents=True,exist_ok=True); rp=OUT/f'PREFILTER_ROWS_{stamp}.json'; rec=OUT/f'RECOVERY_ROWS_{stamp}.json'; report=OUT/f'AUDIT_{stamp}.json'
    check(not any(p.exists() for p in (rp,rec,report)),'output collision'); base.dump(rp,rows); base.dump(rec,recovery)
    out={'api_calls':0,'queries':len(rows),'status_counts':dict(collections.Counter(x[0] for x in saved.values())),'original':{'message_bytes':total,'wire_bytes':totalwire,'macro_recall_ceiling':statistics.mean(x['original_reference_recall_ceiling'] for x in rows),'hit_ceiling':statistics.mean(x['original_reference_hit_ceiling'] for x in rows)},'prefilter':arms,'recovery':{'invalid_responses':len(recovery),'recoverable':sum(x['recovered'] for x in recovery),'metrics_on_recoverable_only':{n:{k:statistics.mean(m[k] for m in ms) for k in ms[0]} for n,ms in repmetrics.items()}},'rows_file':rp.name,'rows_sha256':base.digest(rp),'recovery_file':rec.name,'recovery_sha256':base.digest(rec),'script_sha256':base.digest(__file__),'limitations':['Exposed dev, no model calls or new ranking predictions. Candidate membership ceiling only, not Savant recall. Different expanded candidate pool; original hashed order preserved for original, new hash order for subset. Byte reductions are not token, cost or latency measurements.','Recovery requires valid JSON, expected model, valid usage and finish_reason stop; removes duplicate and invalid ordinals, retains first occurrence. Tail is local ranking then original hash order for any remaining IDs; not Savant inference.','Original journal unchanged. Recovery averages are conditional on recoverable invalid responses, not full-cohort metrics. No policy selection or deployment.']}
    base.dump(report,out); print(json.dumps(out,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['selftest','all']); a=p.parse_args(); selftest()
    if a.action=='all': run()
if __name__=='__main__': main()
