"""Offline lossless context serialization audit for the locked NQ-Tables Savant V4 pipeline.
No requests, no writes to previous results, no test data, no new model training.
Byte/character measurements are NOT provider token counts or ranking results.
"""
from __future__ import annotations
import argparse, collections, contextlib, datetime as dt, hashlib, json, math, sqlite3, statistics
from pathlib import Path

OUT = Path('results/nqtables_lossless_serialization_v1')
NOTE = (' Input encoding: the user JSON contains query, schemas (ordered arrays of field names), '
        'and candidates as arrays [id, schema_index, values]. schema_index is zero-based. '
        'Reconstruct each table by pairing schemas[schema_index] with values in order. '
        'All original table fields and nested values are preserved. Return the original candidate id, '
        'not the schema_index or the array position.')

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def encode(obj, ascii=False):
    return json.dumps(obj, ensure_ascii=ascii, separators=(',', ':'), allow_nan=False)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def pack(obj):
    require(list(obj)==['query','candidates'], 'Unexpected user payload schema')
    schemas, indices, candidates = [], {}, []
    for c in obj['candidates']:
        require(list(c)==['id','table'] and type(c['id']) is int and isinstance(c['table'],dict), 'Unexpected candidate schema')
        table=c['table']; keys=tuple(table)
        if keys not in indices:
            indices[keys]=len(schemas); schemas.append(list(keys))
        candidates.append([c['id'], indices[keys], list(table.values())])
    return {'query':obj['query'], 'schemas':schemas, 'candidates':candidates}

def unpack(obj):
    require(list(obj)==['query','schemas','candidates'], 'Unexpected packed schema')
    candidates=[]
    for cid, ix, values in obj['candidates']:
        require(type(ix) is int and 0<=ix<len(obj['schemas']), 'Bad schema index')
        keys=obj['schemas'][ix]
        require(len(keys)==len(values)==len(set(keys)), 'Bad schema fields')
        candidates.append({'id':cid,'table':dict(zip(keys,values))})
    return {'query':obj['query'],'candidates':candidates}

def variants(raw):
    baseline=json.loads(raw)
    require(len(baseline['messages'])==2 and [m['role'] for m in baseline['messages']]==['system','user'],'Unexpected message schema')
    original=baseline['messages'][1]['content']; obj=json.loads(original)
    require(isinstance(obj['query'],str) and len(obj['candidates'])>0,'Unexpected query')
    require([c['id'] for c in obj['candidates']]==list(range(1,len(obj['candidates'])+1)),'Unexpected ordinal mapping')
    result={}
    for name,text,system in [
        ('baseline',original,baseline['messages'][0]['content']),
        ('compact_utf8',encode(obj),baseline['messages'][0]['content']),
        ('schema_factored_utf8',encode(pack(obj)),baseline['messages'][0]['content']+NOTE)
    ]:
        body={**baseline,'messages':[{'role':'system','content':system},{'role':'user','content':text}]}
        wire=raw if name=='baseline' else encode(body).encode('utf-8')
        decoded=json.loads(json.loads(wire)['messages'][1]['content'])
        if name=='schema_factored_utf8': decoded=unpack(decoded)
        # ASCII canonical encoding checks string contents, types, nulls, array and object order.
        require(encode(decoded,True)==encode(obj,True),f'{name} roundtrip mismatch')
        require({k:v for k,v in json.loads(wire).items() if k!='messages'}=={k:v for k,v in baseline.items() if k!='messages'},'Request parameters changed')
        result[name]={'user_bytes':len(text.encode('utf-8')), 'message_bytes':len(text.encode('utf-8'))+len(system.encode('utf-8')), 'message_chars':len(text)+len(system),'wire_bytes':len(wire)}
    return result, len(obj['candidates'])

def selftest():
    # Artificial inputs are software-only checks, never experimental observations.
    obj={'query':'A\\n € 😀','candidates':[{'id':1,'table':{'title':'日本語','text':'a\n"b','cells':[[None,True,1,1.0,'']],'meta_data':{'x':[1,2]}}},{'id':2,'table':{'text':'é','title':'abc','extra':[]}}]}
    raw=encode({'model':'test','messages':[{'role':'system','content':'rank'},{'role':'user','content':encode(obj,True)}],'stream':False}).encode()
    result,n=variants(raw); require(n==2 and len(result)==3,'Selftest failure')
    print('Software roundtrip selftest passed; no API or corpus access.')

def summarize(rows):
    result={}
    for name in ('baseline','compact_utf8','schema_factored_utf8'):
        metrics={}
        for key in ('user_bytes','message_bytes','message_chars','wire_bytes'):
            before=[x['sizes']['baseline'][key] for x in rows]; after=[x['sizes'][name][key] for x in rows]
            reduction=[1-a/b for a,b in zip(after,before)]
            metrics[key]={'total':sum(after),'baseline_total':sum(before),'aggregate_fraction_reduced':1-sum(after)/sum(before),'median_query_fraction_reduced':statistics.median(reduction),'queries_smaller':sum(a<b for a,b in zip(after,before)),'queries_larger':sum(a>b for a,b in zip(after,before))}
        result[name]=metrics
    return result

def audit(limit):
    # Imports only in audit; use the exact locked source and wire builder, not guessed corpus layout.
    import nqtables_savant_v4 as v4
    import nqtables_savant_v2 as v2
    import nqtables_lab_v3 as base
    qs, ident=v4.locked()
    # Deterministic label-free query selection, independent of Savant status or performance.
    plan=list(v2.plan_rows(qs,'dev')); require(len(plan)==1067 and len({x[0] for x in plan})==1067,'Unexpected development population')
    plan=sorted(plan,key=lambda x:(sha(x[0].encode()),x[0])); plan=plan[:limit] if limit else plan
    require(plan,'No queries')
    with contextlib.closing(v4.ro(v4.OUT/'dev.sqlite')) as journal:
        journal.execute('PRAGMA query_only=ON')
        journal.execute('BEGIN')
        require(journal.execute("SELECT v FROM meta WHERE k='lock'").fetchone()==(v4.digest(ident),),'Journal lock mismatch')
        hashes=dict(journal.execute('SELECT qid,wire_sha FROM calls'))
        journal.rollback()
    rows=[]; verified=0
    with contextlib.closing(base.connect(v2.STORE,True)) as store:
        store.execute('PRAGMA query_only=ON')
        for qid,q,_,_,ids in plan:
            raw,_=v2.wire(store,q,ids); h=sha(raw)
            if qid in hashes:
                require(hashes[qid]==h,'Original wire hash mismatch: '+qid); verified+=1
            sizes,n=variants(raw); require(n==len(ids),'Candidate count changed')
            rows.append({'qid':qid,'candidate_count':n,'baseline_wire_sha256':h,'sizes':sizes})
            if len(rows)%25==0: print('ROUNDTRIP VERIFIED',len(rows),'/',len(plan),flush=True)
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    OUT.mkdir(parents=True,exist_ok=True)
    detail=OUT/f'SERIALIZATION_ROWS_{stamp}.json'; report=OUT/f'SERIALIZATION_REPORT_{stamp}.json'
    require(not detail.exists() and not report.exists(),'Output collision')
    base.dump(detail,rows)
    out={'api_calls':0,'scope':'dev only; deterministic hash-ordered sample; exact source records; no ranking or tokenization experiment','queries':len(rows),'candidate_instances':sum(x['candidate_count'] for x in rows),'journal_original_wire_hashes_verified':verified,'all_roundtrips_exact':True,'metrics':summarize(rows),'rows_file':detail.name,'rows_sha256':base.digest(detail),'source_lock_sha256':base.digest(v4.OUT/'LOCK.json'),'script_sha256':base.digest(__file__),'limitations':['JSON semantic roundtrip, not bitwise identical serialization or guaranteed equivalent LLM interpretation.','Message bytes include added decoder instructions; wire bytes include API envelope. Neither measures actual model tokens.','No provider calls, no observed ranking accuracy, no dollar savings claim.','No compression or deletion of cells, headers, metadata, or text; only alternate representations.','Sampling and encoding choices fixed in script; no result-based policy selection.']}
    base.dump(report,out); print(json.dumps(out,indent=2)); print('REPORT',report,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['selftest','all']); p.add_argument('--limit',type=int,default=128,help='0 means all 1067 dev queries; default 128 fixed hash-ordered sample'); a=p.parse_args()
    require(0<=a.limit<=1067,'Invalid limit'); selftest()
    if a.action=='all': audit(a.limit)
if __name__=='__main__': main()
