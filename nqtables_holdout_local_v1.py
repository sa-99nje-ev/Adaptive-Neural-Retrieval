"""Frozen NQTables holdout stage 1: verify provenance, replay dev parity, rank test queries.
No Savant requests, no training, no test qrels read or downloaded, no old artifact writes.
Run from C:\\Projects\\ProbabilisticRetrieval with the existing CUDA environment.
"""
from __future__ import annotations
import argparse, collections, contextlib, hashlib, json, math, os, time
from pathlib import Path

OUT = Path('results/nqtables_holdout_local_v1')
DATA = Path('data/external/nqtables_holdout')
ARM = 'D_top80_top15_low_stream'
PRIMARY = 'zscore_hl_equal'
DEV = Path('results/nqtables_savant_adaptive_final/dev_final_adaptive_r055_v1')
REV = '4962c33f5e651c82bc82c013893061202a47685e'

def check(ok, msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):
    with Path(p).open(encoding='utf-8-sig') as f:
        for l in f:
            if l.strip(): yield json.loads(l)

def save(p,o):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(o,indent=2,ensure_ascii=False),encoding='utf-8'); os.replace(t,p)

def verify(p,h): check(Path(p).is_file() and sha(p)==h, f'Hash mismatch: {p}')

def queries(path, expected):
    result={}; count=0
    for row in lines(path):
        q,t=row['_id'],row['text']; count+=1
        check(isinstance(q,str) and q and isinstance(t,str) and t.strip(),'Invalid query record')
        check(q not in result or result[q]==t,'Conflicting duplicate query ID')
        result[q]=t
    check(count==expected, f'Unexpected query record count {count}, expected {expected}')
    return list(result.items())

def modules():
    import nqtables_lab_v3 as b
    import nqtables_corpus_adaptive_v1 as v1
    import nqtables_corpus_adaptive_v2 as v2
    import nqtables_corpus_adaptive_v3 as v3
    import nqtables_corpus_adaptive_v4 as v4
    import nqtables_corpus_adaptive_v5 as v5
    import nqtables_corpus_adaptive_v6 as v6
    import nqtables_savant_adaptive_final as s
    return b,v1,v2,v3,v4,v5,v6,s

def freeze():
    import numpy as np, torch
    b,v1,v2,v3,v4,v5,v6,s=modules()
    check(b.REV==REV and b.N==169898,'Corpus protocol changed')
    check(torch.cuda.is_available(),'CUDA unavailable; do not reinstall torch')
    for d in (v1.OUT,v2.OUT,v3.OUT,v4.OUT,v5.OUT,v6.OUT):
        check((d/'LOCK.json').is_file(),f'Missing original lock: {d}')
    # Existing source identity helpers only read old locks when present.
    c,qs,audit,_,_=v3.inputs(); c.close()
    r3=load(v3.OUT/'PPMI_GRAPH_REPORT.json'); r4=load(v4.OUT/'LTR_REPORT.json'); r5=load(v5.OUT/'FUSION_REPORT.json'); r6=load(v6.OUT/'CONFIDENCE_REPORT.json')
    for p,h in load(v4.OUT/'LOCK.json')['inputs'].items(): verify(p,h)
    for p,h in load(v4.OUT/'LOCK.json')['code'].items(): verify(p,h)
    for p,h in load(v5.OUT/'LOCK.json')['hashes'].items(): verify(p,h)
    for p,h in load(v6.OUT/'LOCK.json')['hashes'].items(): verify(p,h)
    check(r5['selection']['selected']==PRIMARY and r6['primary']==PRIMARY,'Unexpected fusion primary')
    verify(v3.OUT/'ppmi_graph.joblib',r3['models_sha256']['ppmi_graph'])
    verify(v3.OUT/'structural_incidence.npz',r3['incidence']['sha256'])
    verify(v5.OUT/'rankings_dev.jsonl',r5['rankings_sha256'])
    verify(v6.OUT/'FROZEN_POLICY.json',r6['policy_sha256'])
    verify(v6.OUT/'predictions_dev.jsonl',r6['predictions_sha256'])
    for m in ('pairwise','listwise','pointwise'): verify(v4.OUT/(m+'.pt'),r4['models_sha256'][m])
    lsa=v1.OUT/'lsa'; lm=load(lsa/'MANIFEST.json')
    for p,h in lm['files'].items(): verify(lsa/p,h)
    dlock=load(b.OUT/'DENSE_LOCK.json'); check(dlock['source']==b.source_lock() and load(b.OUT/'DENSE_STATE.json')['completed']==b.N,'Dense index lock mismatch')
    plan,ph=s.load_experiment_plan(DEV); check(plan['arms']==[ARM] and plan['routing']['policy']=='coverage_50' and plan['routing']['target']==10 and plan['input_ratio']==.55,'Final dev protocol mismatch')
    policy=load(v6.OUT/'FROZEN_POLICY.json'); threshold=policy['models']['10']['thresholds']['coverage_50']; check(float(threshold)==float(plan['routing']['threshold']),'Threshold mismatch')
    with contextlib.closing(s.connect_ro(DEV/'journal.sqlite')) as db:
        check(db.execute("SELECT v FROM meta WHERE k='plan_sha256'").fetchone()==(ph,),'Dev journal identity mismatch')
        check(db.execute('SELECT status,count(*) FROM calls GROUP BY status').fetchall()==[('complete',522)],'Final dev journal not complete')
    # Freeze exact input files before test data access. Trust only local, previously generated checkpoints.
    paths=[Path(__file__),*(Path(m.__file__) for m in (b,v1,v2,v3,v4,v5,v6,s)),b.OUT/'index.sqlite',b.OUT/'bge_vectors.npy',b.OUT/'DENSE_LOCK.json',b.OUT/'DENSE_STATE.json',lsa/'MANIFEST.json',lsa/'vectors.npy',lsa/'models.joblib',v3.OUT/'structural_incidence.npz',v3.OUT/'ppmi_graph.joblib',v2.OUT/'struct_hgb.joblib',*(v4.OUT/(n+'.pt') for n in ('pointwise','pairwise','listwise')),v5.OUT/'rankings_dev.jsonl',v6.OUT/'FROZEN_POLICY.json',v6.OUT/'predictions_dev.jsonl',DEV/'PLAN.json',DEV/'journal.sqlite']
    frozen={'revision':REV,'corpus_count':b.N,'primary':PRIMARY,'arm':ARM,'routing_target':10,'routing_policy':'coverage_50','threshold':threshold,'input_ratio':.55,'dense_config':dlock,'lsa_search_config':load(v1.OUT/'LSA_SEARCH_LOCK.json'),'files':{str(p):sha(p) for p in paths},'dev_plan_sha256':ph,'torch':str(torch.__version__),'numpy':np.__version__,'test_qrels_accessed':False,'api_calls_sent':0}
    p=OUT/'FROZEN_INPUTS.json'
    if p.exists(): check(load(p)==frozen,'Frozen holdout inputs changed; do not silently regenerate')
    else: save(p,frozen)
    return frozen,qs

class Engine:
    def __init__(self, frozen):
        import numpy as np, torch, joblib
        from scipy import sparse
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        self.np,self.torch=np,torch
        self.b,self.v1,self.v2,self.v3,self.v4,self.v5,self.v6,_=modules()
        b,v1,v2,v3,v4=self.b,self.v1,self.v2,self.v3,self.v4
        self.c=b.connect(b.OUT/'index.sqlite',True); self.c.execute('PRAGMA query_only=ON')
        self.lex=b.Lexical(self.c); self.ql=v1.QueryLikelihood(self.c); self.fields=v2.Fields(self.c)
        cfg=frozen['dense_config']; self.batch=int(cfg['batch']); self.lsa_device=frozen['lsa_search_config']['device']
        path=Path(snapshot_download(repo_id=b.MODEL,revision=cfg['snapshot'],local_files_only=True,allow_patterns=['*.json','*.txt','*.model','*.safetensors','*.py','*.md']))
        check(path.name==cfg['snapshot'],'BGE snapshot drift'); self.encoder=SentenceTransformer(str(path),device='cuda',local_files_only=True); self.encoder.max_seq_length=cfg['max_seq_length']; check(self.encoder.get_sentence_embedding_dimension()==384,'BGE dimension mismatch')
        torch.backends.cuda.matmul.allow_tf32=False
        self.emb=np.load(b.OUT/'bge_vectors.npy',mmap_mode='r',allow_pickle=False); check(self.emb.shape==(b.N,384) and self.emb.dtype==np.float32,'Bad dense array')
        self.gpu=torch.from_numpy(np.array(self.emb)).to('cuda')
        self.lsa=np.load(v1.OUT/'lsa/vectors.npy',allow_pickle=False); self.tfidf,self.svd=joblib.load(v1.OUT/'lsa/models.joblib'); self.vec=v1.vectorizer()
        check(self.lsa.shape==(b.N,v1.LATENT_DIM) and self.lsa.dtype==np.float32,'Bad LSA array')
        check(self.lsa_device in ('cuda','cpu'),'Unknown LSA device')
        if self.lsa_device=='cuda': self.lsa_gpu=torch.from_numpy(self.lsa).to('cuda')
        self.sem=v3.Semantic(sparse.load_npz(v3.OUT/'structural_incidence.npz').tocsr())
        self.hgb=joblib.load(v3.OUT/'ppmi_graph.joblib'); self.struct=joblib.load(v2.OUT/'struct_hgb.joblib'); self.neural={}
        for n in ('pointwise','pairwise','listwise'):
            state=torch.load(v4.OUT/(n+'.pt'),map_location='cuda',weights_only=True); model=v4.Ranker().to('cuda'); model.load_state_dict(state['state']); model.eval(); self.neural[n]=(model,state['mu'].cpu().numpy(),state['sd'].cpu().numpy())
        self.policy=load(self.v6.OUT/'FROZEN_POLICY.json'); self.threshold=frozen['threshold']
    def close(self): self.c.close()
    def produce(self,items):
        from sklearn.preprocessing import normalize
        from threadpoolctl import threadpool_limits
        np,torch=self.np,self.torch; b,v1,v2,v3,v4,v5,v6=self.b,self.v1,self.v2,self.v3,self.v4,self.v5,self.v6
        # Query-only retrieval; no labels passed into any ranking or confidence function.
        with threadpool_limits(limits=4),torch.inference_mode():
            for a in range(0,len(items),self.batch):
                block=items[a:a+self.batch]; start=time.perf_counter()
                v=self.encoder.encode([b.INSTRUCTION+q for _,q in block],batch_size=self.batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
                sim=torch.from_numpy(v.astype(np.float32,copy=False)).to('cuda')@self.gpu.T
                order=torch.argsort(sim,dim=1,descending=True,stable=True)[:,:100]; vals=sim.gather(1,order).cpu().numpy(); order=order.cpu().numpy(); del sim
                z=normalize(self.svd.transform(self.tfidf.transform(self.vec.transform([q for _,q in block])))).astype(np.float32,copy=False)
                ls=(torch.from_numpy(z).to('cuda')@self.lsa_gpu.T).cpu().numpy() if self.lsa_device=='cuda' else z@self.lsa.T
                for j,(qid,q) in enumerate(block):
                    r={**self.lex.search(q),**self.ql.search(q),'bge':[[int(d)+1,float(s)] for d,s in zip(order[j],vals[j])],'lsa_structure':b.top(ls[j],100) if np.any(z[j]) else []}
                    for m in v2.METHODS: v1.validate(r[m])
                    ids=np.array(sorted({d for m in v2.METHODS for d,_ in r[m]}),np.int32); check(len(ids)>=100,'Unexpected small candidate pool')
                    x=np.column_stack([v2.rank_features(r,ids),self.fields.features(q,ids)]).astype(np.float32)
                    pp=self.sem.score(q,ids); e=np.column_stack([pp,v3.graph(self.emb,ids,x,pp)]).astype(np.float32)
                    check(np.isfinite(x).all() and np.isfinite(e).all(),'Nonfinite features')
                    # Existing predict functions consume features only; unused slots deliberately None.
                    data=(x,ids,None,None,None); scores={'hgb':v3.predict('ppmi_graph',self.hgb,data,e)[0],'struct_hgb':v2.predict(self.struct,data)[0]}
                    for n,(model,mu,sd) in self.neural.items(): scores[n]=v4.predict(model,mu,sd,data,e,'cuda')[0]
                    scores[PRIMARY]=v5.fuse_one(ids,{m:scores[m] for m in v5.NAMES},PRIMARY)
                    ranks={**r,**{m:v6.order(ids,s) for m,s in scores.items()}}
                    feat=np.array(v6.features(q,ranks,len(ids)),dtype=float)[None,:]
                    probs={str(k):float(v6.predict(self.policy['models'][str(k)],feat)[1][0]) for k in (1,10)}
                    check(all(math.isfinite(p) and 0<=p<=1 for p in probs.values()),'Invalid confidence')
                    yield {'qid':qid,'query':q,'rankings':ranks,'candidate_count':len(ids),'p_hit1':probs['1'],'p_hit10':probs['10'],'deferred':probs['10']<self.threshold}
                print('RANKED BATCH',min(a+self.batch,len(items)),'/',len(items),'seconds',round(time.perf_counter()-start,1),flush=True)

def replay(engine,qs):
    # Fixed first 16 development queries, chosen before test access; not a performance selection.
    b,_,_,_,_,v5,v6,_=modules(); chosen=[(q,t) for q,t,_ in qs['dev'][:16]]
    old={r['qid']:r['rankings'] for r in lines(v5.OUT/'rankings_dev.jsonl')}; pred={r['qid']:r for r in lines(v6.OUT/'predictions_dev.jsonl')}
    result=[]
    for row in engine.produce(chosen):
        q=row['qid']; ranks=row['rankings']; expected=old[q]; old_p=float(pred[q]['p_hit@10']); match=[d for d,_ in ranks[PRIMARY][:80]]==[d for d,_ in expected[PRIMARY][:80]]
        result.append({'qid':q,'top80_order_exact':match,'p_hit10_abs_delta':abs(row['p_hit10']-old_p),'routing_exact':row['deferred']==(old_p<engine.threshold)})
    passed=all(r['top80_order_exact'] and r['routing_exact'] and r['p_hit10_abs_delta']<=1e-4 for r in result)
    save(OUT/'DEV_PARITY.json',{'passed':passed,'rows':result,'api_calls_sent':0})
    check(passed,'Dev replay mismatch; inspect DEV_PARITY.json before opening test split')

def rank(frozen,qs):
    from huggingface_hub import hf_hub_download
    b,*_,s=modules(); engine=Engine(frozen)
    try:
        replay(engine,qs)
        # Only test queries. No qrels access before local and Savant rankings are frozen.
        DATA.mkdir(parents=True,exist_ok=True)
        p=Path(hf_hub_download(repo_id='ibm-research/NQTablesRetrieval',repo_type='dataset',revision=REV,filename='test_queries.jsonl',local_dir=DATA))
        items=queries(p,966); prior_ids={q for split in qs.values() for q,_,_ in split}; prior_text={' '.join(b.tokens(t)) for split in qs.values() for _,t,_ in split}
        overlap={'id_overlap':sum(q in prior_ids for q,_ in items),'normalized_text_overlap':sum(' '.join(b.tokens(t)) in prior_text for _,t in items),'unique_query_ids':len(items),'unique_exact_texts':len({t for _,t in items}),'unique_normalized_texts':len({' '.join(b.tokens(t)) for _,t in items}),'original_query_records':966,'test_queries_sha256':sha(p),'revision':REV,'qrels_accessed':False}
        save(OUT/'TEST_QUERY_AUDIT.json',overlap); print(json.dumps(overlap,indent=2),flush=True)
        check(not overlap['id_overlap'] and not overlap['normalized_text_overlap'],'Test overlap detected; retain all records, inspect before claiming unseen evaluation')
        dest=OUT/'rankings_test.jsonl'; partial=OUT/'rankings_test.jsonl.partial'; receipt=OUT/'LOCAL_COMPLETE.json'
        if dest.exists():
            check(receipt.exists(),'Missing completion receipt; inspect rather than overwrite'); verify(dest,load(receipt)['rankings_sha256']); print(json.dumps(load(receipt),indent=2)); return
        # Bind partial run to the query file and pre-test input lock.
        ident={'test_queries_sha256':sha(p),'frozen_inputs_sha256':sha(OUT/'FROZEN_INPUTS.json')}; ip=OUT/'RANK_INPUTS.json'
        if ip.exists(): check(load(ip)==ident,'Partial run input identity changed')
        else: check(not partial.exists(),'Unbound partial file'); save(ip,ident)
        done=0
        if partial.exists():
            with partial.open('rb+') as f:
                while True:
                    pos=f.tell(); l=f.readline()
                    if not l: break
                    if not l.endswith(b'\n'): f.seek(pos); f.truncate(); break
                    row=json.loads(l); check(done<len(items) and (row['qid'],row['query'])==items[done],'Partial ranking order mismatch'); done+=1
        with partial.open('a',encoding='utf-8',newline='\n') as f:
            for row in engine.produce(items[done:]):
                check((row['qid'],row['query'])==items[done],'Output query order mismatch'); f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'); f.flush(); done+=1
        check(done==len(items),'Incomplete local rankings'); os.replace(partial,dest)
        deferred=sum(r['deferred'] for r in lines(dest)); report={**ident,**overlap,'rankings_sha256':sha(dest),'local_ranked':done,'deferred_to_savant':deferred,'accepted_local':done-deferred,'test_qrels_accessed':False,'api_calls_sent':0}
        save(receipt,report); print(json.dumps(report,indent=2),flush=True)
    finally: engine.close()

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'q.jsonl'; p.write_text('\n'.join(json.dumps(x) for x in [{'_id':'a','text':'one'},{'_id':'a','text':'one'},{'_id':'b','text':'two'}]))
        check(queries(p,3)==[('a','one'),('b','two')],'Duplicate grouping failed')
        for n in (2,4):
            try: queries(p,n)
            except RuntimeError: pass
            else: raise AssertionError('Count check failed')
        p.write_text('{"_id":"a","text":"one"}\n{"_id":"a","text":"two"}\n')
        try: queries(p,2)
        except RuntimeError: pass
        else: raise AssertionError('Conflicting ID accepted')
    print('HOLDOUT LOCAL SELFTEST PASSED; zero API, zero test access')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['selftest','preflight','rank']); args=p.parse_args()
    if args.command=='selftest': selftest(); return
    *_,s=modules(); OUT.mkdir(parents=True,exist_ok=True)
    with s.exclusive_lock(OUT/'RUN.guard'):
        frozen,qs=freeze()
        if args.command=='preflight': print(json.dumps({'status':'FROZEN_PREFLIGHT_PASS','corpus_count':frozen['corpus_count'],'primary':PRIMARY,'threshold':frozen['threshold'],'frozen_inputs_sha256':sha(OUT/'FROZEN_INPUTS.json'),'test_qrels_accessed':False,'api_calls_sent':0},indent=2))
        else: rank(frozen,qs)
if __name__=='__main__': main()
