"""NQ-Tables full-corpus retrieval baseline. No holdout queries/qrels or API calls."""
import argparse, collections, hashlib, itertools, json, math, os, re, sqlite3, tempfile, time
from pathlib import Path
import numpy as np

DATA=Path('data/external/nqtables')
OUT=Path('results/nqtables_lab_v3')
REV='4962c33f5e651c82bc82c013893061202a47685e'
N=169898
COUNTS={'train':9594,'dev':1068}
FIELDS=('title','headers','metadata','body')
WEIGHTS=np.array([2.,2.,1.,1.],dtype=np.float32)
B=np.array([.75,.75,.75,.75],dtype=np.float32)
TOP=100
MODEL='BAAI/bge-small-en-v1.5'
INSTRUCTION='Represent this sentence for searching relevant passages: '
VERSION='nqtables_lab_v3.0'
EXPECTED_SHA={
'corpus_structure.jsonl':'0c092e422de4cb18963d21216afffb1678ec1920c0ed37c5982423e204e85e75',
'corpus_linearized.jsonl':'c38791b0d39991b94af70a712d6e15bf467863b616b353490faae67f8bdd8f94',
 'train_queries.jsonl':'71a5f0921c6dadaac8bd2cd7efa970f3a8d3b7f19be66be09f915272e455d8e4',
 'train_qrels.jsonl':'449d63acb9f67fb38aba60b3173c9b58839682eb9dc792e96a950244d302b29a',
 'dev_queries.jsonl':'baf9895754f8f5b578eeb35ed6f99ca11cc16bbeff7f8576329d06edc84b086c',
 'dev_qrels.jsonl':'a60335648688cddcc705e4869b1983a627c94002d578c31ea5a99400cad66921'}
EXPECTED_MISSING={'train':4,'dev':1}



def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def dump(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8'); os.replace(t,p)
def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):
    with open(p,encoding='utf-8-sig') as f:
        for l in f:
            if l.strip(): yield json.loads(l)
def tokens(s): return re.findall(r'[^\W_]+',s.casefold(),flags=re.UNICODE)
def flatten(x):
    if isinstance(x,list): return ' '.join(flatten(y) for y in x)
    if isinstance(x,dict): return ' '.join(flatten(y) for y in x.values())
    return '' if x is None else str(x)
def connect(path,ro=False):
    c=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True) if ro else sqlite3.connect(path)
    c.execute('PRAGMA cache_size=-65536'); c.execute('PRAGMA temp_store=FILE')
    return c

def source_lock(data=DATA):
    require((data/'REVISION.txt').read_text(encoding='utf-8-sig').strip()==REV,'Unexpected dataset revision')
    files=['corpus_structure.jsonl','corpus_linearized.jsonl']+[f'{s}_{t}.jsonl' for s in COUNTS for t in ('queries','qrels')]
    hashes={f:digest(data/f) for f in files}
    require(hashes==EXPECTED_SHA,'Dataset bytes differ from audited release; stop and inspect')
    return {'revision':REV,'sha256':hashes,'version':VERSION}

def query_records(data,s,expected):
    q={}; rel=collections.defaultdict(set); nr=0; nq=0; duplicate_q=0; duplicate_rel=0
    for x in lines(data/f'{s}_queries.jsonl'):
        nq+=1; k=x['_id']; t=x['text']; require(isinstance(k,str) and isinstance(t,str),'Invalid query')
        if k in q:
            require(q[k]==t,'Conflicting texts for same query ID'); duplicate_q+=1
        q[k]=t
    for x in lines(data/f'{s}_qrels.jsonl'):
        nr+=1; k=x['qid']; d=x['did']; require(x['score']==1 and k in q and isinstance(d,str),'Invalid qrel')
        duplicate_rel+=int(d in rel[k]); rel[k].add(d)
    require(nq==expected and nr==expected,'Unexpected release record counts')
    require(set(q)==set(rel),'Query/qrel coverage mismatch')
    return q,rel,{'query_records':nq,'unique_queries':len(q),'qrel_records':nr,'unique_positive_pairs':sum(map(len,rel.values())),'duplicate_query_records':duplicate_q,'duplicate_positive_pairs':duplicate_rel,'multi_positive_queries':sum(len(x)>1 for x in rel.values())}

def preflight(data=DATA,out=OUT,n=N,counts=COUNTS,lock=None):
    ids={}; totals={}
    for kind in ('structure','linearized'):
        seen=set(); total=0
        for x in lines(data/f'corpus_{kind}.jsonl'):
            d=x['_id']; require(isinstance(d,str) and d,'Invalid corpus ID'); seen.add(d); total+=1
        ids[kind]=seen; totals[kind]={'records':total,'unique_ids':len(seen),'duplicate_ids':total-len(seen)}
    report={'version':VERSION,'corpora':totals,'shared_ids':len(ids['structure'] & ids['linearized']),'structured_only_ids':len(ids['structure']-ids['linearized']),'linearized_only_ids':len(ids['linearized']-ids['structure']),'splits':{},'test_queries_or_qrels_opened':False,'api_calls':0}
    queries=set(); ok=all(t=={'records':n,'unique_ids':n,'duplicate_ids':0} for t in totals.values())
    real=bool(lock and lock.get('revision')==REV)
    for s,expected in counts.items():
        q,rel,stat=query_records(data,s,expected); targets=set().union(*rel.values()); missing={kind:sum(d not in ds for docs in rel.values() for d in docs) for kind,ds in ids.items()}
        stat.update({'unique_positive_tables':len(targets),'missing_positive_pairs':missing,'query_id_overlap_previous':len(queries&set(q))})
        stat['missing_in_both_corpora_pairs']=sum(d not in ids['structure'] and d not in ids['linearized'] for ds in rel.values() for d in ds)
        stat['queries_with_missing_positive']=sum(any(d not in ids['structure'] for d in ds) for ds in rel.values())
        stat['queries_with_no_reachable_positive']=sum(all(d not in ids['structure'] for d in ds) for ds in rel.values())
        stat['micro_positive_coverage']=(stat['unique_positive_pairs']-missing['structure'])/stat['unique_positive_pairs']
        stat['macro_recall_ceiling']=sum(sum(d in ids['structure'] for d in ds)/len(ds) for ds in rel.values())/len(q)
        stat['hit_ceiling']=1-stat['queries_with_no_reachable_positive']/len(q)
        ok=ok and (not real or (missing['structure']==EXPECTED_MISSING[s] and len(q)=={'train':9534,'dev':1067}[s])) and not(queries&set(q)); queries.update(q); report['splits'][s]=stat
    report['structured_only_build_allowed']=bool(ok); report['missing_reference_policy']='Retain every original qrel and query; missing structured IDs are unreachable, never remapped or indexed'; report['source_lock']=lock
    dump(out/'CORPUS_PREFLIGHT.json',report); print(json.dumps(report,indent=2),flush=True)
    require(ok,'STOP: corpus counts, query isolation or audited missing-reference counts changed. No index built.')
    return report

def read_splits(data,db,counts=COUNTS):
    splits={}; allq=set(); allt=set(); alltext=set(); overlap={}; missing_ids={}
    for s,count in counts.items():
        q,rel,stat=query_records(data,s,count); qrels={}
        for k,ds in rel.items():
            found=set()
            for did in sorted(ds):
                row=db.execute('SELECT id FROM docs WHERE did=?',(did,)).fetchone()
                # Negative internal IDs are evaluation-only sentinels, never indexed.
                if row is None:
                    if did not in missing_ids: missing_ids[did]=-len(missing_ids)-1
                    found.add(missing_ids[did])
                else: found.add(row[0])
            qrels[k]=frozenset(found)
        ts=set().union(*qrels.values()); qt={' '.join(tokens(t)) for t in q.values()}
        overlap[s]={'query_ids':len(allq&set(q)),'positive_tables':len(allt&ts),'normalized_query_texts':len(alltext&qt),**stat, 'unreachable_positive_pairs':sum(sum(d<0 for d in ds) for ds in qrels.values()), 'queries_with_no_reachable_positive':sum(all(d<0 for d in ds) for ds in qrels.values()), 'macro_recall_ceiling':sum(sum(d>0 for d in ds)/len(ds) for ds in qrels.values())/len(q)}
        require(not(allq&set(q)),'Query ID overlap'); allq.update(q); allt.update(ts); alltext.update(qt)
        splits[s]=[(k,t,qrels[k]) for k,t in q.items()]
    return splits,overlap

def build(data=DATA,out=OUT,n=N,lock=None,counts=COUNTS):
    out.mkdir(parents=True,exist_ok=True); final=out/'index.sqlite'; tmp=out/'index.building.sqlite'
    lock=lock if lock is not None else source_lock(data)
    if final.exists():
        c=connect(final,True); require(load_meta(c)==lock,'Existing index source lock mismatch'); c.close(); print('INDEX EXISTS; lock verified'); return
    require(not tmp.exists(),f'Incomplete index exists: {tmp}; preserve/rename that temporary file before restarting')
    pf=out/'CORPUS_PREFLIGHT.json'
    if not pf.exists() or load(pf).get('source_lock')!=lock or not load(pf).get('structured_only_build_allowed'):
        preflight(data,out,n,counts,lock)
    c=connect(tmp)
    try:
        c.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY,value TEXT)')
        c.execute('CREATE TABLE docs (id INTEGER PRIMARY KEY, did TEXT UNIQUE NOT NULL, dense TEXT NOT NULL, l0 INTEGER,l1 INTEGER,l2 INTEGER,l3 INTEGER)')
        c.execute("CREATE VIRTUAL TABLE terms USING fts5(title,headers,metadata,body,content='',tokenize='ascii')")
        c.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(terms,instance)")
        count=0
        for x in lines(data/'corpus_structure.jsonl'):
            did=x['_id']; require(isinstance(x['title'],str) and isinstance(x['text'],str),'Bad text fields')
            fields=[tokens(v) for v in (x['title'],flatten(x['headers']),flatten(x['meta_data']),x['text'])]; count+=1
            c.execute('INSERT INTO docs VALUES (?,?,?,?,?,?,?)',(count,did,x['title']+'\n'+x['text'],*map(len,fields)))
            c.execute('INSERT INTO terms(rowid,title,headers,metadata,body) VALUES (?,?,?,?,?)',(count,*(' '.join(v) for v in fields)))
            if count%5000==0: c.commit(); print('Indexed tables',count,flush=True)
        require(count==n,'Unexpected structured count'); read_splits(data,c,counts)
        c.execute("INSERT INTO terms(terms) VALUES('optimize')")
        c.execute('INSERT INTO metadata VALUES (?,?)',('source_lock',json.dumps(lock,sort_keys=True))); c.commit()
        require(c.execute('PRAGMA quick_check').fetchone()[0]=='ok','SQLite check failed')
    finally: c.close()
    os.replace(tmp,final); print('INDEX COMPLETE',final,flush=True)

def load_meta(c): return json.loads(c.execute("SELECT value FROM metadata WHERE key='source_lock'").fetchone()[0])

def top(scores,k,positive=False):
    ids=np.flatnonzero(scores>0) if positive else np.arange(len(scores))
    if len(ids)>k:
        v=scores[ids]; cut=np.partition(v,len(v)-k)[len(v)-k]; hi=ids[v>cut]; eq=ids[v==cut]; ids=np.concatenate((hi,eq[:k-len(hi)]))
    ids=ids[np.lexsort((ids,-scores[ids]))]
    return [[int(i)+1,float(scores[i])] for i in ids]

class Lexical:
    def __init__(self,c,cache_mb=192):
        self.c=c; self.length=np.array(c.execute('SELECT l0,l1,l2,l3 FROM docs ORDER BY id').fetchall(),dtype=np.float32)
        self.n=len(self.length); self.avg=np.maximum(self.length.mean(0),1e-6); total=self.length.sum(1); self.norm=1.2*(.25+.75*total/max(float(total.mean()),1e-6)); self.fieldnorm=1-B+B*self.length/self.avg
        self.cache=collections.OrderedDict(); self.cache_bytes=0; self.cap=cache_mb*1024**2
    def posting(self,t):
        if t in self.cache: self.cache.move_to_end(t); return self.cache[t]
        # FTS5 vocab instance preserves actual occurrences of the canonical tokenizer.
        rows=self.c.execute('SELECT doc,col,count(*) FROM vocab WHERE term=? GROUP BY doc,col ORDER BY doc,col',(t,)).fetchall()
        if not rows: return np.empty(0,np.int32),np.empty(0,np.float32),np.empty(0,np.float32)
        ds=np.fromiter((r[0]-1 for r in rows),np.int32); cols=np.fromiter((FIELDS.index(r[1]) for r in rows),np.int8); tf=np.fromiter((r[2] for r in rows),np.float32)
        ids,starts=np.unique(ds,return_index=True); freq=np.add.reduceat(tf,starts); ft=np.add.reduceat(tf*WEIGHTS[cols]/self.fieldnorm[ds,cols],starts)
        idf=np.float32(math.log1p((self.n-len(ids)+.5)/(len(ids)+.5)))
        a=idf*2.2*freq/(freq+self.norm[ids]); b=idf*2.2*ft/(ft+1.2)
        val=(ids,a,b); size=sum(v.nbytes for v in val)
        if size<=self.cap:
            while self.cache and self.cache_bytes+size>self.cap:
                _,old=self.cache.popitem(last=False); self.cache_bytes-=sum(v.nbytes for v in old)
            self.cache[t]=val; self.cache_bytes+=size
        return val
    def search(self,q,k=TOP):
        a=np.zeros(self.n,np.float32); b=np.zeros_like(a)
        for t in sorted(set(tokens(q))):
            ids,x,y=self.posting(t); a[ids]+=x; b[ids]+=y
        return {'bm25':top(a,k,True),'bm25f':top(b,k,True)}

def ensure_run(out,lock):
    p=out/'RUN_LOCK.json'
    config={'source':lock,'top':TOP,'fields':FIELDS,'weights':WEIGHTS.tolist(),'b':B.tolist(),'k1':1.2,'rrf_k':60,'version':VERSION}
    config=json.loads(json.dumps(config))
    if p.exists(): require(load(p)==config,'Run lock mismatch')
    else: dump(p,config)

def ranks(out,name,split,queries,producer):
    p=out/f'{name}_{split}.jsonl'; partial=p.with_suffix('.jsonl.partial')
    if p.exists():
        require([r['qid'] for r in lines(p)]==[q[0] for q in queries],'Existing ranking query order mismatch'); print('EXISTS',p); return
    done=0
    if partial.exists():
        # Reject damaged complete lines; truncate only an incomplete final line.
        with partial.open('rb+') as f:
            while True:
                pos=f.tell(); line=f.readline()
                if not line: break
                if not line.endswith(b'\n'): f.seek(pos); f.truncate(); break
                obj=json.loads(line); require(done<len(queries) and obj['qid']==queries[done][0],'Partial run mismatch'); done+=1
    with partial.open('a',encoding='utf-8',newline='\n') as f:
        for qid,result,ms in producer(queries[done:]):
            require(done<len(queries) and qid==queries[done][0],'Producer order mismatch')
            f.write(json.dumps({'qid':qid,'rankings':result,'ms':ms},separators=(',',':'))+'\n'); done+=1
            if done%50==0: f.flush(); print(name,split,done,'/',len(queries),flush=True)
    require(done==len(queries),'Ranking count mismatch'); os.replace(partial,p)

def lexical(c,splits,out,cache):
    engine=Lexical(c,cache)
    def produce(qs):
        for qid,q,_ in qs:
            t=time.perf_counter(); result=engine.search(q); yield qid,result,(time.perf_counter()-t)*1000
    for s,qs in splits.items(): ranks(out,'lexical',s,qs,produce)

def model_open(allow_download,batch):
    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    require(torch.cuda.is_available(),'CUDA unavailable; do not replace the existing torch installation')
    path=Path(snapshot_download(repo_id=MODEL,local_files_only=not allow_download,allow_patterns=['*.json','*.txt','*.model','*.safetensors','*.py','*.md']))
    model=SentenceTransformer(str(path),device='cuda',local_files_only=True); model.max_seq_length=512
    require(model.get_sentence_embedding_dimension()==384,'Unexpected embedding dimension')
    return model,{'model':MODEL,'snapshot':path.name,'max_seq_length':512,'dim':384,'batch':batch,'instruction':INSTRUCTION,'dtype':'float32','normalized':True}

def dense(c,splits,out,lock,batch,download):
    import torch
    model,config=model_open(download,batch); config['source']=lock; config['version']=VERSION
    configfile=out/'DENSE_LOCK.json'; statefile=out/'DENSE_STATE.json'; matrix=out/'bge_vectors.npy'; n=c.execute('SELECT count(*) FROM docs').fetchone()[0]
    if configfile.exists(): require(load(configfile)==config,'Dense lock mismatch (model/batch/data changed)')
    else: require(not matrix.exists() and not statefile.exists(),'Orphan dense files'); dump(configfile,config)
    if statefile.exists():
        done=int(load(statefile)['completed']); require(matrix.exists() and 0<=done<=n,'Invalid dense state'); emb=np.lib.format.open_memmap(matrix,mode='r+'); require(emb.shape==(n,384) and emb.dtype==np.float32,'Bad vector array')
    else:
        require(not matrix.exists(),'Orphan embedding array: inspect before removing'); emb=np.lib.format.open_memmap(matrix,mode='w+',dtype=np.float32,shape=(n,384)); done=0; dump(statefile,{'completed':0})
    block=max(batch,256)
    while done<n:
        rows=c.execute('SELECT id,dense FROM docs WHERE id>? ORDER BY id LIMIT ?',(done,block)).fetchall(); require(rows and rows[0][0]==done+1,'Missing document index')
        v=model.encode([r[1] for r in rows],batch_size=batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        require(v.shape==(len(rows),384) and np.isfinite(v).all(),'Invalid embedding batch'); emb[done:done+len(rows)]=v; emb.flush(); done+=len(rows); dump(statefile,{'completed':done})
        print('BGE indexed',done,'/',n,flush=True)
    # Exact inner-product search, float32, no ANN or TF32 approximation.
    torch.backends.cuda.matmul.allow_tf32=False
    vectors=torch.from_numpy(np.asarray(emb)).to('cuda'); del emb
    def produce(qs):
        for i in range(0,len(qs),batch):
            chunk=qs[i:i+batch]; t=time.perf_counter()
            v=model.encode([INSTRUCTION+q for _,q,_ in chunk],batch_size=batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
            require(np.isfinite(v).all(),'Invalid query vector')
            with torch.inference_mode():
                sim=torch.from_numpy(v.astype(np.float32,copy=False)).to('cuda') @ vectors.T
                # Resolve ties using document index (stable descending sort).
                order=torch.argsort(sim,dim=1,descending=True,stable=True)[:,:TOP]; values=sim.gather(1,order).cpu().numpy(); order=order.cpu().numpy()
            ms=(time.perf_counter()-t)*1000/len(chunk)
            for j,(qid,_,_) in enumerate(chunk): yield qid,{'bge':[[int(a)+1,float(b)] for a,b in zip(order[j],values[j])]},ms
    for s,qs in splits.items(): ranks(out,'dense',s,qs,produce)

def rrf(*rs,k=60):
    scores=collections.defaultdict(float)
    for r in rs:
        for i,(d,_) in enumerate(r,1): scores[d]+=1/(k+i)
    return [[d,v] for d,v in sorted(scores.items(),key=lambda x:(-x[1],x[0]))[:TOP]]

def metrics_update(acc,ranked,gold):
    pos=[i for i,(d,_) in enumerate(ranked,1) if d in gold]
    for k in (1,5,10,20,100):
        hits=sum(i<=k for i in pos); acc[f'recall@{k}']+=hits/len(gold); acc[f'hit@{k}']+=int(hits>0)
    acc['mrr@10']+=1/pos[0] if pos and pos[0]<=10 else 0
    acc['ndcg@10']+=sum(1/math.log2(i+1) for i in pos if i<=10)/sum(1/math.log2(i+1) for i in range(1,min(10,len(gold))+1))

def compare(splits,out,lex_only=False):
    report={'version':VERSION,'scope':'Full shared structured corpus; train/dev qrels only; all annotated positive references per unique query, including unreachable references. Unjudged candidates are not verified negatives.','timing_note':'Lexical timing is combined BM25+BM25F per query; dense timing is amortized query encoding and exact search per batch; excludes index building and RRF.','document_id_mapping':'index.sqlite docs.id -> docs.did','splits':{}}
    for s,qs in splits.items():
        inputs=[lines(out/f'lexical_{s}.jsonl')];
        if not lex_only: inputs.append(lines(out/f'dense_{s}.jsonl'))
        acc=collections.defaultdict(lambda:collections.defaultdict(float)); timings=collections.defaultdict(list); count=0
        dest=out/f'{"lexical" if lex_only else "combined"}_{s}_candidates.jsonl'; tmp=dest.with_suffix('.jsonl.tmp')
        with tmp.open('w',encoding='utf-8') as f:
            for items in itertools.zip_longest(qs,*inputs):
                require(all(x is not None for x in items),'Ranking length mismatch'); (qid,_,gold),*records=items; rs={}
                for rec in records:
                    require(rec['qid']==qid,'Ranking alignment mismatch'); rs.update(rec['rankings']); timings['+'.join(rec['rankings'])].append(rec['ms'])
                if not lex_only: rs['rrf_bm25_bge']=rrf(rs['bm25'],rs['bge']); rs['rrf_bm25f_bge']=rrf(rs['bm25f'],rs['bge'])
                for method,r in rs.items():
                    require(len(r)<=TOP and len({d for d,_ in r})==len(r) and all(isinstance(d,int) and d>0 and math.isfinite(v) for d,v in r),'Invalid ranked candidates')
                    metrics_update(acc[method],r,gold)
                f.write(json.dumps({'qid':qid,'rankings':rs},separators=(',',':'))+'\n'); count+=1
        require(count==len(qs),'Unexpected query count'); os.replace(tmp,dest)
        report['splits'][s]={'queries':count,'unreachable_positive_pairs':sum(sum(d<0 for d in gold) for _,_,gold in qs),'queries_with_no_reachable_positive':sum(all(d<0 for d in gold) for _,_,gold in qs),'macro_recall_ceiling':sum(sum(d>0 for d in gold)/len(gold) for _,_,gold in qs)/count,'hit_ceiling':sum(any(d>0 for d in gold) for _,_,gold in qs)/count,'methods':{m:{k:v/count for k,v in vals.items()} for m,vals in acc.items()},'timing_ms':{m:{'mean':float(np.mean(v)),'p50':float(np.percentile(v,50)),'p95':float(np.percentile(v,95))} for m,v in timings.items()}}
    path=out/('LEXICAL_REPORT.json' if lex_only else 'RETRIEVAL_REPORT.json'); dump(path,report); print(json.dumps(report,indent=2)); print('REPORT',path)

def selftest():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); data=root/'data'; out=root/'out'; data.mkdir()
        docs=[{'_id':'a','title':'Apple','text':'revenue 2024 100','headers':['revenue'],'meta_data':'finance'},{'_id':'b','title':'Pear','text':'color green','headers':['color'],'meta_data':'fruit'},{'_id':'c','title':'Apple','text':'revenue 2023','headers':['revenue'],'meta_data':'finance'}]
        for name,rows in [('corpus_structure',docs),('corpus_linearized',[{**{k:d[k] for k in ('_id','title','text')},'_id':('different_c' if d['_id']=='c' else d['_id'])} for d in reversed(docs)]),('train_queries',[{'_id':'q1','text':'green pear'}]),('train_qrels',[{'qid':'q1','did':'b','score':1}]),('dev_queries',[{'_id':'q2','text':'Apple 2024'}]),('dev_qrels',[{'qid':'q2','did':'a','score':1}])]:
            (data/(name+'.jsonl')).write_text(''.join(json.dumps(d)+'\n' for d in rows),encoding='utf-8')
        build(data,out,3,{'fixture':True}, {'train':1,'dev':1}); c=connect(out/'index.sqlite',True); splits,ov=read_splits(data,c,{'train':1,'dev':1}); eng=Lexical(c,1)
        for qs in splits.values():
            for _,q,gold in qs:
                result=eng.search(q); require(all(r[0][0] in gold for r in result.values()),'Lexical fixture failure')
        lexical(c,splits,out,1); compare(splits,out,True); c.close()
        require(load(out/'LEXICAL_REPORT.json')['splits']['dev']['methods']['bm25']['recall@1']==1,'Metric fixture failure')
        require(load(out/'CORPUS_PREFLIGHT.json')['shared_ids']==2,'Mismatched ID fixture failure')
        acc=collections.defaultdict(float); metrics_update(acc,[[1,1.0],[3,0.5]],{1,2}); require(acc['recall@5']==.5 and acc['hit@5']==1,'Multi-positive metric fixture failure')
        require(rrf([[2,9],[1,8]],[[1,2],[3,1]])[0][0]==1,'RRF fixture failure')
        # Real-data failure regression: one reachable and one absent gold in the same query;
        # another query has only an absent gold. Repeated absent ID must be consistent.
        (data/'dev_queries.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in [{'_id':'q2','text':'Apple 2024'},{'_id':'q2','text':'Apple 2024'},{'_id':'q3','text':'unknown'}]),encoding='utf-8')
        (data/'dev_qrels.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in [{'qid':'q2','did':'a','score':1},{'qid':'q2','did':'absent','score':1},{'qid':'q3','did':'absent','score':1}]),encoding='utf-8')
        out2=root/'missing_out'; counts={'train':1,'dev':3}
        build(data,out2,3,{'fixture':True},counts)
        c=connect(out2/'index.sqlite',True); splits,ov=read_splits(data,c,counts)
        require(ov['dev']['unreachable_positive_pairs']==2 and ov['dev']['queries_with_no_reachable_positive']==1,'Missing reference audit fixture failed')
        lexical(c,splits,out2,1); compare(splits,out2,True); c.close()
        r=load(out2/'LEXICAL_REPORT.json')['splits']['dev']
        require(r['queries']==2 and r['methods']['bm25']['recall@100']==.25 and r['methods']['bm25']['hit@100']==.5 and r['macro_recall_ceiling']==.25,'Missing reference denominator fixture failed')
        require(r['methods']['bm25']['ndcg@10']<.5,'Unreachable gold must remain in ideal DCG')
    print('NQTABLES V3 OFFLINE SELFTEST PASSED; no real dataset, GPU or API calls')

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['selftest','preflight','build','lexical','dense','compare','audit']); p.add_argument('--batch',type=int,default=16); p.add_argument('--cache-mb',type=int,default=192); p.add_argument('--allow-model-download',action='store_true'); p.add_argument('--lex-only',action='store_true'); a=p.parse_args()
    if a.command=='selftest': selftest(); return
    require(a.batch>0 and a.cache_mb>=0,'Bad batch/cache'); lock=source_lock(); OUT.mkdir(parents=True,exist_ok=True); ensure_run(OUT,lock)
    if a.command=='preflight': preflight(lock=lock); return
    if a.command=='build': build(lock=lock); return
    c=connect(OUT/'index.sqlite',True); require(load_meta(c)==lock,'Source lock mismatch'); require(c.execute('SELECT count(*) FROM docs').fetchone()[0]==N,'Wrong corpus size'); splits,overlap=read_splits(DATA,c)
    audit={'revision':REV,'tables':N,'query_counts':{s:len(q) for s,q in splits.items()},'overlap':overlap,'api_calls':0,'test_queries_or_qrels_opened':False}; dump(OUT/'AUDIT.json',audit)
    if a.command=='audit': print(json.dumps(audit,indent=2))
    elif a.command=='lexical': lexical(c,splits,OUT,a.cache_mb)
    elif a.command=='dense': dense(c,splits,OUT,lock,a.batch,a.allow_model_download)
    elif a.command=='compare': compare(splits,OUT,a.lex_only)
    c.close()
if __name__=='__main__': main()
