"""Run with existing Windows CUDA venv, on CPU. No training, test access or API."""
import importlib.metadata as md
import json, shutil, sys
from pathlib import Path
import numpy as np, torch
from core import digest, Ranker, neural

ROOT=Path(__file__).resolve().parent.parent
P=Path(__file__).resolve().parent

def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def verify(p,h): check(p.is_file() and digest(p)==h,f'Hash mismatch: {p}')

def main():
    out=P/'export'; tmp=P/'export.building'
    check(not out.exists() and not tmp.exists(),'Existing export preserved; do not overwrite')
    v2=ROOT/'results/nqtables_corpus_adaptive_v2'; v3=ROOT/'results/nqtables_corpus_adaptive_v3'; v4=ROOT/'results/nqtables_corpus_adaptive_v4'; v5=ROOT/'results/nqtables_corpus_adaptive_v5'
    r3=load(v3/'PPMI_GRAPH_REPORT.json'); r4=load(v4/'LTR_REPORT.json'); r5=load(v5/'FUSION_REPORT.json')
    check(r5['selection']['selected']=='zscore_hl_equal','Unexpected selected fusion')
    hp=v3/'ppmi_graph.joblib'; lp=v4/'listwise.pt'; rp=v5/'rankings_dev.jsonl'
    verify(hp,r3['models_sha256']['ppmi_graph']); verify(lp,r4['models_sha256']['listwise']); verify(rp,r5['rankings_sha256'])
    for k,h in load(v5/'LOCK.json')['hashes'].items(): verify(ROOT/k,h)
    f=v2/'features_dev'; e=v3/'features_dev'; m=load(f/'MANIFEST.json'); em=load(e/'MANIFEST.json')
    check(em==r3['dev_extra'] and em['source_features']==m['files'] and em['pairs']==m['pairs'],'Feature provenance mismatch')
    for name in ('x.bin','ids.bin','offsets.npy'): verify(f/name,m['files'][name])
    verify(e/'extra.bin',em['sha256'])
    names=m['features']+em['extra_names']; check(len(names)==53 and len(set(names))==53,'Unexpected contract')
    x=np.memmap(f/'x.bin',mode='r',dtype=np.float32,shape=(m['pairs'],len(m['features'])))
    ids=np.memmap(f/'ids.bin',mode='r',dtype=np.int32,shape=(m['pairs'],))
    extra=np.memmap(e/'extra.bin',mode='r',dtype=np.float32,shape=(m['pairs'],len(em['extra_names'])))
    off=np.load(f/'offsets.npy',allow_pickle=False)
    rows=[json.loads(s) for s in rp.read_text(encoding='utf-8').splitlines() if s.strip()]
    check(len(rows)==m['queries']==len(off)-1==1067 and len({r['qid'] for r in rows})==1067,'Dev group count mismatch')
    check(off[0]==0 and off[-1]==m['pairs'] and np.all(np.diff(off)>0),'Invalid offsets')
    torch.set_num_threads(1)
    st=torch.load(lp,map_location='cpu',weights_only=True)
    import torch.nn as nn
    net=nn.Sequential(nn.Linear(53,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1)).eval()
    net.load_state_dict({k.removeprefix('net.'):v for k,v in st['state'].items()})
    w={k:v.cpu().numpy() for k,v in st['state'].items()}; w.update(mu=st['mu'].cpu().numpy(),sd=st['sd'].cpu().numpy())
    check(all(np.isfinite(v).all() for v in w.values()) and np.all(w['sd']>0),'Invalid neural parameters')
    tmp.mkdir(); model=tmp/'model'; model.mkdir(); shutil.copy2(hp,model/'hgb.joblib'); np.savez(model/'weights.npz',**w)
    versions={p:md.version(p) for p in ['numpy','scipy','scikit-learn','joblib','threadpoolctl']}
    contract={'name':'nqtables-v5-reranker','method':'zscore_hl_equal','feature_names':names,'source_sha256':{'hgb':digest(hp),'listwise':digest(lp),'rankings_dev':digest(rp)},'artifact_sha256':{n:digest(model/n) for n in ['hgb.joblib','weights.npz']},'runtime_versions':versions,'scope':'one complete candidate group, not raw query retrieval; dev parity only; no test labels'}
    (model/'contract.json').write_text(json.dumps(contract,indent=2))
    ranker=Ranker(model); fixtures=[]; maxerr=0.
    # Fixed first 16 dev groups, original query ordering. No outcome selection.
    for i in range(16):
        a,b=map(int,off[i:i+2]); z=np.column_stack((x[a:b],extra[a:b])).astype(np.float32); d=np.asarray(ids[a:b],dtype=np.int64)
        with torch.inference_mode(): expected=net(torch.from_numpy((z-w['mu'])/w['sd'])).numpy().ravel()
        actual=neural(z,w); maxerr=max(maxerr,float(np.max(np.abs(actual-expected))))
        check(np.allclose(actual,expected,rtol=1e-4,atol=2e-5),'Neural CPU export parity failed')
        order,_=ranker.rank(d,z); ref=[int(t) for t,_ in rows[i]['rankings']['zscore_hl_equal'][:10]]
        check(order[:10].tolist()==ref,f'Original V5 top-10 parity failed for {rows[i]["qid"]}')
        fixtures.append({'qid':rows[i]['qid'],'table_ids':d.tolist(),'features':z.tolist(),'expected_top10':ref})
    (tmp/'fixtures.json').write_text(json.dumps(fixtures,separators=(',',':')))
    (tmp/'requirements.txt').write_text('\n'.join([f'{p}=={v}' for p,v in versions.items()]+['mlflow==3.18.0','fastapi','uvicorn','pandas','requests'])+'\n')
    receipt={'passed':True,'dev_groups':16,'exact_top10':16,'neural_max_abs_delta':maxerr,'api_calls_sent':0,'test_access':False,'retrained':False,'python_minor':f'{sys.version_info.major}.{sys.version_info.minor}','source_sha256':contract['source_sha256']}
    (tmp/'EXPORT_REPORT.json').write_text(json.dumps(receipt,indent=2)); tmp.rename(out); print(json.dumps(receipt,indent=2))
if __name__=='__main__': main()
