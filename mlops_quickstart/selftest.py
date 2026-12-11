"""Synthetic numerical/unit checks; does not imply live MLflow/Kubernetes verification."""
import tempfile, json
from pathlib import Path
import numpy as np, torch, joblib
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from core import Ranker, neural, zscore, digest

torch.manual_seed(42); torch.set_num_threads(1); rng=np.random.default_rng(42)
net=nn.Sequential(nn.Linear(53,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1)).eval()
w={'net.'+k:v.detach().numpy() for k,v in net.state_dict().items()}; w['mu']=rng.normal(size=53).astype('float32'); w['sd']=rng.uniform(.5,2,size=53).astype('float32')
x=rng.normal(size=(150,53)).astype('float32'); ids=np.arange(1,151)
with torch.inference_mode(): expected=net(torch.from_numpy((x-w['mu'])/w['sd'])).numpy().ravel()
assert np.allclose(neural(x,w),expected,rtol=1e-4,atol=2e-5)
with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
    p=Path(tmp); m=HistGradientBoostingClassifier(max_iter=3).fit(x,x[:,0]>0); joblib.dump(m,p/'hgb.joblib'); np.savez(p/'weights.npz',**w)
    (p/'contract.json').write_text(json.dumps({'feature_names':[f'f{i}' for i in range(53)],'artifact_sha256':{f:digest(p/f) for f in ('hgb.joblib','weights.npz')}}))
    r=Ranker(p); d,s=r.rank(ids,x); ref=(zscore(m.decision_function(x).astype('float32'))+zscore(expected))/2
    assert np.array_equal(d,ids[np.lexsort((ids,-ref))]); assert np.allclose(s,ref[np.lexsort((ids,-ref))],atol=2e-5)
    for bad_ids,bad_x in [(np.repeat(1,150),x),(ids,x[:,:52]),(ids,np.full_like(x,np.nan)),(ids.astype(float),x)]:
        try: r.rank(bad_ids,bad_x)
        except ValueError: pass
        else: raise AssertionError('Invalid contract accepted')
print('SYNTHETIC CORE PASS: numerical parity, ranking parity, four invalid-input checks; zero API/test access')
