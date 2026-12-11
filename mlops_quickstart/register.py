"""Registration gate runs inside cluster against genuine frozen dev fixtures."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd, mlflow
from core import Ranker
from mlflow import MlflowClient
from mlflow.models import infer_signature

NAME='nqtables-v5-reranker'
p=Path('export'); r=Ranker(p/'model'); fixtures=json.loads((p/'fixtures.json').read_text()); receipt=json.loads((p/'EXPORT_REPORT.json').read_text())
assert receipt['passed'] and len(fixtures)==16

def frame(f):
    x=pd.DataFrame(np.asarray(f['features'],dtype='float64'),columns=r.names); x.insert(0,'table_id',np.asarray(f['table_ids'],dtype='int64')); return x

mlflow.set_experiment('nqtables-frozen-packaging')
with mlflow.start_run() as run:
    mlflow.log_params({'method':'zscore_hl_equal','feature_count':53,'retrained':False,'test_access':False})
    mlflow.log_dict(receipt,'EXPORT_REPORT.json')
    # Validate before logging any candidate model.
    for f in fixtures: assert r.rank(f['table_ids'],f['features'])[0][:10].tolist()==f['expected_top10']
    sample=frame(fixtures[0]); d,s=r.rank(fixtures[0]['table_ids'],fixtures[0]['features']); output=pd.DataFrame({'table_id':d.astype('int64'),'score':s.astype('float64')})
    info=mlflow.pyfunc.log_model(name='candidate',python_model='pyfunc_model.py',code_paths=['core.py'],artifacts={'frozen':str(p/'model')},signature=infer_signature(sample,output),input_example=sample,pip_requirements=(p/'requirements.txt').read_text().splitlines())
    model=mlflow.pyfunc.load_model(info.model_uri)
    start=time.perf_counter()
    for f in fixtures:
        assert model.predict(frame(f))['table_id'].iloc[:10].tolist()==f['expected_top10'],'Packaged model gate failed'
    mlflow.log_metrics({'packaging_top10_exact_rate':1.0,'packaging_groups':16,'mean_pyfunc_ms':1000*(time.perf_counter()-start)/16})
    mv=mlflow.register_model(info.model_uri,NAME)
    c=MlflowClient(); c.set_model_version_tag(NAME,mv.version,'parity_gate','passed'); c.set_registered_model_alias(NAME,'champion',mv.version)
    print(json.dumps({'registered_model':NAME,'version':mv.version,'alias':'champion','run_id':run.info.run_id,'gate':'PASS','groups':16}),flush=True)
