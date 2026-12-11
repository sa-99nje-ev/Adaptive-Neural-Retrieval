import json, time, statistics
from pathlib import Path
import requests
url='http://reranker:8000'
ready=requests.get(url+'/ready',timeout=20); ready.raise_for_status(); version=ready.json()['version']
fixtures=json.loads(Path('export/fixtures.json').read_text()); times=[]
for f in fixtures:
    t=time.perf_counter(); r=requests.post(url+'/rerank',json={'table_ids':f['table_ids'],'features':f['features'],'k':10},timeout=60); r.raise_for_status(); times.append(1000*(time.perf_counter()-t)); out=r.json()
    assert out['version']==version and [d['table_id'] for d in out['rankings']]==f['expected_top10'],'REST ranking parity failed'
assert requests.post(url+'/rerank',json={'table_ids':[1],'features':[[0.0]],'k':1},timeout=10).status_code==422
print(json.dumps({'rest_exact_top10':len(fixtures),'requests':len(fixtures),'version':version,'invalid_schema_rejected':True,'median_end_to_end_ms':statistics.median(times),'mean_end_to_end_ms':statistics.mean(times),'max_end_to_end_ms':max(times),'scope':'in-cluster serial HTTP, 16 real development fixtures; not full retrieval latency'},indent=2))
