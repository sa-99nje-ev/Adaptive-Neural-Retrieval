from contextlib import asynccontextmanager
import os, time
import numpy as np, pandas as pd, mlflow
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictInt
from mlflow import MlflowClient
from core import Ranker

NAME='nqtables-v5-reranker'
@asynccontextmanager
async def lifespan(app):
    v=MlflowClient().get_model_version_by_alias(NAME,'champion')
    app.state.model=mlflow.pyfunc.load_model(f'models:/{NAME}/{v.version}')
    app.state.version=v.version
    app.state.names=Ranker('export/model').names
    yield
app=FastAPI(title='NQTables candidate reranker',lifespan=lifespan)
class Request(BaseModel):
    table_ids:list[StrictInt]=Field(min_length=1,max_length=700)
    features:list[list[float]]=Field(min_length=1,max_length=700)
    k:int=Field(default=10,ge=1,le=100)
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/ready')
def ready(): return {'status':'ready','model':NAME,'version':app.state.version}
@app.get('/contract')
def contract(): return {'feature_names':app.state.names,'scope':'one complete candidate group'}
@app.post('/rerank')
def rerank(req:Request):
    t=time.perf_counter()
    try:
        if len(req.table_ids)!=len(req.features) or any(len(f)!=53 for f in req.features): raise ValueError('Expected one 53-feature row per ID')
        if len(set(req.table_ids))!=len(req.table_ids) or any(not 1<=i<=169898 for i in req.table_ids): raise ValueError('Invalid or duplicate table IDs')
        a=np.asarray(req.features,dtype='float64')
        if not np.isfinite(a).all() or np.any(np.abs(a)>np.finfo(np.float32).max): raise ValueError('Features must be finite float32-compatible values')
        x=pd.DataFrame(a,columns=app.state.names); x.insert(0,'table_id',np.asarray(req.table_ids,dtype='int64'))
        result=app.state.model.predict(x).iloc[:req.k]
    except (ValueError,TypeError,OverflowError) as e: raise HTTPException(422,str(e)) from e
    return {'model':NAME,'version':app.state.version,'rankings':result.to_dict(orient='records'),'latency_ms':1000*(time.perf_counter()-t)}
