"""Candidate reranker: exact V5 equal HGB/listwise z-score fusion, CPU portable."""
import hashlib, json
from pathlib import Path
import numpy as np
import joblib
from scipy.special import erf
from threadpoolctl import threadpool_limits


def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def neural(x,w):
    x=(x-w['mu'])/w['sd']
    x=x@w['net.0.weight'].T+w['net.0.bias']
    a=x-x.mean(axis=1,keepdims=True)
    x=a/np.sqrt((a*a).mean(axis=1,keepdims=True)+np.float32(1e-5))
    x=x*w['net.1.weight']+w['net.1.bias']
    x=x*np.float32(.5)*(1+erf(x/np.float32(np.sqrt(2))))
    x=x@w['net.3.weight'].T+w['net.3.bias']
    x=x*np.float32(.5)*(1+erf(x/np.float32(np.sqrt(2))))
    return (x@w['net.5.weight'].T+w['net.5.bias']).reshape(-1)


def zscore(x):
    x=np.asarray(x,dtype=np.float64); sd=x.std()
    return (x-x.mean())/sd if sd>1e-12 else np.zeros_like(x)


class Ranker:
    def __init__(self,path):
        p=Path(path); self.contract=json.loads((p/'contract.json').read_text())
        for name,sha in self.contract['artifact_sha256'].items():
            if digest(p/name)!=sha: raise ValueError('Artifact integrity failure: '+name)
        # Trusted, local model artifacts only. Never load user-submitted pickle files.
        self.hgb=joblib.load(p/'hgb.joblib')
        with np.load(p/'weights.npz',allow_pickle=False) as f: self.w={k:f[k] for k in f.files}
        self.names=self.contract['feature_names']; self.dim=len(self.names)
        if self.dim!=53 or self.hgb.n_features_in_!=53: raise ValueError('Unexpected feature contract')
    def rank(self,ids,features):
        ids=np.asarray(ids); x=np.asarray(features,dtype=np.float32)
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not 1<=len(ids)<=700 or np.any(ids<1) or np.any(ids>169898) or len(np.unique(ids))!=len(ids):
            raise ValueError('Require 1–700 unique internal integer table IDs in 1..169898')
        if x.shape!=(len(ids),self.dim) or not np.isfinite(x).all(): raise ValueError('Expected finite [N,53] feature matrix in contract order')
        with threadpool_limits(limits=1):
            h=self.hgb.decision_function(x).astype(np.float32); l=neural(x,self.w)
            s=(zscore(h)+zscore(l))/2
        if not np.isfinite(s).all(): raise ValueError('Nonfinite scores')
        order=np.lexsort((ids,-s)); return ids[order],s[order]
