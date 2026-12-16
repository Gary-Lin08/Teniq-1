"""Fit the experimental contact ranker from numeric development windows."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from tennis_engine.multimodal import FEATURES,candidates,context


def fit(cases, contextual=False):
    inputs=[]
    for case in cases:
        x=np.array(case['rows'])
        t=np.arange(len(x))
        if contextual:
            x[:,1]=0
            x=context(x)
        delta=(np.min(abs(t[:,None]-case['contacts']),axis=1)
               if case['contacts'] else np.full(len(t), np.inf))
        use=(delta<=2)|(delta>6)
        inputs.append(np.column_stack((x[use],(delta[use]<=2).astype(float))))
    data=np.vstack(inputs)
    x,y=data[:,:-1],data[:,-1]
    weights=np.where(y>.5,.5/y.mean(),.5/(1-y.mean()))
    ridge=7 if contextual else 3
    def loss(theta):
        z=x@theta[:-1]+theta[-1]
        val=weights@(np.logaddexp(0,z)-y*z)+ridge*(theta[:-1]@theta[:-1])
        r=weights*(expit(z)-y)
        return val,np.r_[x.T@r+2*ridge*theta[:-1],r.sum()]
    # Monotone evidence. The explicit bounce feature can only count against a hit.
    limits=[(None,0) if k=='bounce' else (0,None) for k in FEATURES]+[(None,None)]
    if contextual:
        limits=None  # signs of before/after contrasts can differ
    r=minimize(loss,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',bounds=limits)
    if not r.success:
        raise RuntimeError(r.message)
    result=dict(features=list(FEATURES),coef=r.x[:-1].round(6).tolist(),bias=round(r.x[-1],6),
                separation=16,threshold=.55)
    if contextual:
        result['mode']='context'
    return result


def counts(case,model):
    xs=np.array(case['rows'])
    found=[q.frame for q in candidates(xs,model)]
    tp=sum(any(abs(i-j)<=4 for j in found) for i in case['contacts'])
    return np.array([tp,len(found)-tp,len(case['contacts'])-tp])


def train(cases, contextual=False):
    sources=sorted(set(c['source']for c in cases))
    folds={s:fit([c for c in cases if c['source']!=s], contextual)for s in sources}
    options=[]
    thresholds=[.4,.45,.5,.55,.6,.65,.7,.75,.8]
    if contextual:
        thresholds += [.85,.9]
    for threshold in thresholds:
        tp,fp,fn=sum(counts(c,{**folds[c['source']],'threshold':threshold}) for c in cases)
        f1=2*tp/(2*tp+fp+fn)
        options.append((f1,threshold))
        print(threshold,round(f1,3),tp,fp,fn)
    result=fit(cases, contextual)
    result['threshold']=max(options)[1]
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--context',action='store_true')
    args=parser.parse_args()
    model=train(json.loads(args.data.read_text()),args.context)
    args.output.write_text(json.dumps(model,indent=2)+'\n')
