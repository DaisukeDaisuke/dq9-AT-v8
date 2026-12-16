from pathlib import Path
import os,json,math,time,hashlib
from collections import Counter
import numpy as np, cv2
from scipy.optimize import linear_sum_assignment
cv2.setNumThreads(1)
data=Path(os.environ.get("DQDATA","cache"))
recipe=Path(os.environ.get("DQRECIPE",str(Path(__file__).resolve().parent/'recipe')))
out=Path('out')
out.mkdir(exist_ok=True)
def annotations(k):
    return json.loads((recipe/f'{k}.json').read_text())['windows']
def get(k):
    path=data/k
    meta=json.loads((path/"metadata.json").read_text())["windows"]
    imgs=np.load(path/"stacked.npy",mmap_mode="r")[:,-1,192:]
    assert imgs.shape==(len(meta),192,256,3)
    return meta,imgs
def grade(pred,gt,r=18):
    d=np.linalg.norm(np.asarray(gt,dtype=float).reshape(-1,3)[:,None,1:]-np.asarray(pred,dtype=float).reshape(-1,2)[None,:,:],axis=-1)
    i,j=linear_sum_assignment(np.where(d<=r,d,1e6))
    ok=[(int(a),int(b),round(float(d[a,b]),2)) for a,b in zip(i,j) if d[a,b]<=r]
    return [len(ok),len(pred)-len(ok),len(gt)-len(ok)],ok
def stats(ms):
    return dict(zip(['p50','p95','max'],np.round(np.percentile(ms,[50,95,100]),2).tolist()))
def report(k,preds,r=18,details=False):
    meta=annotations(k)
    assert len(preds)==len(meta)
    cats=json.loads((recipe/'evt-names.json').read_text()) if k=='events' else {}
    total=np.zeros(3,dtype=int)
    by=Counter()
    near=Counter()
    errs=[];rows=[]
    for p,w in zip(preds,meta):
        q,ok=grade(p,w['targets'],r)
        total+=q
        for i,t in enumerate(w['targets']):
            name=(cats[w['clip']][str(w['tick'])][i] if cats else str(t[0]))
            by[name]+=1
            if any(a==i for a,b,d in ok):near[name]+=1
        errs.extend(t[-1]for t in ok)
        rows.append(dict(**w,pred=p,pair=ok,counts=q))
    res=dict(tpfpfn=total.tolist(),px=stats(errs) if errs else None,recall={n:[near[n],by[n]]for n in by})
    if details:res['details']=rows
    return res

