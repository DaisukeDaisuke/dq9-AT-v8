"""Diagnose where enemy-only pixels travel in the official frozen ViT.

Give a renderer's private synchronized pair directories (normal footage.avi,
and hidden.avi with enemy drawing removed). Never use this oracle in detection.
"""
from pathlib import Path
from collections import defaultdict
import argparse,json, math, time
import numpy as np
import cv2 as cv
from qwen_visual import Encoder
cv.setNumThreads(1)


def choose(root, stride, limit, strict=False):
    a=cv.VideoCapture(str(root/'footage.avi'))
    b=cv.VideoCapture(str(root/'hidden.avi'))
    for c in (a,b):
        if not c.isOpened():raise ValueError(f'Cannot open private ROM pair under {root}')
    res=[]
    oracle=[json.loads(line)for line in (root/'oracle.jsonl').open()] if strict else []
    try:
        count=int(a.get(cv.CAP_PROP_FRAME_COUNT))
        if count!=int(b.get(cv.CAP_PROP_FRAME_COUNT)):raise ValueError('pair lengths differ')
        for j in range(0,count,stride):
            for c in (a,b):
                if not c.set(cv.CAP_PROP_POS_FRAMES,j):raise ValueError('pair seek failed')
            ok,u=a.read();done,v=b.read()
            if not ok or not done:raise ValueError('pair decode failed')
            if u.shape==(384,256,3):u=u[192:]
            if v.shape==(384,256,3):v=v[192:]
            assert u.shape==v.shape==(192,256,3)
            diff=np.max(cv.absdiff(u,v),axis=2)
            changed=diff>=4
            area=int(changed.sum())
            if strict:
                idx=4*(j+1)
                row=oracle[idx]
                if row.get("frame")!=idx or not row.get("logic_agrees") or row.get("top_mismatch") or row.get("restore_warmup") or area!=row.get("changed_bottom_pixels"):continue
            if not 18<=area<=900:continue
            yy,xx=np.where(changed)
            w,h=(xx.max()-xx.min()+1,yy.max()-yy.min()+1)
            if w*h>area*6 or max(w,h)>52:continue
            res.append((j,area,u,v,changed))
    finally:
        a.release();b.release()
    if len(res)<limit:raise ValueError(f'{root}: only {len(res)} usable single-body pairs')
    # Choose sizes, not responses. Keep temporal intervals visibly diverse.
    order=sorted(res,key=lambda r:r[1])
    ids=np.linspace(0,len(order)-1,limit,dtype=int)
    return [order[i]for i in ids]


def energy(f, mask):
    u,v=f
    d=(u-v).float().numpy()
    norms=np.linalg.norm(d,axis=-1)
    rel=norms/(1e-7+np.sqrt(.5*((u*u+v*v).sum(-1).float().numpy())))
    h,w=norms.shape
    patch=cv.resize(mask.astype('f'),(w,h),interpolation=cv.INTER_AREA)
    interest=patch>0
    metrics={}
    for name,g in [('l2',norms),('relative',rel)]:
        z=np.sum(g*g)+1e-10
        p=(g*g)/z
        peak=np.unravel_index(np.argmax(g),g.shape)
        order=np.argsort(g.ravel())[::-1]
        best_rank=min(i+1 for i,k in enumerate(order) if interest.ravel()[k])
        metrics[name]=dict(inside_energy=float(p[interest].sum()),inside_fraction=float(interest.mean()),
                           best_rank=best_rank,top_hits=bool(interest[peak]),
                           weighted_precision=float(np.sum(p*patch)),max=float(g.max()))
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('out',type=Path)
    p.add_argument('pairs',type=Path,nargs='+')
    p.add_argument('--per-scene',type=int,default=8)
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--scales',type=int,nargs='+',default=(1,2,5))
    args=p.parse_args()
    E=Encoder(args.model)
    out=[]
    for k in args.pairs:
        for tick,area,u,v,mask in choose(k,args.stride,args.per_scene):
            for scale in args.scales:
                start=time.perf_counter()
                F=E(np.stack([u,v]),hw=(192*scale,256*scale),layers=(-1,0,1,2,4,8,12),merge=True)
                result={str(q):energy(g,mask)for q,g in F.items()}
                out.append(dict(scene=k.name,tick=tick,body_pixels=area,scale=scale,data=result))
                print(k.name,tick,area,scale,round(time.perf_counter()-start,2),flush=True)
    args.out.write_text(json.dumps(out,indent=1))
    for s in args.scales:
        for q in ('-1','0','1','2','4','8','12','merged'):
            vals=[d['data'][q]['relative']for d in out if d['scale']==s]
            print(s,q,'top hit',sum(d['top_hits']for d in vals),'of',len(vals),
                'median rank',np.median([z['best_rank']for z in vals]),
                'median energy',round(float(np.median([z['inside_energy']for z in vals])),3))


if __name__=='__main__':main()

