"""Use only development frames to select a frozen retrieval admission rule."""
import argparse,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
from frozen_retrieve import frames,match


def zip_rows(data,src,k):
    wins,_=frames(data,k)
    rows=[json.loads(x)for x in (src/(k+'.jsonl')).open()]
    assert len(rows)==len(wins)
    return [(w,r)for w,r in zip(wins,rows) if r['index']==w['index']]


def gated(candidates,sc,margin):
    return [x for x in candidates if x['score']>=sc and x['margin']>=margin]


def pick(r,method):
    avail=r['methods']
    names=method.split('+')
    if len(names)==1:return avail[method]
    out=[]
    for p in avail[names[0]]:
        b=[z for z in avail[names[1]] if z['species']==p['species'] and math.dist(p['foot'],z['foot'])<=13]
        if not b:continue
        z=max(b,key=lambda x:x['score'])
        out.append(dict(foot=[.5*(x+y)for x,y in zip(p['foot'],z['foot'])],species=p['species'],
                    score=.5*(p['score']+z['score']),margin=.5*(p['margin']+z['margin'])))
    return out


def grade(rows,pred,radius=18):
    typed=np.zeros(3,dtype=int);pos=typed.copy();hits=[];trace=[]
    for w,p in zip(rows,pred,strict=True):
        gt=w['targets']
        x,paired=match(gt,p,True,radius)
        typed+=x
        y,q=match(gt,p,False,radius)
        pos+=y
        hits.extend(z[2]for z in paired)
        trace.append(dict(clip=w['clip'],tick=w['tick'],targets=gt,pred=p,correct=paired,near=q))
    return dict(typed=typed.tolist(),position=pos.tolist(),match_px=[round(float(x),3)for x in np.percentile(hits,[50,95])]if hits else None,detail=trace)


def calibrate(dev):
    ann=[w for w,z in dev]
    methods=list(dev[0][1]['methods'])
    methods += [v for v in ('2-angle+4-angle','4-angle+8-angle','8-angle+12-angle','4-linear+8-linear') if all(x in methods for x in v.split('+'))]
    best={}
    for name in methods:
        y=[pick(r,name)for w,r in dev]
        count=[]
        threshold=np.r_[np.linspace(.06,.56,26),.62,.7,.8,.85,.90,.92,.94,.95,.96,.97,.98,.99,1.01]
        for t in threshold:
            for m in (0.,.018,.036,.065):
                aa,bb,cc=np.sum([match(w['targets'],gated(l,t,m),True)[0]for w,l in zip(ann,y)],axis=0)
                count.append((float(aa-1.5*bb),int(aa),-int(bb),float(t),m))
        best[name]=max(count)
        print(name,best[name],flush=True)
    order=sorted(best,key=lambda name:best[name],reverse=True)
    return order,best


def anchors(path,split,ann):
    p=json.loads(path.read_text())
    rows=p[{'real':'primary_fixed','fresh':'fresh_fixed'}[split]]['refined_plus_guard']['details']
    assert [(r['clip'],r['tick'])for r in rows]==[(q['clip'],q['tick'])for q in ann]
    return [r['candidates']for r in rows]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('raw',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--baseline',type=Path)
    args=p.parse_args()
    dev=zip_rows(args.cache,args.raw,'dev')
    order,best=calibrate(dev)
    result=dict(dev=best,order=order,splits={})
    for path in sorted(args.raw.glob('*.jsonl')):
        k=path.stem
        rows=zip_rows(args.cache,args.raw,k)
        ann,r=zip(*rows)
        s={}
        for name in order:
            if not all(lane in r[0]['methods']for lane in name.split('+')):continue
            *_,th,ma=best[name]
            pred=[gated(pick(z,name),th,ma)for z in r]
            s[name]={str(radius):grade(ann,pred,radius)for radius in (18,26)}
        if k in ('real','fresh') and args.baseline:
            fixed=anchors(args.baseline,k,ann)
            d=s['baseline']={str(rad):grade(ann,fixed,rad)for rad in (18,26)}
            # For the typed metric keep unknown positions out of FP.
            for radius in ('18','26'):
                d[radius]['position']=grade(ann,fixed,int(radius))['position']
                d[radius]['typed']=grade(ann,[[x for x in row if x['species'] is not None]for row in fixed],int(radius))['typed']
            name=order[0]
            *_,th,ma=best[name]
            add=[gated(pick(z,name),th,ma)for z in r]
            hybrid=[a+[o for o in b if all(math.dist(o['foot'],w['foot'])>18 for w in a)]for a,b in zip(fixed,add)]
            s['baseline_plus_qwen']={str(rad):grade(ann,[[x for x in row if x['species'] is not None]for row in hybrid],rad)for rad in (18,26)}
        result['splits'][k]=s
        for name in ([key for key in order if key in s][:4]+(['baseline','baseline_plus_qwen'] if 'baseline' in s else [])):
            print(k,name,[s[name][rad]['typed']for rad in ('18','26')],[s[name][rad]['position']for rad in ('18','26')],flush=True)
    args.out.write_text(json.dumps(result))


if __name__=='__main__':main()

