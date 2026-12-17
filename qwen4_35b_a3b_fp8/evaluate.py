"""Independent 1:1 scoring of stored, frozen outputs. No model imports or fitting."""
from pathlib import Path
import json,numpy as np,sys,collections,os
from scipy.optimize import linear_sum_assignment
def wire(w):return w['clip']+'_'+str(w['tick'])
def read(name):return json.loads(Path(name).read_text())
gt=read('truth.json')
sample=read('sample.json');full=read('all.json')
def truth(w):return gt[w['split']].get(str(w['index']),[])
def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1])
    x2,y2=min(a[2],b[2]),min(a[3],b[3])
    p=max(0,x2-x1)*max(0,y2-y1)
    return p/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-p)
def unique(rows):
    done=set();s=[]
    for w in rows:
        if wire(w) not in done:s.append(w)
        done.add(wire(w))
    return s
def match(gt,p,mode='typed',th=.3):
    q=np.zeros((len(gt),len(p)))
    for i,(s,a) in enumerate(gt):
        for j,(cls,v,b,*_)in enumerate(p):
            if mode.startswith('typed') and s!=cls:continue
            if mode.endswith('point'):
                x,y=(b[0]+b[2])/2,(b[1]+b[3])/2
                q[i,j]=float(a[0]<=x<=a[2]and a[1]<=y<=a[3])
            else:q[i,j]=iou(a,b)
    ii,jj=linear_sum_assignment(np.where(q>=th,-10-q,0))
    return [(int(i),int(j))for i,j in zip(ii,jj) if q[i,j]>=th]
def summary(rows,out,mode='typed',threshold=.3):
    a=collections.Counter();cls=collections.defaultdict(lambda:np.zeros(3,dtype=int))
    for w in rows:
        gt=truth(w);p=out[wire(w)]['pred'];m=match(gt,p,mode,threshold);n=len(gt);z=len(p);tp=len(m)
        a.update(dict(tp=tp,fp=z-tp,fn=n-tp,screens=1,targets=n,positive=int(n>0),complete=int(n==tp==z and n>0),
          multi=int(n>=2),multi_complete=int(n==tp==z and n>=2),empty=int(n==0),empty_with_fp=int(n==0 and z>0),empty_fp=z if n==0 else 0))
        for i,(s,b) in enumerate(gt):cls[s][0 if any(k==i for k,j in m)else 2]+=1
        for j,(c,*_)in enumerate(p):
            if not any(k==j for i,k in m):cls[c][1]+=1
    ans=dict(a)
    if mode=='typed':ans['class_tp_fp_fn']={int(k):x.tolist()for k,x in sorted(cls.items())}
    return ans
def stat(out,name):
    groups={'sample17':sample[:17],'sample29':sample[:29],'sample47':sample,'sample46unique':unique(sample),'all209':full,
        'extra_only': [r for r in full if r['split']=='extra'],'combined220':unique(full+sample)}
    if Path('held.json').is_file():groups['held']=read('held.json')
    ans={}
    for tag,rr in groups.items():
        if not all(wire(w) in out for w in rr):continue
        ans[tag]={}
        for mode,th in [('loc',.3),('typed',.3),('loc',.5),('typed',.5),('loc_point',.3),('typed_point',.3)]:
            key=f'{mode}_{th:.1f}'
            s=summary(rr,out,mode,th)
            ans[tag][key]=s
            if th==.3:print(name,tag,key,*[s[k]for k in ('tp','fp','fn','complete','positive','multi_complete','multi','empty_with_fp','empty')])
    Path(name+'_scores.json').write_text(json.dumps(ans,indent=1))
if __name__=='__main__':
    for f in sys.argv[1:]:stat(read(f),Path(f).stem)
