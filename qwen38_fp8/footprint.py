"""One post-hoc physically motivated rule, no threshold sweep. Retain the original evidence gate for all classes."""
import numpy as np,json,cv2 as cv
from pathlib import Path
from collections import defaultdict
import os
def read(name):return json.loads(Path(name).read_text())
cache=Path(os.getenv('FEAT','feature_cache'))
cv.setNumThreads(1)
def scale(y):
    # Same empirical projection factor used in the source ROM exact-bank.
    return 1.08+.005*y
class Coverage:
    def __init__(self):
        db=read('ref.json');s=defaultdict(list);seq=[]
        for name,rows in db.items():
            for r in rows:
                cls=r['sid'];x,y,u,t=r['box'];a=scale((y+t)/2)
                n=int((np.array(r['mask'])>=20).sum())
                seq.extend([cls]*n)
                s[cls].append((n/a**2,(u-x)/a,(t-y)/a))
        self.ref={k:np.median(v,0)for k,v in s.items()}
        self.ids=np.asarray(seq)
    def apply(self,q):
        m,s,ix=q['m'],q['s'],q['ix']
        sid=self.ids[ix]
        n,cc,stat,_=cv.connectedComponentsWithStats(((m>=.075)&(s>=.35)).astype(np.uint8),8)
        raw=[];kept=[];out=[];evidence=[]
        for k in range(1,n):
            x,y,w,h,npx=map(int,stat[k]);active=cc==k
            if npx<2 and m[active].max()<.25:continue
            votes=np.bincount(sid[active],weights=m[active])
            c=int(votes.argmax());peak=float(m[active].max())
            box=[8*x,8*y,8*(x+w),8*(y+h)]
            raw.append([c,peak,box])
            cx,cy=8*x+4*w,8*y+4*h
            a=scale(cy);expected,ww,hh=self.ref[c]*np.array([a*a,a,a])
            left=max(0,cx-ww/2);top=max(0,cy-hh/2)
            right=min(256,cx+ww/2);bot=min(192,cy+hh/2)
            frac=(right-left)*(bot-top)/(ww*hh)
            expected=expected*frac
            # Sum only support from the winning species. Require the same per-patch
            # margin as the image matcher spread over a visible typical body.
            survives=bool(votes[c]>=.075*expected)
            evidence.append(dict(cls=c,pixels=npx*64,support=float(votes[c]),expected_cells=float(expected),keep=survives))
            if not survives:continue
            kept.append(raw[-1])
            out.append([c,peak,[float(min(left,box[0])),float(min(top,box[1])),float(max(right,box[2])),float(max(bot,box[3]))]])
        return raw,kept,out,evidence
def apply(tag='prefix12'):
    from evaluate import stat
    rule=Coverage();pred={};kept={}
    raw=read(tag+'.json')
    for k in raw:
        with np.load(cache/f'{tag}_{k}.npz') as q:
            a,b,c,v=rule.apply(q)
        assert a==raw[k]['pred'],k
        pred[k]=dict(pred=c,evidence=v);kept[k]=dict(pred=b)
    for name,d in [(tag+'_support',kept),(tag+'_footprint',pred)]:
        Path(name+'.json').write_text(json.dumps(d));stat(d,name)
if __name__=='__main__':
    from evaluate import full,sample,wire
    held=[r for r in full if wire(r)not in {wire(w)for w in sample}]
    Path('held.json').write_text(json.dumps(held))
    apply()
