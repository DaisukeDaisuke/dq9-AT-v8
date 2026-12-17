"""Image-only matcher and exact DQ9 field geometry reused from the frozen Qwen3.8 experiment."""
from pathlib import Path
import os,json,cv2 as cv,numpy as np,torch
from torch.nn import functional as F
from collections import defaultdict
cv.setNumThreads(1)
def read(p):return json.loads(Path(p).read_bytes())
def desc(t):
    # Same transformation for reference and target. Remove scene-wide DC.
    return F.normalize(t-t.mean((0,1)),dim=-1)
def wire(w):return w['clip']+'_'+str(w['tick'])
class Index:
    def __init__(self):
        self.process=desc;self.pos=[];self.neg=[];self.geom=[]
    def append(self,raw,objs):
        t=desc(raw.half().float())
        if not objs:
            self.neg.append(t.flatten(0,1));return
        for o in objs:
            m=torch.tensor(o['mask'])>=20
            self.pos.append(t[m])
            for y,x in m.nonzero().tolist():
                self.geom.append([o['sid'],o['idx'],8*x+4,8*y+4,*o['box']])
    def finalize(self):
        self.p=torch.cat(self.pos);self.n=torch.cat(self.neg);self.geom=np.array(self.geom)
        self.ids=np.unique(self.geom[:,0])
        print('gallery',self.p.shape,self.n.shape)
    def similarity(self,r):
        # Full spatial search; no proposal coordinates.
        feat=self.process(r).flatten(0,1)
        pos=feat@self.p.T
        s,i=pos.max(-1)
        n=(feat@self.n.T).amax(-1)
        margin=(s-n)/(1-n).clamp_min(1.e-6)
        a=[x.cpu().numpy().reshape(24,32)for x in [s,n,margin,i]]
        return a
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
def confirmed(box,pred,sid=3):
    x=(box[0]+box[2])/2;y=(box[1]+box[3])/2
    return any(c==sid and a<=x<=b and t<=y<=u for c,v,(a,t,b,u)in pred)
def decode(mkv,ticks):
    v=cv.VideoCapture(str(mkv));assert v.isOpened()
    for tick in ticks:
        assert v.set(cv.CAP_PROP_POS_MSEC,max(tick-6,0)*1000/15)
        while v.grab():
            t=v.get(cv.CAP_PROP_POS_MSEC)/1000
            if t+.00075<tick/15:continue
            assert abs(t-tick/15)<.00075
            ok,im=v.retrieve();assert ok and im.shape==(1080,1920,3)
            yield mkv.stem+'_'+str(tick),cv.resize(im[:720],(512,192),interpolation=cv.INTER_AREA)[:,256:].copy()
            break
        else:raise EOFError(tick)
    v.release()
def plan():
    sample=json.loads(Path('sample.json').read_text())
    all0=json.loads(Path('all.json').read_text())
    extra=[dict(clip='7534_8253',tick=j,split='far') for j in range(6972,6988,3)]
    return list(dict.fromkeys([wire(w)for w in sample+all0+extra]))
