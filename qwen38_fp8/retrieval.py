"""Training-free, full-screen matching of ROM patch exemplars. Species IDs label references only."""
from pathlib import Path
import json,os,time,numpy as np,torch,cv2 as cv
from torch.nn import functional as F
cv.setNumThreads(1)
torch.set_num_threads(int(os.getenv('VTHREADS','6')))
cache=Path(os.getenv('FEAT','feature_cache'))
def load(k,j,wait=False):
    f=cache/f'{j}_{k}.npy'
    if wait:
        while not f.exists():time.sleep(.2)
    return torch.from_numpy(np.load(f)).float()
def desc(t):
    # Same transformation for reference and target. Remove scene-wide DC.
    return F.normalize(t-t.mean((0,1)),dim=-1)
def wire(w):return w['clip']+'_'+str(w['tick'])
class Matcher:
    def __init__(self,level=12,processor=desc,wait=False):
        self.level=level;self.process=processor
        self.meta=json.loads(Path('ref.json').read_text())
        self.pos=[];self.neg=[];self.geom=[]
        for name,objs in self.meta.items():
            f=processor(load(name,level,wait=wait))
            if not objs:
                self.neg.append(f.flatten(0,1));continue
            for o in objs:
                m=torch.tensor(o['mask'])>=20
                self.pos.append(f[m])
                for y,x in m.nonzero().tolist():
                    self.geom.append([o['sid'],o['idx'],8*x+4,8*y+4,*o['box']])
        self.p=torch.cat(self.pos).contiguous();self.n=torch.cat(self.neg).contiguous();self.geom=np.array(self.geom)
        self.ids=np.unique(self.geom[:,0]);print('ref shapes',self.p.shape,self.n.shape)
    def similarity(self,r):
        # Full spatial search; no proposal coordinates.
        feat=self.process(r).flatten(0,1)
        pos=feat@self.p.T
        s,i=pos.max(-1)
        n=(feat@self.n.T).amax(-1)
        margin=(s-n)/(1-n).clamp_min(1.e-6)
        a=[x.cpu().numpy().reshape(24,32)for x in [s,n,margin,i]]
        return a
    def read(self,maps):
        s,n,m,i=maps
        sid=self.geom[i,0]
        use=(m>=.075)&(s>=.35)
        num,cc,stat,_=cv.connectedComponentsWithStats(use.astype(np.uint8),8)
        out=[]
        for k in range(1,num):
            x,y,w,h,npx=map(int,stat[k])
            a=cc==k
            if npx<2 and m[a].max()<.25:continue
            votes=np.bincount(sid[a],weights=m[a])
            c=int(votes.argmax())
            box=[8*x,8*y,8*(x+w),8*(y+h)]
            out.append([c,float(m[a].max()),box])
        return out
    def predict(self,r):return self.read(self.similarity(r))
def plan():
    sample=json.loads(Path('sample.json').read_text())
    all0=json.loads(Path('all.json').read_text())
    extra=[dict(clip='7534_8253',tick=j,split='far') for j in range(6972,6988,3)]
    return list(dict.fromkeys([wire(w)for w in sample+all0+extra]))
def run(m,tag,wait=False):
    out={}
    for i,k in enumerate(plan()):
        r=load(k,m.level,wait)
        a=time.perf_counter()
        q=m.similarity(r)
        z=m.read(q)
        ms=(time.perf_counter()-a)*1000
        out[k]=dict(pred=z,ms=ms)
        np.savez_compressed(cache/f'{tag}_{k}.npz',s=q[0],n=q[1],m=q[2],ix=q[3].astype(np.int32))
        if i in [16,28,45] or i%50==0:
            Path(tag+'.json').write_text(json.dumps(out))
            print('saved',tag,i+1,flush=True)
    Path(tag+'.json').write_text(json.dumps(out))
    print('done',len(out))
if __name__=='__main__':
    import sys
    wait='--wait' in sys.argv
    run(Matcher(wait=wait),'prefix12',wait)
