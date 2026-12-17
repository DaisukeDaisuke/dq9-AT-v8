"""Offline attribution only. Never called by the detector. GT names/boxes used solely to diagnose failures.
Freezing the two nearest reference vectors at layer 12 makes the logit difference a linear projection of
the residual stream divided by a fixed norm. Report an exact telescoping reconstruction, not gradients."""
from tower import *
from retrieval import Matcher,desc,load,wire
import cv2 as cv
cv.setNumThreads(1)
# Explicit original failures (4 misses, 2 extra) and two correct positives from the 47. 
cases=json.loads(Path('probe_cases.json').read_bytes())
@torch.inference_mode()
def main(out_file='audit_paths.json'):
    t=Tower(12)
    bank=Matcher()
    negnames=[x for x,r in bank.meta.items()if not r]
    posnames={w['idx']:x for x,rr in bank.meta.items()for w in rr}
    out=[]
    for name,sid,box,group in cases:
        r=load(name,12);z=desc(r).reshape(-1,1152)
        l,u,x,y=box
        pixels=[i for i in range(768)if l<=8*(i%32)+4<x and u<=8*(i//32)+4<y]
        pick=torch.tensor(pixels)
        ids=torch.from_numpy(np.flatnonzero(bank.geom[:,0]==sid))
        ps,pi=(z[pick]@bank.p[ids].T).max(-1);ns,ni=(z[pick]@bank.n.T).max(-1)
        pivot=int(((ps-ns)/(1-ns).clamp_min(1.e-6)).argmax())
        i=pixels[pivot];pos=int(ids[pi[pivot]]);neg=int(ni[pivot])
        ref=bank.p[pos]-bank.n[neg];gap=float(ps[pivot]-ns[pivot])
        inv=float((r[i//32,i%32]-r.mean((0,1))).norm())
        def project(x):return float(((x[i]-x.mean(0))*ref).sum())
        terms=[];hooks=[]
        def push(j,s,a):
            p=raster(a).reshape(-1,1152);v=project(p);c=float((p[i,514]-p[:,514].mean())*ref[514])
            terms.append(dict(block=j,part=s,projection=v,axis514=c))
        hooks.append(t.model.blocks[0].register_forward_pre_hook(lambda _,a:push(0,'stem',a[0])))
        for j,k in enumerate(t.model.blocks,1):
            for key,p in [('attention',k.attn),('mlp',k.mlp)]:
                hooks.append(p.register_forward_hook(lambda _,a,y,j=j,key=key:push(j,key,y)))
        x=t([cv.imread('frames/'+name+'.png')])[12].reshape(-1,1152)
        for q in hooks:q.remove()
        den=float((x[i]-x.mean(0)).norm())
        cum=0.
        for w in terms:
            w['projection']/=den;w['axis514']/=den;cum+=w['projection'];w['cumulative']=cum
        error=abs(cum-project(x)/den)
        j,idx,rx,ry,*_=bank.geom[pos].tolist()
        record=dict(key=name,sid=sid,group=group,box=box,xy=[8*(i%32)+4,8*(i//32)+4],score_positive=float(ps[pivot]),score_negative=float(ns[pivot]),
         positive_ref=[posnames[idx],rx,ry],negative_ref=[negnames[neg//768],8*(neg%32)+4,8*((neg%768)//32)+4],
         score_gap_fp16_cache=gap,score_gap_fp32=project(x)/den,axis514=sum(w['axis514']for w in terms),reconstruction_error=error,
         components=terms)
        print(name,sid,group,record['xy'],record['positive_ref'],record['negative_ref'],*[round(a,5)for a in (gap,record['axis514'],error)],[(w['block'],w['part'],round(w['projection'],3))for w in sorted(terms,key=lambda q:abs(q['projection']),reverse=True)[:3]])
        out.append(record)
    Path(out_file).write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
