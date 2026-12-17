"""Rebuild both reference and query streams for the ten-block detector. Audit every ID-3 false acceptance and true site.
Trace last-layer class-vs-background margin to individual MLP output weights and attention heads of each residual branch.
A controlled, independent intervention removes the same nine incoming edges at channel 514 on both sides of the comparison."""
from branch import Index
from tower import *
from retrieval import desc
from footprint import Coverage
from evaluate import read,wire,truth,match,unique,full,sample
import cv2 as cv
cv.setNumThreads(1)
def wanted():
    d=read('prefix10_footprint.json');requests={}
    for w in unique(full+sample):
        k=wire(w);p=d[k]['pred'];g=truth(w);m=match(g,p,'typed_point')
        if any(c==3 for c,_ in g)or any(c==3 for c,*_ in p):
            row=dict(base=p,fp_indices=[j for j,(c,*_)in enumerate(p)if c==3 and not any(y==j for x,y in m)],
                 target=[b for c,b in g if c==3])
            requests[k]=row
    return requests
def stage_contrib(part,layer,component,u,feat,xy,ref,den):
    index=xy[1]*32+xy[0]
    z=feat[index]-feat.mean(0)
    value=float(z@ref/den)
    p=dict(layer=layer,part=part,margin=value,channel514=float(z[514]*ref[514]/den))
    if component is None:return p
    a=u[index]-u.mean(0)
    coeff=component.weight.T@ref/den
    term=a*coeff
    p['error']=abs(float(term.sum())-value)
    if part=='attn':
        terms=term.reshape(16,-1).sum(1)
        p['top_heads']=[[int(j),float(terms[j])] for j in terms.abs().topk(3).indices]
    else:
        p['top_neurons']=[dict(id=int(j),activation=float(a[j]),projected_weight=float(coeff[j]),margin=float(term[j]))for j in term.abs().topk(3).indices]
    return p
@torch.inference_mode()
def run():
    model=Tower(10)
    meta=read('ref.json');pos={z['idx']:k for k,rows in meta.items()for z in rows}
    neg=[k for k,rows in meta.items()if not rows]
    w=model.model.blocks[9].mlp.linear_fc2.weight[514]
    changed=(w>.5).nonzero().flatten()
    assert changed.tolist()==[766,770,840,1281,2511,3125,3516,3576,3708]
    info={}
    def store(_,a,y):info['u']=a[0]
    model.model.blocks[9].mlp.linear_fc2.register_forward_hook(store)
    def both(im):
        z=model([im])[10][0]
        alt=z.clone()
        alt[...,514]-=raster((info['u'][:,changed]@w[changed]).unsqueeze(1))[0,...,0]
        return z.half().float(),alt.half().float()
    ix=Index();cf=Index();rule=Coverage();t=time.perf_counter()
    for i,(k,objs)in enumerate(meta.items()):
        a,b=both(cv.imread('refs/'+k+'.png'))
        ix.append(a,objs);cf.append(b,objs)
        if i%25==0:print('ROM',i,round(time.perf_counter()-t,2),flush=True)
    ix.finalize();cf.finalize()
    taps=[]
    def rasterflat(z):return raster(z).reshape(768,-1)
    model.model.blocks[0].register_forward_pre_hook(lambda _,a:taps.append(('stem',0,None,None,rasterflat(a[0]))))
    for i,k in enumerate(model.model.blocks,1):
        for name,p in [('attn',k.attn.proj),('mlp',k.mlp.linear_fc2)]:
            p.register_forward_hook(lambda layer,a,y,i=i,name=name:taps.append((name,i,layer,rasterflat(a[0]),rasterflat(y))))
    requests=wanted();records=[];probes=[]
    for k,r in requests.items():
        taps.clear();im=cv.imread('frames/'+k+'.png')
        a,b=both(im)
        qa=dict(zip(['s','n','m','ix'],ix.similarity(a)))
        qb=dict(zip(['s','n','m','ix'],cf.similarity(b)))
        base=rule.apply(qa)[2];alt=rule.apply(qb)[2]
        keys=lambda p:[(c,box)for c,v,box in p]
        assert keys(base)==keys(r['base']),k
        ss=qa['s'];ns=qa['n'];marg=qa['m'];ids=ix.geom[qa['ix'],0]
        n,cc,stats,_=cv.connectedComponentsWithStats(((marg>=.075)&(ss>=.35)).astype(np.uint8),8)
        # Preserve the mapping from surviving component to the detector's final box index.
        survived=[];j=0;ev=rule.apply(qa)[3]
        for c in range(1,n):
            active=cc==c
            if int(active.sum())<2 and float(marg[active].max())<.25:continue
            if ev[j]['keep']:survived.append(c)
            j+=1
        assert j==len(ev) and len(survived)==len(base)
        true_z=sum(v[-1]for v in taps)
        zz=desc(a)
        def explain(x,y):
            p=int(qa['ix'][y,x]);u=zz[y,x];negidx=int((ix.n@u).argmax())
            ref=ix.p[p]-ix.n[negidx]
            den=(true_z[y*32+x]-true_z.mean(0)).norm()
            detail=[stage_contrib(*row,(x,y),ref,den)for row in taps]
            sid,idx,px,py,*_=ix.geom[p].tolist()
            return dict(xy=[8*x+4,8*y+4],sid=sid,pos=[pos[idx],px,py],neg=[neg[negidx//768],8*(negidx%32)+4,8*((negidx%768)//32)+4],
              s=float(ss[y,x]),n=float(ns[y,x]),m=float(marg[y,x]),channel514=sum(z['channel514']for z in detail),
              gap_half=float(ss[y,x]-ns[y,x]),gap_from_terms=sum(z['margin']for z in detail),
              max_layer_error=max(z.get('error',0)for z in detail),terms=detail)
        for j in r['fp_indices']:
            active=cc==survived[j];cells=[]
            for y,x in zip(*np.where(active)):
                cells.append(explain(int(x),int(y)))
            keep=any(cl==3 and max(0,min(box[2],base[j][2][2])-max(box[0],base[j][2][0]))*max(0,min(box[3],base[j][2][3])-max(box[1],base[j][2][1]))>0 for cl,v,box in alt)
            records.append(dict(key=k,box=base[j][2],peak=base[j][1],voters=cells,after_edge_cut=alt,retained_on_cut=keep))
            print('extra',k,[(z['xy'],z['sid'],z['pos'],round(z['m'],4))for z in cells],keep,flush=True)
        for l,t0,u,v in r['target']:
            cells=[]
            for y,x in zip(*np.where((ids==3)&(ss>=.35)&(marg>=.075))):
                if l<=8*x+4<=u and t0<=8*y+4<=v:
                    cells.append(dict(xy=[int(8*x+4),int(8*y+4)],m=float(marg[y,x]),winner=pos[int(ix.geom[qa['ix'][y,x],1])]))
            probes.append(dict(key=k,metal_cells=cells,output=base,after_edge_cut=alt))
    report=dict(depth=10,edges=changed.tolist(),extra=records,targets=probes)
    Path('ten_audit.json').write_text(json.dumps(report,indent=1))
    print('done',len(records),len(probes),'in',time.perf_counter()-t)
if __name__=='__main__':run()
