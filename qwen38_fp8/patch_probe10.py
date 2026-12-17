"""Measure the true single-cell gate before any weight change. Fixed winning targets, mean-centred residual stream."""
from gallery10 import *
from tower import raster,packed
from evaluate import read,truth,match,unique,full,sample
import history
K='4697_4910_1165';XY=[132,52]
def coords():
    a=read('ten_audit.json');cases={}
    for r in a['targets']:
        cases[r['key']]=dict(group='miss'if r['key']==K else 'hit',xy=max(r['metal_cells'],key=lambda z:z['m'])['xy'])
    for r in a['extra']:
        cases[r['key']]=dict(group='extra',xy=max([c for c in r['voters']if c['sid']==3],key=lambda z:z['m'])['xy'])
    assert cases[K]['xy']==XY
    return cases
def flat(z):return raster(z)[0].reshape(768,-1)
@torch.inference_mode()
def probe():
    t=Tower(10);ix=index(t);rule=Coverage();cases=coords()
    meta=read('ref.json');pos={z['idx']:k for k,rows in meta.items()for z in rows}
    neg=[k for k,rows in meta.items()if not rows]
    taps=[];rec={}
    t.model.blocks[0].register_forward_pre_hook(lambda _,a:taps.append(('stem',0,None,None,flat(a[0]))))
    for i,k in enumerate(t.model.blocks,1):
        for part,p in [('attn',k.attn.proj),('mlp',k.mlp.linear_fc2)]:
            p.register_forward_hook(lambda mod,a,y,i=i,part=part:taps.append((part,i,mod,flat(a[0]),flat(y))))
    for k in dict.fromkeys([K]+list(cases)):
        r=cases[k];x,y=(v//8 for v in r['xy']);j=y*32+x
        taps.clear();z=t([cv.imread('frames/'+k+'.png')])[10][0]
        p,q=predict(ix,rule,z);s,n,m,ii=q['s'],q['n'],q['m'],q['ix']
        u=desc(z.half().float())[y,x]
        negi=int((ix.n@u).argmax());pi=int(ii[y,x])
        sid,idx,px,py,*rest=ix.geom[pi];assert sid==3
        _,cc,st,_=cv.connectedComponentsWithStats(((m>=.075)&(s>=.35)).astype(np.uint8),8)
        sz=int(st[cc[y,x],4]);tau=.25 if sz==1 else .075
        assert sz>=1 and cc[y,x]>0
        den=(z[y,x]-z.mean((0,1))).norm()
        at=dict(group=r['group'],xy=r['xy'],s=float(s[y,x]),n=float(n[y,x]),m=float(m[y,x]),component=sz,tau=tau,
            pos=[pos[idx],int(px),int(py)],neg=[neg[negi//768],8*(negi%32)+4,8*((negi%768)//32)+4],pos_i=pi,neg_i=negi,norm=float(den))
        for what,th in [('gap',0.),('gate',tau)]:
            target=ix.p[pi]-(1-th)*ix.n[negi]
            terms=[]
            for part,layer,mod,a,h in taps:
                v=(h[j]-h.mean(0))@target/den
                row=dict(part=part,layer=layer,score=float(v))
                if mod is not None:
                    terms0=(a[j]-a.mean(0))*(mod.weight.T@target)/den
                    row['err']=abs(float(terms0.sum()-v))
                    if part=='attn':row['heads']=terms0.reshape(16,-1).sum(1).tolist()
                    else:
                        chosen=terms0.abs().topk(6).indices
                        row['largest']=[[int(i),float(terms0[i])]for i in chosen]
                terms.append(row)
            at[what]=dict(parts=terms,exact=sum(z['score']for z in terms)-th,stored=at['s']-(1-th)*at['n']-th)
        rec[k]=at
        print(k,at['group'],at['pos'],at['neg'],at['component'],*[round(at[v],5)for v in ('s','n','m')],round(at['gate']['exact'],5),flush=True)
        if k==K:
            print('gap',[(v['layer'],v['part'],round(v['score'],5))for v in at['gap']['parts']],flush=True)
            print('gate',[(v['layer'],v['part'],round(v['score'],5))for v in at['gate']['parts']],flush=True)
            print('last',at['gate']['parts'][-2:],flush=True)
        Path('patch_probe10.json').write_text(json.dumps(rec,indent=1))
if __name__=='__main__':probe()
