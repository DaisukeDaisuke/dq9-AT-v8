"""Query-only residual control at a measured transition; no parameter writes.
At each selected block, compare identical final-layer references against the
entry, attention residual, full result, and one residual omitted at a time.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from trace_depth import Native,Gallery,images,inspect,read,write
from match4 import confirmed

def extra(g,j,z,r):
    b=r['box'];x,y=[p//8 for p in r['xy']]
    yy,xx=np.indices((24,32));roi=(8*xx+4>=b[0])&(8*xx+4<=b[2])&(8*yy+4>=b[1])&(8*yy+4<=b[3])
    q,_=inspect(g,j,z,x,y,b,roi)
    _,t=g.match(j,z)
    o=(g.ix[j].geom[t['ix'],0]==3)&(t['m']>=.075)&(t['s']>=.35)&roi
    out={k:q[k]for k in ['margin','s','n','r','winner','roi_vote','local_raw','local_icon','icon','raw']}
    out['cell_votes']=[[int(8*x+4),int(8*y+4),float(t['m'][y,x])]for y,x in zip(*np.nonzero(o))]
    return out

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=('4','38'),default='4')
    p.add_argument('--cache',type=Path);p.add_argument('--probes',type=Path,required=True)
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',nargs='+',required=True)
    a=p.parse_args()
    original=read(a.trace);assert original['unchanged']
    rows={r['case']:r for r in read(a.probes)}
    first={}
    for k in a.cases:
        name,sep,point=k.partition(':')
        case=original['cases'][name]
        if sep:
            j=int(point);assert 1<=j<=20
            first[k]=j
            continue
        hits=[j for j in range(1,21)if case['solo'][str(j)]['local_confirmed']]
        if hits:first[k]=hits[0]
    if not first:return
    net=Native(a.model,20);sig=net.digest();g=Gallery(net,sorted(set(first.values())),sig,a.cache)
    out={}
    for key,j in first.items():
        r=rows[key.split(':')[0]];old,cur=images(r['key']);values={}
        for k,ims in enumerate(([cur],[old,cur])):
            base=net.run(ims,[j-1,100+j,j]);skip_att=net.run(ims,[j],drop=(j,1))[j];skip_mlp=net.run(ims,[j],drop=(j,2))[j]
            err=float((base[100+j]-skip_mlp).norm()/base[100+j].norm())
            mx=float((base[100+j]-skip_mlp).abs().max())
            print('MLP-omitted vs tap',key,j,k,err,mx,flush=True)
            assert err<1e-5
            states=[base[j-1],base[100+j],base[j],skip_att]
            values[k]={i:extra(g,j,z,r)for i,z in enumerate(states)}
        from trace_depth import center_match
        for i,v in values[0].items():
            p=values[1][i]['raw'];b=v['icon']
            v['verdict']=center_match(r['box'],[q for q in b if q[0]!=3 or confirmed(q[2],p)])
        out[key]=dict(layer=j,condition=values)
        print(a.model,key,j,'entry/A/full/no-A',
              [(i,d['roi_vote'],d['local_raw'],d['verdict'])for i,d in values[0].items()],flush=True)
    assert net.digest()==sig
    write(a.out,dict(unchanged=True,cases=out))
if __name__=='__main__':main()

