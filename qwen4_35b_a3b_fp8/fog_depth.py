"""Paired pixels only, not a renderer fog switch and not an inference filter.
The camera/geometry is frozen; a uniform 20% veil toward the ring median is
applied or approximately inverted. Both directions are kept, not tuned.
Different contrast response does not establish actual in-game fog.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from trace_depth import Native,Gallery,write,inspect,image

def window(im,b,xy):
    h,w=im.shape[:2];x,y=xy
    # a fixed 8 x 8 feature cell; the ring is the surrounding rectangle minus the label area plus two pixels.
    gx=(x//8)*8;gy=(y//8)*8
    s=im[gy:gy+8,gx:gx+8]
    l,t,r,d=b
    xx,yy=np.meshgrid(np.arange(w),np.arange(h))
    ring=(xx>=l-8)&(xx<=r+8)&(yy>=t-8)&(yy<=d+8)&~((xx>=l-2)&(xx<=r+2)&(yy>=t-2)&(yy<=d+2))
    assert ring.sum()>20
    return s.reshape(-1,3),im[ring]

def stats(im,b,xy):
    s,t=window(im,b,xy)
    q=np.median(s,axis=0);u=np.median(t,axis=0)
    l=np.array([.0722,.7152,.2126])
    return dict(rgb_distance=float(np.linalg.norm(q-u)),luma_delta=float((q-u)@l),
            cell_luma_std=float(np.std(s@l)),ring_luma_std=float(np.std(t@l)),
            bg_luma=float(u@l),cell_luma=float(q@l),box_area=float((b[2]-b[0])*(b[3]-b[1])))

def variations(im,b,xy):
    _,around=window(im,b,xy);u=np.median(around,axis=0)
    pix=im.astype(np.float32)
    for i,v in enumerate((pix,.8*pix+.2*u,(pix-.2*u)/.8)):
        yield i,np.clip(np.rint(v),0,255).astype(np.uint8),float(((v<0)|(v>255)).mean())

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',choices=('4','38'),default='4');ap.add_argument('--cache',type=Path)
    ap.add_argument('--cases',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    import json
    d=json.loads(a.cases.read_bytes());out={}
    net=Native(a.model,20)
    sig=net.digest();g=Gallery(net,(10,20),sig,a.cache)
    for r in d:
        b,xy=r['box'],r['xy'];x,y=[k//8 for k in xy]
        im=image(Path('frames')/(r['key']+'.png'));z={}
        region=np.zeros((24,32),bool);region[y,x]=True
        for k,p,clip in variations(im,b,xy):
            score={};n=stats(p,b,xy);n['clipping_fraction']=clip
            for j,f in net.run([p],(10,20)).items():
                v,_=inspect(g,j,f,x,y,b,region)
                score[j]={c:v[c]for c in ('s','r','n','margin','winner','roi_vote','cell_component','local_raw','local_icon')}
            z[k]=dict(stats=n,taps=score)
        out[r['case']]=dict(type=r['type'],results=z)
        print('PHOTOMETRIC',r['case'],[round(z[i]['taps'][10]['margin'],3)for i in z],[round(z[i]['taps'][20]['margin'],3)for i in z],flush=True)
    assert sig==net.digest()
    write(a.out,dict(synthetic=True,amplitude=.2,cases=out))
if __name__=='__main__':main()

