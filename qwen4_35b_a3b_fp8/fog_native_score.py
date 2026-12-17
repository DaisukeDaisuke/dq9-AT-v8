"""Apply the frozen image matcher to paired *rendered* fog-on/off fields.
Independent visual boxes are a private evaluator input, not fed to inference.
This is a separately replayed DQ9 scene, not the original recorded anchors.
"""
import argparse,hashlib
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from trace_depth import Native,Gallery,inspect,read,write
from score4 import process

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',choices=('4','38'),default='4')
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--boxes',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cache',type=Path)
    ap.add_argument('--points',type=int,nargs='+',default=[9,10,11,12,20])
    a=ap.parse_args()
    rect=read(a.boxes);native=read(a.root/'metrics.json')
    assert set(rect)==set(native) and all(d['same_state'] and d['only_fog_before'] and d['only_fog_after'] and d['bottom_diff_pixels']>0 for d in native.values())
    net=Native(a.model,20);sig=net.digest();g=Gallery(net,a.points,sig,a.cache)
    out={};aggregate={j:{k:np.zeros(3,np.int64)for k in (0,1)}for j in a.points}
    for t,row in rect.items():
        results={}
        for side in (0,1):
            im=cv.imread(str(a.root/(t+'_'+str(side)+'.png')))
            assert im.shape==(384,256,3)
            frame=im[192:].copy()
            blocks=net.run([frame],a.points)
            results[side]={}
            for j,z in blocks.items():
                (_,_,raw,_),_=g.match(j,z);p=[x for x in raw if x[0]==3]
                b=row.get('box')
                v=process([[3,b]]if b is not None else [],p)
                aggregate[j][side]+=v
                d={'total_metal_boxes':len(p),'score':v.tolist()}
                if b is not None:
                    x,y=[u//8 for u in row['xy']]
                    r=np.zeros((24,32),bool);r[y,x]=True
                    s,_=inspect(g,j,z,x,y,b,r)
                    d.update({k:s[k]for k in ('s','n','margin','winner','cell_component','local_raw')})
                results[side][j]=d
            print(t,side,{j:(p['score'],p.get('margin'))for j,p in results[side].items()},flush=True)
        out[t]=results
    assert sig==net.digest()
    write(a.out,dict(by_frame=out,total={j:{side:x.tolist()for side,x in z.items()}for j,z in aggregate.items()}))
if __name__=='__main__':main()

