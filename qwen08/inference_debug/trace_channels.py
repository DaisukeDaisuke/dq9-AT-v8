"""Locate large activation channels and their source in the last vision block."""
from pathlib import Path
import argparse
from collections import Counter
import json
import numpy as np
import torch
import torch.nn.functional as F
from qwen_visual import Encoder
from frozen_retrieve import frames


def summary(x):
    x=x.reshape(-1,x.shape[-1])
    n=x.norm(dim=-1).numpy()
    peak=x.abs().argmax(-1).numpy().tolist()
    rank=Counter(peak).most_common(6)
    squared=x.float().square()
    mass=squared.topk(4,dim=-1)[0].sum(-1)/(squared.sum(-1)+1.e-12)
    return dict(norm=np.percentile(n,[5,50,95,100]).round(3).tolist(),
                energy_top4=np.percentile(mass.numpy(),[5,50,95]).round(4).tolist(),
                most_common_peak_channel=rank)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path);p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--sample',type=int,default=10)
    a=p.parse_args()
    E=Encoder(a.model)
    rows,images=frames(a.cache,'dev')
    inds=np.linspace(0,len(images)-1,a.sample,dtype=int)
    stats={};chunks=[]
    for j in inds:
        z=E(images[j],hw=(384,512),layers=(0,4,8,10,11,12),merge=True,decompose=True)
        chunks.append(z)
    for k in chunks[0]:
        arr=torch.cat([q[k]for q in chunks],dim=0)
        stats[str(k)]=summary(arr)
        print(k,stats[str(k)],flush=True)
    pre=torch.cat([q[11]for q in chunks],dim=0)
    post=torch.cat([q[12]for q in chunks],dim=0)
    raw=post-pre
    s=summary(raw)
    print('Last block residual increment',s,flush=True)
    stats['block12_increment']=s
    strong_channel=stats['12']['most_common_peak_channel'][0][0]
    nrm=stats['12']['most_common_peak_channel'][0][1]
    print('peak channel',strong_channel,'tokens',nrm,flush=True)
    def desc(name,data):
        return (name,dict(q=np.percentile(data.detach().float().numpy(),[5,50,95]).round(4).tolist()))
    down=E.w['blocks.11.mlp.linear_fc2.weight'][strong_channel]
    proj=E.w['blocks.11.attn.proj.weight'][strong_channel]
    stats['peak_channel_parameters']=dict([
        desc('last_mlp_out',down),desc('last_attn_out',proj),
        desc('last_in',pre[...,strong_channel]),desc('last_out',post[...,strong_channel])
    ])
    a.out.write_text(json.dumps(stats,indent=1))


if __name__=='__main__':main()

