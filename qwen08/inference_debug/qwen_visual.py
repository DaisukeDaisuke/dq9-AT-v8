"""FP32 computation directly from the official Qwen3.5-0.8B weights.
Only vision tensors are loaded; no modifications, gradients, or fitting.
Images are stretched only in preprocessing if the caller requests a new grid.
Patch order is row-major; it is converted to the 2x2 merger order at the end.
"""
from pathlib import Path
import json
import math
import mmap
import os
import struct
import warnings
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.getenv("VTHREADS", "4")))


def read_vision(path):
    path = Path(path)
    with path.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        if not (2 <= n <= 32 << 20): raise ValueError("Invalid safetensors file")
        hdr = json.loads(f.read(n))
        prefixes = {k.split("patch_embed.")[0] for k in hdr if "visual.patch_embed." in k}
        if len(prefixes) != 1: raise ValueError(f"Expected one visual block, found {prefixes}")
        prefix, = prefixes
        types = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        out = {}
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for k, v in hdr.items():
                if not k.startswith(prefix): continue
                lo, hi = v["data_offsets"]
                x = 8+n+lo
                if x < 8+n or 8+n+hi > len(mm): raise ValueError("Truncated tensors")
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", "The given buffer is not writable")
                    raw = torch.frombuffer(mm, dtype=types[v["dtype"]], offset=x, count=math.prod(v["shape"]))
                out[k[len(prefix):]] = raw.reshape(tuple(v["shape"])).float().clone()
                del raw
    return out


class Encoder:
    def __init__(self, model, weight=None):
        self.w = read_vision(model) if weight is None else weight
        self.patch = self.w["patch_embed.proj.weight"].sum(2)
        assert self.patch.shape == (768, 3, 16, 16)
        self.fixed_pos = self.w["pos_embed.weight"].view(1, 48, 48, 768).permute(0, 3, 1, 2)
        self.grids = {}

    def grid(self, h, wid):
        if (h, wid) not in self.grids:
            pos = F.interpolate(self.fixed_pos, size=(h,wid), mode="bilinear", align_corners=True)
            pos = pos.flatten(2).transpose(1,2).contiguous()
            rc = torch.cartesian_prod(torch.arange(h), torch.arange(wid)).float()
            freqs = 10000**(-torch.arange(0,32,2).float()/32)
            ang = (rc[...,None]*freqs).flatten(1).repeat(1,2)
            self.grids[h,wid]=(pos,ang.cos(),ang.sin())
        return self.grids[h,wid]

    @torch.inference_mode()
    def __call__(self, bgr, hw=None, layers=(4,8,12), merge=False, decompose=False):
        if bgr.ndim==3:bgr=bgr[None]
        x = torch.from_numpy(bgr[...,::-1].copy()).permute(0,3,1,2).float().div_(127.5).sub_(1)
        hh, ww = tuple(x.shape[-2:]) if hw is None else hw
        if hh%16 or ww%16: raise ValueError("Image dimensions must be multiples of 16")
        if (hh,ww) != tuple(x.shape[-2:]):
            x = F.interpolate(x, (hh,ww), mode="bilinear", align_corners=False)
        B,h,wid=len(x),hh//16,ww//16
        position,c,s=self.grid(h,wid)
        def rope(a):
            u,v=a.chunk(2,-1)
            return a*c+torch.cat([-v,u],-1)*s
        def op(f,t,n,prefix=""):
            return f(t,self.w[prefix+n+".weight"],self.w[prefix+n+".bias"])
        def norm(t,weight,bias):
            return F.layer_norm(t,(768,),weight,bias,1.e-6)
        x = op(lambda y,u,v: F.conv2d(y,self.patch,v,stride=16),x,"patch_embed.proj").flatten(2).transpose(1,2)
        ans={}
        if -1 in layers:ans[-1]=x.view(B,h,wid,768)
        x=x+position
        if 0 in layers:ans[0]=x.view(B,h,wid,768)
        for j in range(12 if merge else max(0,max(layers))):
            b=f"blocks.{j}."
            q,k,v=op(F.linear,op(norm,x,"norm1",b),"attn.qkv",b).reshape(B,-1,3,12,64).permute(2,0,3,1,4)
            attn=F.scaled_dot_product_attention(rope(q),rope(k),v).transpose(1,2).reshape(B,-1,768)
            attn_res=op(F.linear,attn,"attn.proj",b)
            x=x+attn_res
            u=op(F.linear,op(norm,x,"norm2",b),"mlp.linear_fc1",b)
            mlp_res=op(F.linear,F.gelu(u,approximate="tanh"),"mlp.linear_fc2",b)
            x=x+mlp_res
            if decompose and j==11:
                ans["late_attention_increment"]=attn_res.view(B,h,wid,768)
                ans["late_mlp_increment"]=mlp_res.view(B,h,wid,768)
            if (j+1) in layers:ans[j+1]=x.view(B,h,wid,768)
        if merge:
            if h%2 or wid%2:raise ValueError("Merger requires an even patch grid")
            x=op(norm,x,"merger.norm").view(B,h//2,2,wid//2,2,768).permute(0,1,3,2,4,5).reshape(B,h//2,wid//2,3072)
            ans["merged"]=op(F.linear,F.gelu(op(F.linear,x,"merger.linear_fc1")),"merger.linear_fc2")
        return ans

