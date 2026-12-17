"""Official Qwen3.8-27B-FP8 ViT prefix, no language model, no merger, no fitting."""
from pathlib import Path
import os,time,json,hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel,Qwen3_5VisionConfig,Qwen3_5VisionRotaryEmbedding
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from download_fp8 import REV,D
torch.set_num_threads(int(os.getenv('VTHREADS','6')))
def load_w(depth,attention_only=False):
    if attention_only:assert depth==10
    h=(D/'header.bin').read_bytes()
    manifest=D/'manifest_10a.json'
    if not (manifest.exists() and (attention_only or depth<10)):
        manifest=min((q for q in D.glob('manifest_*.json') if q.stem.split('_')[-1].isdigit() and int(q.stem.split('_')[-1])>=depth),key=lambda p:int(p.stem.split('_')[-1]))
    man=json.loads(manifest.read_bytes())
    assert man['model']=='Qwen/Qwen3.8-27B-FP8'and man['revision']==REV and man['header_sha256']==hashlib.sha256(h).hexdigest()
    src=json.loads(h[8:]);w={}
    for r in man['files']:
        a,b=r['begin'],r['end'];keep=[]
        for k,v in src.items():
            if not k.startswith('model.visual.'):continue
            if '.merger.' in k:continue
            if attention_only and k.startswith('model.visual.blocks.9.') and not ('.attn.' in k or '.norm1.' in k):continue
            if '.blocks.' in k and int(k.split('.')[3])>=depth:continue
            i,j=[z+len(h)for z in v['data_offsets']]
            if i>=a and j<=b:keep.append((k.removeprefix('model.visual.'),v,i-a,j-a))
        if not keep:continue
        x=bytearray((D/r['file']).read_bytes())
        assert len(x)==b-a and hashlib.sha256(x).hexdigest()==r['sha256']
        for k,v,i,j in keep:
            assert v['dtype']=='BF16' and (j-i)==2*np.prod(v['shape'])
            w[k]=torch.frombuffer(x,dtype=torch.bfloat16,count=(j-i)//2,offset=i).view(*v['shape']).float()
            assert torch.isfinite(w[k]).all()
    assert len(w)==3+12*depth-6*int(attention_only)
    return w
def raster(x,B=1,H=24,W=32):
    return x.view(B,H//2,W//2,2,2,-1).permute(0,1,3,2,4,5).reshape(B,H,W,-1)
def packed(x):
    b,h,w,c=x.shape
    return x.view(b,h//2,2,w//2,2,c).permute(0,1,3,2,4,5).reshape(-1,c)
class NoMLP(nn.Module):
    def forward(self,x):return torch.zeros_like(x)
class Tower:
    def __init__(self,depth,device='cpu',precision=torch.float32,attention_only=False):
        self.depth=depth;self.device=torch.device(device)
        self.proc=Qwen2VLImageProcessorPil.from_pretrained(str(D),local_files_only=True)
        conf=json.loads((D/'config.json').read_bytes())['vision_config']
        assert conf['depth']==27 and conf['hidden_size']==1152
        conf['depth']=depth
        c=Qwen3_5VisionConfig(**conf);c._attn_implementation='sdpa'
        with torch.device('meta'):m=Qwen3_5VisionModel(c)
        m.merger=nn.Identity()
        m.rotary_pos_emb=Qwen3_5VisionRotaryEmbedding(36)
        if attention_only:
            assert depth==10
            m.blocks[9].norm2=nn.Identity()
            m.blocks[9].mlp=NoMLP()
        m.load_state_dict(load_w(depth,attention_only),assign=True,strict=True)
        self.model=m.eval().requires_grad_(False).to(device=self.device,dtype=precision)
        self.nparams=sum(p.numel()for p in m.parameters())
        print('depth',self.depth,'tensors',len(m.state_dict()),'params',self.nparams,'device',self.device,'dtype',precision)
    def prep(self,bgr,scale=2):
        ims=[]
        for im in bgr:
            img=Image.fromarray(im[:,:,::-1])
            if scale!=1:img=img.resize((img.width*scale,img.height*scale),Image.Resampling.BICUBIC)
            ims.append(img)
        inputs=self.proc(images=ims,return_tensors='pt')
        pix=inputs.pixel_values.to(self.device);grid=inputs.image_grid_thw.to(self.device)
        h,w=map(int,grid[0,1:]);assert (h,w)==(12*scale,16*scale)
        return pix,grid
    @torch.inference_mode()
    def __call__(self,bgr,taps=(),scale=2):
        b=len(bgr);h,w=12*scale,16*scale;feat={};hooks=[]
        for j in taps:
            if j==0:hooks.append(self.model.blocks[0].register_forward_pre_hook(lambda _,args:feat.update({0:raster(args[0],b,h,w)})))
            else:hooks.append(self.model.blocks[j-1].register_forward_hook(lambda _,a,y,j=j:feat.update({j:raster(y,b,h,w)})))
        try:
            pix,grid=self.prep(bgr,scale)
            y=self.model(pix,grid_thw=grid).last_hidden_state
            assert y.shape==(b*h*w,1152)
            feat[self.depth]=raster(y,b,h,w)
            return feat
        finally:
            for q in hooks:q.remove()
