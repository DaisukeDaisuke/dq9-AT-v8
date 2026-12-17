"""Frozen official DeepSeek-V4.1-Flash-1214 vision blocks on CPU, until a
selected depth. No text stack, aligner, final vision norm, or parameter edits.
Audited upstream modules are read from separately pinned local source files.
"""
from dataclasses import dataclass
from importlib.util import spec_from_file_location,module_from_spec
import hashlib,io,json,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image,ImageOps
from safetensors import safe_open
from fetch_1214_vision import REV,ID,KNOWN,check
PIN={'inference/vision.py':'5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c',
     'inference/image_processor.py':'a7879f4e2459d35f23f6aa61d6eaa8d287e8a7c501bfe304864237b18ed2efe6'}
torch.set_num_threads(int(os.environ.get('VTHREADS','6')))
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def module(src,file):
    p=src/file
    check(sha(p.read_bytes())==PIN[file],'official source changed: '+file)
    spec=spec_from_file_location('ds1214_'+p.stem,p)
    mod=module_from_spec(spec)
    # The official image processor defines a dataclass and needs its own module name in sys.modules.
    import sys
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

@dataclass(frozen=True)
class Geometry:
    width:int
    height:int
    resized_w:int
    resized_h:int
    left:int
    top:int
    size:int=14
    @property
    def rows(self):return self.height//self.size
    @property
    def cols(self):return self.width//self.size
    @property
    def sx(self):return self.resized_w/256
    @property
    def sy(self):return self.resized_h/192
    @property
    def edges_x(self):return (np.arange(self.cols+1)*self.size-self.left)/self.sx
    @property
    def edges_y(self):return (np.arange(self.rows+1)*self.size-self.top)/self.sy
    @property
    def centers_x(self):return (self.edges_x[:-1]+self.edges_x[1:])*.5
    @property
    def centers_y(self):return (self.edges_y[:-1]+self.edges_y[1:])*.5
    def xy(self,c,r):return float(self.centers_x[c]),float(self.centers_y[r])
    def cell(self,x,y):
        return min(self.cols-1,max(0,int((x*self.sx+self.left)//self.size))),min(self.rows-1,max(0,int((y*self.sy+self.top)//self.size)))
    def info(self):
        return dict(input=[256,192],raster=[self.width,self.height],resized_content=[self.resized_w,self.resized_h],
            padding=[self.left,self.top,self.width-self.resized_w-self.left,self.height-self.resized_h-self.top],
            grid=[self.cols,self.rows],stride_in_source=[self.size/self.sx,self.size/self.sy],
            scale_xy=[self.sx,self.sy],first_cell_center=list(self.xy(0,0)),last_cell_center=list(self.xy(self.cols-1,self.rows-1)))

def as_patches(im,rows,cols):
    x=torch.from_numpy(np.asarray(im,dtype=np.float32)).permute(2,0,1)/255
    x=((x-.5)/.5).to(torch.bfloat16)
    return x.reshape(3,rows,14,cols,14).permute(1,3,0,2,4).reshape(rows*cols,3,14,14)

class Native:
    def __init__(self,store,src,depth,dtype=torch.float32):
        self.src=Path(src);self.store=Path(store);self.depth=depth;self.dtype=dtype
        self.V=module(self.src,'inference/vision.py')
        self.P=module(self.src,'inference/image_processor.py')
        f=self.src/'config.json'
        check(sha(f.read_bytes())==KNOWN['config.json'],'unexpected official config')
        c=read(f)['vision_config']
        check(c['num_hidden_layers']==32 and c['patch_size']==14 and c['hidden_size']==1024,'different vision config')
        self.args=SimpleNamespace(vision_dim=c['hidden_size'],vision_n_heads=c['num_attention_heads'],
            vision_n_layers=depth,vision_patch_size=c['patch_size'],vision_rope_theta=c['rope_theta'],
            vision_inter_dim=c['intermediate_size'],vision_downsample_ratio=c['downsample_ratio'],
            vision_max_n_token=c['max_image_tokens'],vision_min_pixels=c['min_pixels'],vision_max_wh_ratio=c['max_wh_ratio'])
        self.geoms={}
        for mode in ('official','matched'):
            p,g=self.prep(np.zeros((192,256,3),np.uint8),mode,verify=True)
            self.geoms[mode]=g
        for f in sorted(self.store.glob('visual-*.safetensors')):
            d=read(f.with_suffix('.json'))
            if d['layers']>=depth:break
        else:raise FileNotFoundError('obtain vision prefix with fetch_1214_vision.py')
        check(d['revision']==REV and d['model']==ID and d['config']==c,'wrong weight manifest')
        w={}
        with safe_open(f,framework='pt',device='cpu')as q:
            check(set(q.keys())==set(d['tensors']),'state keys')
            for k in q.keys():
                if d['tensors'][k]['layer']>depth:continue
                v=q.get_tensor(k);r=d['tensors'][k]
                check(sha(v.view(torch.uint8).numpy())==r['sha256'] and list(v.shape)==r['shape'],'tensor hash/shape')
                check(str(v.dtype)=={'BF16':'torch.bfloat16','F32':'torch.float32','F16':'torch.float16'}[r['dtype']],'tensor dtype')
                # Preserve BF16 pixel pre-rounding; expose the same FP32 CPU condition as the Qwen runs.
                w[k.removeprefix('vision.')]=v.to(dtype)
        with torch.device('meta'):net=self.V.ViT(self.args)
        net.norm=torch.nn.Identity()
        net.load_state_dict(w,strict=True,assign=True)
        self.nn=net.eval().requires_grad_(False)
        self.fp=d['sha256']
        print('DeepSeek vision',depth,len(w),str(dtype),self.fp,self.geoms['official'].info(),flush=True)

    def prep(self,bgr,mode,verify=False):
        check(bgr.shape==(192,256,3)and bgr.dtype==np.uint8,'query is DQ9 field')
        im=Image.fromarray(bgr[:,:,::-1])
        if mode=='official':
            _,_,h,w=self.P.plan_image_grid(im.width,im.height,self.args)
        elif mode=='matched':w,h=448,336
        else:raise ValueError(mode)
        actual=ImageOps.contain(im,(w,h),Image.Resampling.BICUBIC)
        lw=round((w-actual.width)*.5);top=round((h-actual.height)*.5)
        g=Geometry(w,h,actual.width,actual.height,lw,top)
        p=ImageOps.pad(im,(w,h),method=Image.Resampling.BICUBIC,color=(127,127,127))
        if verify:
            canvas=Image.new('RGB',(w,h),(127,127,127));canvas.paste(actual,(lw,top))
            check(np.array_equal(canvas,p),'pad inverse mismatch')
        y=as_patches(p,g.rows,g.cols)
        if mode=='official' and verify:
            blob=io.BytesIO();im.save(blob,'PNG')
            q,r,t,_,_=self.P.load_image({'data':blob.getvalue()},self.args)
            check((r,t)==(g.rows,g.cols) and torch.equal(q,y),'official tensor preprocessing mismatch')
        return y.to(self.dtype),g

    def digest(self):
        d=hashlib.sha256()
        for k,p in self.nn.named_parameters():
            d.update(k.encode());d.update(p.detach().view(torch.uint8).numpy())
        return d.hexdigest()

    @torch.inference_mode()
    def run(self,im,mode,points):
        req=set(points)
        check(req and 1<=min(req)<=max(req)<=self.depth,'illegal tap')
        x,g=self.prep(im,mode)
        check(g==self.geoms[mode],'changed input geometry')
        # Execute the exact official modules through max(req). This uses the
        # same operators as official ViT.forward; all positions are bidirectional.
        z=self.nn.patch_embed(x)
        c,s=self.V.get_vision_cos_sin(g.rows,g.cols,self.nn.rope_dim,self.nn.rope_theta)
        out={}
        for i,block in enumerate(self.nn.blocks[:max(req)],1):
            z=block(z,c,s)
            if i in req:out[i]=z.reshape(g.rows,g.cols,-1).float()
        check(set(out)==req,'tap missing')
        return out

