"""Use unmodified spatial features before the 2x2 merger in the
Unsloth Qwen3.5-0.8B mmproj-F16 file. No tokenizer or image decoder needed.
For the ViT we use row-major patch order with the corresponding xy positions:
before merging, the patchwise layers are permutation equivariant.
"""
from common import *
import sys,struct,torch
import torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('VTHREADS','5')))
torch.set_num_interop_threads(1)
def weights(path,depth):
    with path.open('rb') as f:
        def u(s):return struct.unpack('<'+s,f.read(struct.calcsize('<'+s)))[0]
        def v(t):
            if t==8:return f.read(u('Q')).decode()
            if t==9:
                z=u('I')
                return [v(z)for j in range(u('Q'))]
            return u('BbHhIif?xxQqd'[t])
        assert f.read(4)==b'GGUF' and u('I')==3
        n,m=u('Q'),u('Q')
        info={v(8):v(u('I')) for i in range(m)}
        assert info['clip.vision.embedding_length']==768 and info['clip.vision.block_count']==12
        specs={}
        for i in range(n):
            k=v(8);d=[u('Q')for j in range(u('I'))];t=u('I');o=u('Q')
            if k.startswith('v.blk.') and int(k.split('.')[2])>=depth:continue
            if k.startswith('v.') and not k.startswith('v.post_ln.'):specs[k]=(d[::-1],t,o)
        start=(f.tell()+31)//32*32
        W={}
        for k,(shape,t,o) in specs.items():
            f.seek(start+o)
            W[k]=torch.from_numpy(np.fromfile(f,dtype=['<f4','<f2'][t],count=np.prod(shape)).reshape(shape)).float()
    return W
class Vis:
    def __init__(self,path=Path('mmproj-F16.gguf'),layers=(4,8,12),scale=1):
        self.layers=layers;self.scale=scale
        w=self.w=weights(path,max(layers))
        self.packed={}
        if os.environ.get('VIT_INT8')=='1':
            torch.backends.quantized.engine='onednn'
            for k,value in list(w.items()):
                if not k.startswith('v.blk.') or not k.endswith('.weight') or value.ndim!=2:continue
                s=value.abs().amax(1).clamp_min(1e-7).div_(127)
                q=torch.quantize_per_channel(value,s,torch.zeros(len(s),dtype=torch.int64),0,torch.qint8)
                self.packed[k]=torch.ops.quantized.linear_prepack(q,w[k[:-6]+'bias'])
        self.bf={}
        if os.environ.get('VIT_BF16')=='1':
            for k,value in list(w.items()):
                if k.startswith('v.blk.') and k.endswith('.weight') and value.ndim==2:self.bf[k]=value.bfloat16()
        self.patch=w['v.patch_embd.weight']+w['v.patch_embd.weight.1']
        h=self.h=12*scale
        wid=self.wid=16*scale
        self.pos=F.interpolate(w['v.position_embd.weight'].view(1,48,48,768).permute(0,3,1,2),size=(h,wid),mode='bilinear',align_corners=True).flatten(2).transpose(1,2).contiguous()
        rc=torch.cartesian_prod(torch.arange(h),torch.arange(wid)).float()
        ang=(rc[...,None]*10000**(-torch.arange(0,32,2).float()/32)).flatten(1).repeat(1,2)
        self.c=ang.cos();self.s=ang.sin()
    def rope(self,a):
        x,y=a.chunk(2,-1)
        return a*self.c+torch.cat([-y,x],-1)*self.s
    @torch.inference_mode()
    def __call__(self,bgr):
        w=self.w;B=len(bgr)
        x=torch.from_numpy(bgr[...,::-1].copy()).permute(0,3,1,2).float().mul_(1/127.5).sub_(1)
        if self.scale!=1:x=F.interpolate(x,size=(self.h*16,self.wid*16),mode='bilinear',align_corners=False)
        x=F.conv2d(x,self.patch,w['v.patch_embd.bias'],stride=16).flatten(2).transpose(1,2)+self.pos
        out=[]
        for i in range(max(self.layers)):
            k=f'v.blk.{i}.'
            def ln(t,s):return F.layer_norm(t,(768,),w[k+s+'.weight'],w[k+s+'.bias'],eps=1.e-6)
            def lin(t,s):
                name=k+s+'.weight'
                if self.bf:return F.linear(t.bfloat16(),self.bf[name]).float()+w[k+s+'.bias']
                if self.packed:return torch.ops.quantized.linear_dynamic(t,self.packed[name],False)
                return F.linear(t,w[name],w[k+s+'.bias'])
            q,k_,v=lin(ln(x,'ln1'),'attn_qkv').view(B,-1,3,12,64).permute(2,0,3,1,4)
            a=F.scaled_dot_product_attention(self.rope(q),self.rope(k_),v)
            x=x+lin(a.transpose(1,2).reshape(B,-1,768),'attn_out')
            x=x+lin(F.gelu(lin(ln(x,'ln2'),'ffn_up'),approximate='tanh'),'ffn_down')
            if i+1 in self.layers:out.append(x.view(B,self.h,self.wid,768))
        return out
def build(scale,layers,keys):
    v=Vis(layers=layers,scale=scale)
    for k in keys:
        meta,imgs=get(k)
        banks=[np.lib.format.open_memmap(f'vit{scale}_{k}_{l}.npy',mode='w+',dtype='<f2',shape=(len(imgs),v.h,v.wid,768))for l in layers]
        t0=time.perf_counter()
        for i in range(0,len(imgs),2):
            for a,x in zip(banks,v(imgs[i:i+2])):
                a[i:i+2]=x.half().numpy()
            if i%20==0:print(k,i,round(time.perf_counter()-t0,3),flush=True)
        for a in banks:a.flush()
        print(k,'done',round(time.perf_counter()-t0,3),flush=True)
if __name__=='__main__':build(int(sys.argv[1]),tuple(map(int,sys.argv[2].split(','))),sys.argv[3:])

