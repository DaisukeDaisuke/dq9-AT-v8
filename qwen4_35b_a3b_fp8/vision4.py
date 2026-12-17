"""Native Transformers Qwen4MoeVisionModel prefix; no language model/merger or remote Python code."""
from pathlib import Path
import json,os,torch,numpy as np
from safetensors import safe_open
from PIL import Image
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel,Qwen4MoeVisionConfig,Qwen4MoeVisionRotaryEmbedding
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from fetch_qwen4 import REV,MODEL,META,require,sha
torch.set_num_threads(int(os.getenv('VTHREADS','6')))
def grid(z):
    return z.reshape(12,16,2,2,-1).permute(0,2,1,3,4).reshape(24,32,-1)
def checked_weights(store,L,expected=None):
    pts=[]
    for f in store.glob('visual-*.safetensors'):
        j=int(f.stem.split('-')[-1])
        if j>=L:pts.append((j,f))
    if not pts:raise FileNotFoundError(f'run fetch_qwen4.py --layers {L} first')
    n,path=min(pts);fp=json.loads(path.with_suffix('.json').read_bytes())
    require(fp['model']==MODEL and fp['revision']==REV and fp['layers']==n,'checkpoint')
    known=json.loads(Path(expected).read_bytes())if expected else fp
    require(known['revision']==REV and known['layers']>=L,'expected prefix')
    result={}
    with safe_open(path,framework='pt',device='cpu')as f:
        require(set(f.keys())==set(fp['tensors']),'keys')
        for k in f.keys():
            src=fp['tensors'][k]
            if src['layer']>L:continue
            t=f.get_tensor(k);a=known['tensors'][k]
            require(t.dtype==torch.bfloat16 and list(t.shape)==a['shape'] and sha(t.view(torch.uint8).numpy())==a['sha256'],'tensor '+k)
            result[k.removeprefix('model.visual.')]=t.float()
    require(len(result)==3+L*12,'model tensor count')
    return result
class Vision:
    def __init__(self,layers=(10,20),store=None,meta=Path('metadata'),device='cpu',expected=None):
        self.layers=sorted(set(layers));depth=max(self.layers)
        require(0<min(self.layers)<=depth<=20,'depth')
        if store is None:store=Path(os.getenv('Q4STORE','q4_weights'))
        self.device=torch.device(device)
        for k in ('config.json','preprocessor_config.json'):
            require(sha((meta/k).read_bytes())==META[k],'config hash')
        self.proc=Qwen2VLImageProcessorPil.from_pretrained(str(meta),local_files_only=True)
        cfg=json.loads((meta/'config.json').read_bytes())['vision_config']
        require(cfg['depth']==27 and cfg['model_type']=='qwen4_moe_vision','wrong config')
        cfg['depth']=depth
        c=Qwen4MoeVisionConfig(**cfg);c._attn_implementation='sdpa'
        with torch.device('meta'):model=Qwen4MoeVisionModel(c)
        model.merger=torch.nn.Identity()
        model.rotary_emb=Qwen4MoeVisionRotaryEmbedding(c)
        model.load_state_dict(checked_weights(Path(store),depth,expected),strict=True,assign=True)
        self.m=model.eval().requires_grad_(False).to(device=self.device,dtype=torch.float32)
        print(type(model).__name__,c.rope_parameters,'tensors',len(model.state_dict()),'device',self.device,flush=True)
    def prep(self,imgs):
        require(len(imgs)in (1,2),'one field, or old + current')
        for im in imgs:require(im is not None and im.shape==(192,256,3)and im.dtype==np.uint8,'expected 256x192 BGR')
        rgb=[Image.fromarray(im[:,:,::-1]).resize((512,384),Image.Resampling.BICUBIC)for im in imgs]
        inputs=self.proc(images=rgb,return_tensors='pt')
        pixels=inputs.pixel_values;thw=inputs.image_grid_thw
        require(thw.tolist()==[[1,24,32]]*len(imgs),'preprocessing geometry')
        if len(imgs)==2:
            a=pixels.view(2,768,3,2,16,16)
            require(torch.equal(a[:,:,:,0],a[:,:,:,1]),'unexpected temporal packing')
            pixels=a[:,:,:,0].permute(1,2,0,3,4).reshape(768,-1)
        return pixels.to(self.device),thw[:1].to(self.device)
    @torch.inference_mode()
    def __call__(self,*imgs):
        x,g=self.prep(imgs)
        y={};hooks=[]
        for j in self.layers[:-1]:
            hooks.append(self.m.blocks[j-1].register_forward_hook(lambda _,a,b,j=j:y.update({j:grid(b).cpu()})))
        try:
            last=self.m(x,grid_thw=g).last_hidden_state
            require(tuple(last.shape)==(768,1152),'unexpected tensor shape')
            y[self.layers[-1]]=grid(last).cpu()
            return y
        finally:
            for h in hooks:h.remove()
if __name__=='__main__':
    import cv2 as cv
    t=Vision();im=cv.imread('frames/4697_4910_1165.png')
    for j,x in t(im).items():print(j,tuple(x.shape),float(x.norm()),sha(x.numpy().tobytes()))

