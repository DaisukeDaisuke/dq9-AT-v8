"""Official Qwen3.5-0.8B Transformers inference, offline and frozen."""
import argparse
import json
import os
from pathlib import Path
import re
import time
import cv2 as cv
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from frozen_retrieve import frames,match

torch.set_num_threads(int(os.getenv('VTHREADS','5')))
NAMES={3:'metal slime',10:'morphean mushroom',22:'clockwork cuckoo',31:'mean spirit',
       51:'slugger',78:'leafy larrikin',83:'earthenwarrior',88:'flython',
       108:'mummy boy',147:'chariot chappie'}
IMAGE=248056
IND='<|vision_start|><|image_pad|><|vision_end|>'
PROMPT='Detect all enemy monsters in this Dragon Quest IX field screenshot. Ignore the human player and their human party, shadows, icons and scenery. Output a JSON list of bounding boxes in normalized coordinates from 0 to 1000, format: [{"bbox_2d":[x1,y1,x2,y2],"label":"monster"}]. If there are none, output []. No other text.'
TYPED='Detect all enemy monsters in this Dragon Quest IX field screenshot. Ignore the human player, party, shadows and scenery. Return a JSON list of bounding boxes in 0 to 1000 coordinates, format [{"bbox_2d":[x1,y1,x2,y2],"label":"species name"}]. The possible species are '+', '.join(NAMES.values())+'. If unsure of a species, still give the box and label it unknown. If none, return []. No other text.'


def encode_patches(bgr,scale):
    if scale!=1:
        bgr=cv.resize(bgr,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
    h,w=bgr.shape[:2]
    rgb=bgr[...,::-1].astype('f')/127.5-1.
    g,hg=h//16,w//16
    x=rgb.reshape(g//2,2,16,hg//2,2,16,3).transpose(0,3,1,4,6,2,5).reshape(-1,3,1,16,16)
    x=np.repeat(x,2,axis=2).reshape(-1,1536)
    return torch.from_numpy(x),torch.tensor([[1,g,hg]],dtype=torch.long)


def decode(text):
    t=re.sub(r'^\x60\x60\x60(?:json)?|\x60\x60\x60$','',text.strip()).strip()
    # Strict output is reported separately from completed boxes recovered.
    pat=r'\{\s*"bbox_2d"\s*:\s*\[\s*(\d+(?:\s*,\s*\d+){3})\s*\]\s*,\s*"label"\s*:\s*"([^"]+)"\s*\}'
    valid=True
    try:
        src=json.loads(t)
        if not isinstance(src,list):raise ValueError
        assert all(isinstance(r,dict) and len(r['bbox_2d'])==4 and isinstance(r['label'],str) for r in src)
    except (ValueError,AssertionError,KeyError,TypeError):
        src=[{'bbox_2d':list(map(int,x.split(','))),'label':y}for x,y in re.findall(pat,t)]
        valid=False
    rows=[]
    for d in src:
        x,y,u,v=d['bbox_2d']
        if not all(isinstance(c,(float,int)) and 0<=c<=1000 for c in (x,y,u,v)) or u<x or v<y:continue
        name=d['label'].strip().lower()
        sp=next((k for k,n in NAMES.items()if n==name),None)
        rows.append(dict(foot=[(x+u)*.128,v*.192],species=sp,label=name))
    return rows,valid


class Official:
    def __init__(self, path):
        self.model=Qwen3_5ForConditionalGeneration.from_pretrained(str(path),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa')
        self.model.eval()
        self.tok=Tokenizer.from_file(str(path/'tokenizer.json'))

    def inputs(self, im, scale, text):
        px,grid=encode_patches(im,scale)
        prompt=f'<|im_start|>user\n{IND}\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        n=int(grid.prod())//4
        ids=self.tok.encode(prompt,add_special_tokens=False).ids
        start=ids.index(IMAGE)
        ids=ids[:start]+[IMAGE]*n+ids[start+1:]
        ids=torch.tensor([ids],dtype=torch.long)
        return dict(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=px,
                    image_grid_thw=grid,mm_token_type_ids=(ids==IMAGE).long())

    @torch.inference_mode()
    def query(self, im, scale, type_):
        now=time.perf_counter()
        x=self.inputs(im,scale,TYPED if type_ else PROMPT)
        idx=x['input_ids'].shape[-1]
        out=self.model.generate(**x,max_new_tokens=96,do_sample=False,top_k=None,top_p=None,
                                temperature=None,pad_token_id=248044,eos_token_id=[248044,248046])
        words=self.tok.decode(out[0,idx:].tolist(),skip_special_tokens=True)
        pred,v=decode(words)
        return dict(text=words,pred=pred,valid=v,visual_tokens=int(x['mm_token_type_ids'].sum()),
                    tokens=int(out.shape[-1]-idx),ms=(time.perf_counter()-now)*1000)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('queries',nargs='+',help='split:index:scale:typed(0/1)')
    a=p.parse_args()
    O=Official(a.model)
    print('official model loaded',flush=True)
    with a.output.open('w')as f:
        for arg in a.queries:
            k,n,s,t=arg.split(':')
            meta,ims=frames(a.cache,k);n=int(n)
            q=O.query(ims[n],int(s),bool(int(t)))
            w=meta[n];gt=w['targets']
            print(arg,w['source_pts'],q['pred'],q['valid'],round(q['ms'],1),flush=True)
            f.write(json.dumps(dict(key=arg,pts=w['source_pts'],gt=gt,**q))+'\n');f.flush()


if __name__=='__main__':main()

