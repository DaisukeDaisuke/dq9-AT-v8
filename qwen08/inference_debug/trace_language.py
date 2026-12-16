"""Cross-check the independent vision path, then perturb visual tokens
before the official language stack. All images stay local.
"""
from pathlib import Path
from unittest.mock import patch
import argparse,json
import numpy as np
import cv2 as cv
import torch
import torch.nn.functional as F
from official_direct import Official,encode_patches,frames,IMAGE
from qwen_visual import Encoder
from trace_pairs import choose

PROMPT = "Does the Dragon Quest IX field screenshot contain a visible hostile creature, excluding the humans in the player's party? Reply with only one letter. A: yes. B: no."


@torch.inference_mode()
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('model',type=Path);a.add_argument('safetensors',type=Path)
    a.add_argument('pair',type=Path);a.add_argument('out',type=Path)
    q=a.parse_args()
    bot=Official(q.model)
    enc=Encoder(q.safetensors)
    tok=bot.tok
    ids=[tok.encode(x,add_special_tokens=False).ids for x in ('A','B')]
    assert all(len(x)==1 for x in ids)
    ia,ib=[x[0]for x in ids]
    results=[]
    for tick,area,fg,bg,mask in choose(q.pair,4,2,strict=True):
        for scale in (1,2):
            args=bot.inputs(fg,scale,PROMPT)
            grid=args['image_grid_thw']
            x,_=encode_patches(bg,scale)
            pos=bot.model.model.get_image_features(args['pixel_values'],grid,return_dict=True)
            neg=bot.model.model.get_image_features(x,grid,return_dict=True)
            posbank,=pos.pooler_output;negbank,=neg.pooler_output
            same=fg if scale==1 else cv.resize(fg,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
            manual=enc(same,layers=(12,),merge=True)['merged'].reshape(-1,1024)
            agree=F.cosine_similarity(posbank.float(),manual.float()).numpy()
            h,w=map(int,grid[0,1:].tolist())
            mask=cv.resize(mask.astype('f'),(w//2,h//2),interpolation=cv.INTER_AREA).ravel()>0
            image_tokens=torch.from_numpy(mask)
            after=posbank.clone();after[image_tokens]=negbank[image_tokens]
            control=posbank.clone()
            rolled=np.roll(mask.reshape(h//2,w//2),w//4,axis=1).ravel() & ~mask
            ann=torch.from_numpy(rolled)
            control[ann]=negbank[ann]
            survey={}
            for label,v in [('visible',posbank),('removed',negbank),('actor_tokens_swapped',after),('other_tokens_swapped',control)]:
                old=pos.pooler_output
                pos.pooler_output=(v,)
                try:
                    with patch.object(bot.model.model,"get_image_features",return_value=pos):
                        out=bot.model(**args,output_hidden_states=True,use_cache=False,logits_to_keep=1)
                    logits=out.logits.float()[0,-1]
                    top=tok.decode([int(logits.argmax())])
                    wdelta=bot.model.get_output_embeddings().weight[[ia,ib]].float().diff(dim=0)[0].neg()
                    states=out.hidden_states
                    norm=bot.model.model.language_model.norm
                    lens=[float(norm(states[n][0,-1]).float()@wdelta)
                          for n in (4,8,12,16,20) if n<len(states)-1]
                    survey[label]=dict(final=float(logits[ia]-logits[ib]),lens=lens,first=top)
                finally:
                    pos.pooler_output=old
            both=dict(tick=tick,body_pixels=area,scale=scale,actor_tokens=int(mask.sum()),total_tokens=len(mask),
                      manual_cos=[float(np.median(agree)),float(np.min(agree))],language=survey)
            results.append(both)
            q.out.write_text(json.dumps(results,indent=1))
            print(both,flush=True)


if __name__=='__main__':main()

