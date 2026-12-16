"""Reading a species at a Qwen-proposed box via restricted official LM logits.
The same set of reference drawings is shown for every candidate. The crop is
computed from the model's own box; annotations are used for grading only.
"""
from pathlib import Path
import argparse,json,math
import numpy as np
import cv2 as cv
import torch
from official_direct import Official,NAMES
from bbox_refine import boxes,sprites
from frozen_retrieve import frames,match

LETTER='ABCDEFGHIJK'
TEXT_DESCR={
3:'small metallic gray teardrop slime, round eyes',
10:'bright squat creature with a spotted mushroom cap',
22:'metal clockwork bird with wings and a red crest',
31:'floating hooded ghost with a scythe',
51:'upright pink round monster in fighting pose',
78:'moving large reddish maple leaf with small legs',
83:'brown stocky pottery soldier with shield and sword',
88:'blue and orange serpentine dragon with narrow blue wings',
108:'humanoid covered in pale rough bandages',
147:'small figure riding a wooden wheeled object'
}


def panel(im,box,refs,ids):
    x,y,u,v=box
    dx=max(4.,.23*(u-x));dy=max(4.,.19*(v-y))
    a,b,c,d=int(max(0,x-dx)),int(max(0,y-dy)),int(min(256,u+dx+1)),int(min(192,v+dy+1))
    canvas=np.full((192,256,3),[135,135,135],'uint8')
    crop=im[b:d,a:c]
    if crop.size==0:return canvas
    r=min(125/crop.shape[1],178/crop.shape[0])
    crop=cv.resize(crop,(max(1,round(crop.shape[1]*r)),max(1,round(crop.shape[0]*r))),interpolation=cv.INTER_CUBIC)
    h,w=crop.shape[:2];x0=(128-w)//2;y0=(192-h)//2
    canvas[y0:y0+h,x0:x0+w]=crop
    for j,n in enumerate(ids):
        u=128+64*(j%2);v=38*(j//2)
        canvas[v:v+36,u:u+62]=[105,105,105]
        cv.putText(canvas,LETTER[j],(u+2,v+14),cv.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv.LINE_AA)
        sprite=refs[n]
        rh,rw=sprite.shape[:2]
        sc=min(49/rw,33/rh)
        color=cv.resize(sprite,(max(1,round(rw*sc)),max(1,round(rh*sc))),interpolation=cv.INTER_AREA)
        h1,w1=color.shape[:2]
        offx=u+16+(45-w1)//2;offy=v+(36-h1)//2
        if offx<u+11:offx=u+11
        layer=canvas[offy:offy+h1,offx:offx+w1]
        alpha=color[:,:,3:].astype('f')/255
        layer[:]=layer*(1-alpha)+color[:,:,:3]*alpha
    return canvas


def ask(o,img,ids,scale=1):
    options='; '.join(f"{LETTER[i]}={NAMES[s]} ({TEXT_DESCR[s]})"for i,s in enumerate(ids))
    text='The large LEFT region is an enlarged crop of a Dragon Quest IX field. Which enemy matches the crop? Use the labeled reference figures on the RIGHT. '+options+'. K=no recognizable enemy. Reply with only a single letter A through K.'
    x=o.inputs(img,scale,text)
    keys=[o.tok.encode(c,add_special_tokens=False).ids for c in LETTER]
    assert all(len(t)==1 for t in keys)
    with torch.inference_mode():
        logit=o.model(**x,use_cache=False,logits_to_keep=1).logits[0,-1]
        score=logit[[k[0]for k in keys]].float().tolist()
    scores={ids[i] if i<10 else -1:round(float(s),4) for i,s in enumerate(score)}
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','cache','rom_sprites','direct','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    o=Official(a.model)
    pool=sprites(a.rom_sprites)
    ids=sorted(NAMES)
    ref={}
    for n in ids:
        k=[q[1]for q in pool if q[0]==n]
        ref[n]=k[len(k)//2]
    keep=set()
    with a.out.open('w')as dst:
        for line in a.direct.open():
            r=json.loads(line)
            split,idx,sc,typed=r['key'].split(':')
            if sc!='5' or typed!='0':continue
            idx=int(idx)
            if (split,idx)in keep:continue
            keep.add((split,idx))
            windows,ims=frames(a.cache,split);m=windows[idx];img=ims[idx]
            picked=[]
            order1=ids
            order2=[ids[k]for k in (4,8,0,9,6,5,2,1,3,7)]
            for b in boxes(r['text']) if r['valid'] else []:
                one=ask(o,panel(img,b,ref,order1),order1)
                two=ask(o,panel(img,b,ref,order2),order2)
                assert set(one)==set(two)
                s=[(round((one[k]+two[k])*.5,4),k)for k in one]
                s.sort(reverse=True)
                rank=[dict(kind=k,score=v)for v,k in s]
                sp=rank[0]['kind']
                pred=dict(foot=[(b[0]+b[2])/2,b[3]],species=(sp if sp!=-1 else None),rank=rank[:4])
                picked.append(pred)
            c,h=match(m['targets'],[v for v in picked if v['species']is not None],True)
            z=dict(split=split,index=idx,time=m['source_pts'],typed=c.tolist(),correct=h,candidates=picked)
            print(z,flush=True);dst.write(json.dumps(z)+'\n');dst.flush()


if __name__=='__main__':main()

