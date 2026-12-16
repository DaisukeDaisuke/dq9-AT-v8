"""Test whether the native atlas check can promote old, unadmitted candidates.

This is a hybrid, NOT a standalone Qwen detector. Keep fixed detector outputs;
ask the frozen Qwen only about one sufficiently strong alternative per frame.
No candidate is selected by matching a test annotation.
"""
from pathlib import Path
import argparse,json,math
import numpy as np
from classify_atlas import Official, NAMES, frames, sprites, ask, panel
from score_retrieval import grade,anchors


def cycle(x):
    return [x[i]for i in (4,8,0,9,6,5,2,1,3,7)]


def guess(meta,raw,baseline):
    typed=[z for z in baseline if z['species']is not None]
    cand=[c for c in raw if c['species'] in NAMES and c['score']>=.60 and c['cls']>=.24
          and all(math.dist(c['foot'],z['foot'])>18 for z in typed)]
    return max(cand,key=lambda z:z['score']+.12*z['cls'],default=None)


def rank(scores):
    return sorted(scores,key=lambda key:-scores[key])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','cache','rom_sprites','raw_max','final_max','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    o=Official(a.model)
    ids=sorted(NAMES)
    ss=sprites(a.rom_sprites)
    ref={}
    for n in ids:
        k=[q[1]for q in ss if q[0]==n];ref[n]=k[len(k)//2]
    w,ims=frames(a.cache,'real')
    before=anchors(a.final_max,'real',w)
    d=json.loads(a.raw_max.read_text())
    assert [(x['clip'],x['tick'])for x in w]==[(x['clip'],x['tick'])for x in d['test_rows']]
    after=[];diag=[]
    for i,(man,im,base,raw) in enumerate(zip(w,ims,before,d['raw_test'],strict=True)):
        r=guess(man,raw,base)
        if r is None:
            after.append(base);continue
        u,v=r['foot'];sp=r['species']
        box=[u-22,max(0,v-47),u+22,v+8]
        sa=ask(o,panel(im,box,ref,ids),ids)
        sb=ask(o,panel(im,box,ref,cycle(ids)),cycle(ids))
        z={k:(sa[k]+sb[k])*.5 for k in sa}
        top=rank(z)
        native=(rank(sa)[0],rank(sb)[0])
        # Confirm twice with both permutations and a small fixed logit
        # margin. The atlas is a judge, not a source of candidate coordinates.
        approved=native==(sp,sp) and top[0]==sp and z[top[0]]-z[top[1]]>=.20
        updated=base
        if approved:
            remove=[j for j,c in enumerate(base) if c['species'] is None and math.dist(c['foot'],r['foot'])<=18]
            updated=[c for j,c in enumerate(base) if j not in remove]+[r]
        after.append(updated)
        row=dict(i=i,clip=man['clip'],tick=man['tick'],raw=r,merged=z,native=native,approve=approved)
        diag.append(row)
        print(i,sp,native,top[:3],round(z[top[0]]-z[top[1]],3),approved,flush=True)
    result={'candidates':diag,'selection':'exploratory baseline supplement; candidate coordinates are existing raw Max outputs',
            'before':{},'after':{}}
    for name,pred in [('before',before),('after',after)]:
        for k in (18,26):
            z=grade(w,[[v for v in row if v['species']is not None]for row in pred],k)
            z['position']=grade(w,pred,k)['position']
            result[name][str(k)]=z
        print(name,[result[name][str(k)]['typed']for k in (18,26)],flush=True)
    a.out.write_text(json.dumps(result,indent=1))

if __name__=='__main__':main()

