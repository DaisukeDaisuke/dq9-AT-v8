"""Supplement to the private review sheet. Reuse the prior independently captured,
hash-checked adjacent queries and the two versions of their visual annotations.
No adjacent point is added to the main 220 or to the frozen selection.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import cv2 as cv
from score_depth import match,near,read,output

def prepare(indices,rows,checks=None):
    schedule={r['index']:r for r in read('patch_new/schedule.json')}
    old=read('previous/patch_new_truth.json');new=read('previous/patch_review_truth.json')
    models={m:read(m+'_neighbours.json')for m in ('q4','q38')}
    supported={m:read(m+'_support_neighbours.json')for m in ('q4','q38')}
    fresh={k:read(f)for k,f in (checks.items()if checks else [])}
    hold=[];insert=[]
    for a in indices:
        r=schedule[a];k=r['key'];past,now=[Path('patch_new')/('%02d_%s.png'%(a,tag))for tag in ('old','now')]
        assert hashlib.sha256(cv.imread(str(past)).tobytes()+cv.imread(str(now)).tobytes()).hexdigest()==r['hash']
        for inp,dst in ((now,Path('frames')/(k+'.png')),(past,Path('depth_extra_history')/(k+'_-30.png'))):
            dst.parent.mkdir(exist_ok=True,mode=0o700)
            if dst.exists():assert inp.read_bytes()==dst.read_bytes()
            else:shutil.copyfile(inp,dst)
        key='%02d'%a
        b=new[key];g=[[3,b]];clip,t=k.rsplit('_',1)
        possible=[(x,y)for x in range(4,256,8)for y in range(4,192,8)if b[0]<=x<=b[2] and b[1]<=y<=b[3]]
        cx,cy=[(b[i]+b[i+2])/2 for i in range(2)]
        if possible:
            xy=min(possible,key=lambda p:(p[0]-cx)**2+(p[1]-cy)**2)
            hold.append(dict(case='N'+key,key=k,type=1,xy=xy,box=b))
        outcome={}
        def stage(tag,v,d=None):
            stages={p:bool(match(g,v[p],'typed_point'))for p in ('raw','icon','confirmed')}
            if d is not None:stages['confirmed']=bool(match(g,d,'typed_point'))
            stages['nearest']=near(b,v['confirmed']if d is None else d)
            outcome[tag]=stages
        for mod,bank in models.items():
            tag='4'if mod=='q4'else '3.8'
            v=bank[k]
            for j in ('10','20'):stage(tag+'/'+j,v[j])
            stage(tag+'/20+支持',v['20'],supported[mod][k]['pred'])
        for c,bank in fresh.items():
            for j,v in bank[k].items():
                j=int(j);post=str(j-100)+'A'if j>100 else str(j)
                stage(c+'/'+post,v)
        altered=old[key]!=b
        if outcome['4/20']['confirmed'] and not outcome['4/20+支持']['confirmed']:
            n='Qwen4 20層の現在・過去確認では一致。浅い層の支持を足すと不一致。'
            if outcome['3.8/20']['raw'] and not outcome['3.8/20']['confirmed']:
                n+='  3.8の20層は単画像だけ一致。'
        elif altered:n='初回と再確認案で位置が異なる例。本人確認前のため、どちらの枠も採点確定に使わない。'
        elif outcome['4/20']['raw'] and not outcome['4/20']['confirmed']:
            n='Qwen4の20層でも単画像では一致するが、過去0.5秒を使った確認後は不一致。'
        else:n='既測の近傍参考例。別の個体や独立な検証としては数えない。'
        insert.append(dict(key=k,clip=clip,tick=int(t),sid=3,box=b,original_box=old[key],gidx=0,split='adjacent',window=1,adjacent=True,note=n,runs=outcome))
    # Keep anchor first, but do not edit the canonical main-score case list.
    cut=sum(r['sid']==3 for r in rows)
    mix=rows[:cut]+insert+rows[cut:]
    mix=[dict(r,case=j)for j,r in enumerate(mix,1)]
    return mix,hold

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--indices',type=int,nargs='+',required=True)
    p.add_argument('--base',default='depth_miss_review.json');p.add_argument('--out',default='depth_review_with_adjacent.json')
    p.add_argument('--diag-out',default='depth_adjacent.json')
    p.add_argument('--field-plan',default='depth_adjacent_plan.json')
    p.add_argument('--q4-fields');p.add_argument('--q38-fields')
    a=p.parse_args()
    before=read(a.base)
    fresh={k:v for k,v in [('4',a.q4_fields),('3.8',a.q38_fields)]if v}
    mix,hold=prepare(a.indices,before,fresh)
    output(mix,a.out);output(hold,a.diag_out)
    select=set(a.indices)
    output([r['key']for r in read('patch_new/schedule.json')if r['index'] in select],a.field_plan)
    print('appended adjacent cases',len(mix)-len(before))
if __name__=='__main__':main()

