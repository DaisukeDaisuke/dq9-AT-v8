"""Cross-support typed cues from an existing detector with independent Qwen boxes.
Unknown types are not considered matches. No hint about the annotated enemy.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from bbox_refine import boxes
from frozen_retrieve import frames,match

def moderate(bbox,cands):
    x,y,u,v=bbox
    foot=[(x+u)/2,v]
    # We only ask old candidates for type, retaining Qwen's proposed location.
    support=[]
    for t in cands:
        if t['species'] is None or t['score']<.55 or t['cls']<.25:continue
        k,l=t['foot']
        d=math.dist(foot,t['foot'])
        if d>32 or not (x-13<=k<=u+13 and y-9<=l<=v+18):continue
        support.append((t['score']+.25*t['cls']-.007*d,d,t))
    if not support:return None
    _,d,t=max(support,key=lambda w:w[0])
    return dict(foot=foot,species=t['species'],raw_point=t['foot'],raw_score=t['score'],
                raw_type_score=t['cls'],delta=d)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('qwen_output',type=Path)
    p.add_argument('max_raw',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--split',default='events')
    a=p.parse_args()
    w,imgs=frames(a.cache,a.split)
    m=json.loads(a.max_raw.read_text())
    assert [(t['clip'],t['tick'])for t in m['rows']]==[(t['clip'],t['tick'])for t in w]
    out=[]
    for line in a.qwen_output.open():
        q=json.loads(line)
        if 'key' in q:
            sp,n,scale,typed=q['key'].split(':')
            if sp!=a.split or scale!='5' or typed!='0':continue
        else:n=q['index']
        if not q['valid']:continue
        t=w[int(n)]
        xy=boxes(q['text'])
        typed=[o for b in xy if (o:=moderate(b,m['raw'][int(n)])) is not None]
        ct,detail=match(t['targets'],typed,True)
        ca,_=match(t['targets'],[dict(foot=[(z[0]+z[2])/2,z[3]],species=None)for z in xy],False)
        v=dict(index=int(n),clip=t['clip'],t=t['source_pts'],targets=t['targets'],direct_position=ca.tolist(),
               typed=ct.tolist(),match=detail,output=typed)
        print(v,flush=True);out.append(v)
    print('sum',np.sum([v['direct_position']for v in out],axis=0),np.sum([v['typed']for v in out],axis=0))
    a.out.write_text(json.dumps(out,indent=1))

if __name__=='__main__':main()

