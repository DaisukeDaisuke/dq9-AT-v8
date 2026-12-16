"""Test a predeclared use of Qwen as independent evidence for weak candidates.
The previous detector and the Qwen cue are not themselves refit.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from score_retrieval import zip_rows,grade,pick,anchors
from frozen_retrieve import match


def compatible(q, old, r=18):
    return math.dist(q['foot'],old['foot'])<=r


def compute(qrows, raw, rule, posonly=False):
    mode,cut,independent,raw_cut,raw_type,need_agree=rule
    for row,cands in zip(qrows,raw,strict=True):
        cue=pick(row,mode)
        cand=[]
        for old in cands:
            if old['score'] < raw_cut:continue
            if old['species'] is not None and old['cls'] < raw_type:continue
            if old['species'] is None and need_agree:continue
            near=[d for d in cue if d['score']>=cut and compatible(d,old,independent)
                  and (not need_agree or d['species']==old['species'])]
            if not near:continue
            q=max(near,key=lambda d:d['score'])
            typ=old['species'] if old['species'] is not None else q['species']
            if typ is None:continue
            cand.append(dict(foot=old['foot'],species=typ,score=old['score'],qwen=q['score'],source='agreement'))
        # Dedup without the test labels.
        kept=[]
        for x in sorted(cand,key=lambda d:-d['qwen']*d['score']):
            if not any(compatible(x,z,16)for z in kept):kept.append(x)
        yield kept


def old_accept(rows,opts):
    for row in rows:
        yield [o for o in row if o['score']>=opts['obj'] and o.get('cls',0)>=opts['cls']]


def mix(a,b):
    return a+[q for q in b if not any(compatible(q,z,18)for z in a)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('retrieved',type=Path)
    p.add_argument('max_raw',type=Path);p.add_argument('max_final',type=Path)
    p.add_argument('scored',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    raw=json.loads(a.max_raw.read_text())
    sc=json.loads(a.scored.read_text())
    labs,qs=zip(*zip_rows(a.cache,a.retrieved,'dev'))
    oldbase=list(old_accept(raw['raw_dev'],raw['development']))
    indices=[(w['clip'],w['tick'])for w in labs]
    assert indices==[(w['clip'],w['tick'])for w in raw['dev_rows']]
    variants=[]
    for mode in sc['order'][:6]:
        # Include low-score cues; the point here is independent corroboration.
        for cut in (.22,.31,.4,.5,.58):
            for r in (10,16):
                for rc in (.32,.43,.55,.65):
                    for cls in (.12,.3):
                        for agree in (True,False):
                            rule=(mode,cut,r,rc,cls,agree)
                            pred=[mix(v,w)for v,w in zip(oldbase,compute(qs,raw['raw_dev'],rule))]
                            tp,fp,fn=np.sum([match(w['targets'],z,True)[0]for w,z in zip(labs,pred)],axis=0)
                            variants.append((float(tp-2.5*fp),int(tp),-int(fp),sum(map(len,pred)),rule))
    win=max(variants)
    print('Development',win,flush=True)
    labs,q=zip(*zip_rows(a.cache,a.retrieved,'real'))
    assert [(w['clip'],w['tick'])for w in labs]==[(w['clip'],w['tick'])for w in raw['test_rows']]
    fixed=anchors(a.max_final,'real',labs)
    additions=list(compute(q,raw['raw_test'],win[-1]))
    final=[mix(v,w)for v,w in zip(fixed,additions)]
    result={'development':win,'rule':win[-1]}
    for k,pred in [('prior',fixed),('with_qwen',final),('only_support',additions)]:
        x={}
        for r in (18,26):
            x[str(r)]=grade(labs,[[v for v in q if v['species'] is not None]for q in pred],r)
            x[str(r)]['position']=grade(labs,pred,r)['position']
        print(k,[(r,x[r]['typed'],x[r]['position'])for r in x],flush=True)
        result[k]=x
    a.out.write_text(json.dumps(result))


if __name__=='__main__':main()

