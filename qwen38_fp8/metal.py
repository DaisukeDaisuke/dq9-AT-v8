"""Post-hoc debugging of outcomes for reference ID 3 (only). No change to scores, classifier, or thresholds."""
import audit_paths as a
from evaluate import *
import cv2 as cv
import numpy as np
from pathlib import Path
import json
def prepare():
    d=read('prefix12_footprint.json')
    rows=[]
    for w in unique(full+sample):
        k=wire(w);g=truth(w);p=d[k]['pred']
        m=match(g,p,'typed_point');b=match(g,p)
        evidence=[v for v in d[k]['evidence'] if v['keep']]
        assert len(p)==len(evidence)
        for i,(c,box) in enumerate(g):
            if c!=3:continue
            jj=next((y for x,y in m if x==i),None)
            kind='miss' if jj is None else 'correct' if any(x==i for x,y in b) else 'center_only'
            ev=None if jj is None else evidence[jj]
            rows.append(dict(key=k,group=kind,box=box,evidence=ev))
        for j,(c,v,bb)in enumerate(p):
            if c!=3 or any(y==j for x,y in m):continue
            rows.append(dict(key=k,group='extra',box=bb,evidence=evidence[j]))
    return rows
def main():
    rows=prepare();a.cases=[(r['key'],3,r['box'],r['group'])for r in rows]
    # Same attribution code and no editing of original audit.
    a.main('metal_paths.json')
    data=read('metal_paths.json')
    for u,r in zip(rows,data):
        assert u['key']==r['key']
        r['evidence']=u['evidence']
    Path('metal_paths.json').write_text(json.dumps(data,indent=1))
    for group in ('correct','center_only','miss','extra'):
        part=[r for r in data if r['group']==group]
        print(group,len(part),[(r['key'],r['xy'],round(r['score_gap_fp32'],4),round(r['axis514'],5),round(r['evidence']['support'],3) if r['evidence']else None)for r in part])
if __name__=='__main__':main()
