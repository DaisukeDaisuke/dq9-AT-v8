"""Audit the already-existing positive-cell stage and the reason for each metal rejection; no thresholds are changed.
A cell hit is not a completed detection. Count tentative components, not raw cell hits, as the clutter control."""
from evaluate import *
from footprint import Coverage
import cv2 as cv
from pathlib import Path
def audit():
    rule=Coverage()
    d=read('prefix12_footprint.json')
    rows=unique(full+sample)
    audit=[];tentative={};hits=0;allct=0
    for w in rows:
        k=wire(w)
        with np.load('feature_cache/prefix12_'+k+'.npz')as v:
            s,n,m,ix=[v[x]for x in ('s','n','m','ix')]
        sid=rule.ids[ix];use=(m>=.075)&(s>=.35)
        num,cc,stat,_=cv.connectedComponentsWithStats(use.astype(np.uint8),8)
        soft=[]
        for j in range(1,num):
            x,y,a,b,count=map(int,stat[j]);region=cc==j
            votes=np.bincount(sid[region],weights=m[region])
            c=int(votes.argmax())
            if c==3:
                soft.append([c,float(m[region].max()),[8*x,8*y,8*(x+a),8*(y+b)]])
        tentative[k]=dict(pred=soft)
        for cls,(l,t,r,b) in truth(w):
            if cls!=3:continue
            cells=[]
            for y,x in zip(*np.where(use&(sid==3))):
                u,v=int(8*x+4),int(8*y+4)
                if not(l<=u<=r and t<=v<=b):continue
                z=int(stat[cc[y,x],4])
                cells.append(dict(center=[u,v],component_cells=z,cos_pos=float(s[y,x]),cos_neg=float(n[y,x]),margin=float(m[y,x]),removed_at_singleton=bool(z==1 and m[y,x]<.25)))
            hits+=int(bool(cells));allct+=1
            audit.append(dict(key=k,truth_box=[l,t,r,b],cells=cells,final=d[k]['pred']))
    out=dict(cell_hits=hits,targets=allct,truth_rows=audit,component_count=sum(len(rec['pred'])for rec in tentative.values()))
    n=sum(len(match([g for g in truth(w)if g[0]==3],tentative[wire(w)]['pred'],'typed_point'))for w in rows)
    out['components_center_tp_fp_fn']=[n,out['component_count']-n,allct-n]
    print(hits,allct,out['component_count'],out['components_center_tp_fp_fn'])
    Path('singletons.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':audit()
