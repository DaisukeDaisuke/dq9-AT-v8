"""Test display-order bias with no enemy crop, without changing the atlas."""
from pathlib import Path
import argparse,json
import numpy as np
from classify_atlas import Official, NAMES,sprites,ask,panel
from atlas_max_check import cycle

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','rom_sprites','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    o=Official(a.model)
    ids=sorted(NAMES)
    refs={}
    all_=sprites(a.rom_sprites)
    for k in ids:
        v=[q[1]for q in all_ if q[0]==k];refs[k]=v[len(v)//2]
    blank=np.full((192,256,3),135,dtype=np.uint8)
    edges=[72,48,116,103]
    one=ask(o,panel(blank,edges,refs,ids),ids)
    order=cycle(ids)
    two=ask(o,panel(blank,edges,refs,order),order)
    values=sorted([((one[n]+two[n])*.5,n)for n in one],reverse=True)
    result=dict(first=one,second=two,combined={k:s for s,k in values})
    a.out.write_text(json.dumps(result,indent=1))
    print('Blank left region',values,flush=True)

