"""Private replay test for the label-free runner. Inputs are RGB fields; the comparison is to the staged decisions."""
from confirm10 import Confirm
from history import rows,load4
from pathlib import Path
import json
def norm(p):return [(c,b) for c,v,b in p]
def run():
    d=Confirm('vectors');results={};measured=json.loads(Path('temporal10.json').read_text())['records']
    reference=json.loads(Path('icon_pixel.json').read_text())
    for k in rows():
        old,current=load4(k)[-2:];q=d.run(old,current)
        # Compare only IDs and boxes across separate CPU runs.
        pair=measured[k]['native']
        expected=[]
        for c,v,b in reference[k]['pred']:
            x,y=(b[0]+b[2])/2,(b[1]+b[3])/2
            if c!=3 or any(cid==3 and l<=x<=r and t<=y<=u for cid,s,(l,t,r,u)in pair):expected.append([c,v,b])
        print(k,[c for c,v,b in q],norm(q)==norm(expected),flush=True)
        assert norm(q)==norm(expected),k
        results[k]=dict(pred=q)
    Path('confirmed14.json').write_text(json.dumps(results,indent=1))
if __name__=='__main__':run()
