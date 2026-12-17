"""Fixed additional times for checking a locked local patch without retuning.
Use neighbours of each of the 9 already catalogued cases: ±0.2 s, plus 4 closer/farther times around the edit.
Crop exactly the same way as before. All preparation and inputs remain private."""
from pathlib import Path
import os,cv2 as cv,numpy as np,json,hashlib
from patch_ops import recipe
cv.setNumThreads(1)
def run():
    d=Path('patch_new');d.mkdir(exist_ok=True)
    schedule=json.loads(Path('schedule.json').read_bytes())
    ids=json.loads(Path('ten_audit.json').read_bytes())['targets']
    names=set(json.loads(Path('prefix10_footprint.json').read_bytes()))
    points=[]
    for r in sorted(ids,key=lambda x:x['key']):
        k=r['key'];clip,s=k.rsplit('_',1);tick=int(s)
        offsets=(-6,-3,-1,1,3,6)if k==recipe()['key']else (-3,3)
        z=cv.VideoCapture(str(Path(os.environ['MKVS'])/(clip+'.mkv')))
        assert z.isOpened()and abs(z.get(cv.CAP_PROP_FPS)-60)<.01
        assert z.set(cv.CAP_PROP_POS_MSEC,(tick*4-84)*1000/60)
        mem={}
        for t in sorted({4*(tick+j)+delta for j in offsets for delta in (-30,0)}):
            while z.grab():
                pts=z.get(cv.CAP_PROP_POS_MSEC)/1000
                if pts+.00075<t/60:continue
                assert abs(pts-t/60)<.00075
                ok,im=z.retrieve();assert ok
                field=cv.resize(im[:720],(512,192),interpolation=cv.INTER_AREA)[:,256:].copy()
                mem[t]=field;break
            else:raise EOFError()
        z.release()
        for j in offsets:
            name=clip+'_'+str(tick+j)
            if name in names:continue
            index=len(points)+1;names.add(name)
            a,b=mem[4*(tick+j)-30],mem[4*(tick+j)]
            assert cv.imwrite(str(d/f'{index:02d}_old.png'),a)and cv.imwrite(str(d/f'{index:02d}_now.png'),b)
            points.append(dict(index=index,key=name,origin=k,offset=j,hash=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()))
            print(index,name,flush=True)
    (d/'schedule.json').write_text(json.dumps(points,indent=1))
if __name__=='__main__':run()
