"""2 fps history: three past frames plus current. Future frames are stored separately for post-event inspection only."""
from pathlib import Path
import os,json,hashlib
import cv2 as cv,numpy as np
cv.setNumThreads(1)
def rows():
    d=json.loads(Path('ten_audit.json').read_text())
    return sorted([r['key']for r in d['extra']],key=lambda k:(k.rsplit('_',1)[0],int(k.rsplit('_',1)[1])))+[r['key']for r in d['targets']]
def run():
    history=Path('history');history.mkdir(exist_ok=True)
    rec={}
    for i,k in enumerate(rows()):
        clip,tick=k.rsplit('_',1);tick=int(tick)
        path=Path(os.environ['MKVS'])/(clip+'.mkv')
        z=cv.VideoCapture(str(path));assert z.isOpened()
        assert abs(z.get(cv.CAP_PROP_FPS)-60.)<.01
        assert z.set(cv.CAP_PROP_POS_MSEC,(tick*4-105)*1000/60)
        rec[k]=[]
        for dt in (-90,-60,-30,0):
            while z.grab():
                pts=z.get(cv.CAP_PROP_POS_MSEC)/1000
                if pts+.00075<(tick*4+dt)/60:continue
                assert abs(pts-(tick*4+dt)/60)<.00075
                ok,im=z.retrieve();assert ok
                field=cv.resize(im[:720],(512,192),interpolation=cv.INTER_AREA)[:,256:].copy()
                if dt==0:assert np.array_equal(field,cv.imread('frames/'+k+'.png'))
                else:assert cv.imwrite(str(history/(k+'_'+str(dt)+'.png')),field)
                rec[k].append(dict(pts=pts,offset_60=dt,bgr_sha256=hashlib.sha256(field.tobytes()).hexdigest()))
                break
            else:raise EOFError()
        z.release()
        print(i,k,[r['pts']for r in rec[k]],flush=True)
    (history/'pts.json').write_text(json.dumps(rec,indent=1))
def load4(k):
    rows=json.loads(Path('history/pts.json').read_text())[k]
    frames=[]
    for row in rows:
        dt=row['offset_60']
        z=cv.imread('history/'+k+'_'+str(dt)+'.png'if dt else 'frames/'+k+'.png')
        assert hashlib.sha256(z.tobytes()).hexdigest()==row['bgr_sha256']
        frames.append(z)
    assert [r['offset_60']for r in rows]==[-90,-60,-30,0]
    return frames
if __name__=='__main__':run()
