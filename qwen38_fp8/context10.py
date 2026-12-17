"""Private temporal context check around the five false positions. Never input to the detector."""
from frames10 import *
def run():
    out=Path('context10');out.mkdir(exist_ok=True)
    for i,r in enumerate(cases(),1):
        k=r['tick']
        v=cv.VideoCapture(str(Path(os.environ['MKVS'])/(r['clip']+'.mkv')))
        assert v.isOpened()
        assert v.set(cv.CAP_PROP_POS_MSEC,(k-27)*1000/15)
        for delta in (-20,-12,-6,-3,0,3,6,12,20):
            while v.grab():
                if v.get(cv.CAP_PROP_POS_MSEC)/1000+.00075<(k+delta)/15:continue
                ok,im=v.retrieve();assert ok
                field=cv.resize(im[:720],(512,192),interpolation=cv.INTER_AREA)[:,256:].copy()
                if delta==0:assert np.array_equal(field,cv.imread('frames/'+r['key']+'.png'))
                assert cv.imwrite(str(out/f'{i}_{delta}.png'),field)
                break
            else:raise EOFError()
        v.release();print(i,r['key'],flush=True)
if __name__=='__main__':run()
