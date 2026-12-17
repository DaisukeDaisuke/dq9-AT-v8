"""Freeze the selected ViT prefix only; cache a readout for offline diagnostics. PNG -> 2x PIL -> stock processor."""
from tower import *
import cv2 as cv
cv.setNumThreads(1)
cache=Path('feature_cache')
def rows(refs_only=False):
    # Deliberately do not open any evaluation labels.
    for k,z in json.loads(Path('ref.json').read_text()).items():
        yield k,Path('refs')/(k+'.png')
    if refs_only:return
    done=set()
    for f in ('sample.json','all.json'):
        for w in json.loads(Path(f).read_text()):
            k=w['clip']+'_'+str(w['tick'])
            if k in done:continue
            done.add(k)
            yield k,Path('frames')/(k+'.png')
    for j in range(6972,6988,3):
        k='7534_8253_'+str(j)
        if k not in done:yield k,Path('frames')/(k+'.png')
def run(d=12,half=True,refs_only=False):
    cache.mkdir(exist_ok=True)
    depth=10 if d=="10a" else int(d)
    f=Tower(depth,attention_only=(d=="10a"))
    t0=time.perf_counter()
    records=[]
    for i,(k,p)in enumerate(rows(refs_only)):
        if refs_only and p.parent.name!="refs":break
        if (cache/f'{d}_{k}.npy').is_file():continue
        im=cv.imread(str(p));assert im.shape==(192,256,3)
        a=time.perf_counter()
        out=f([im],taps=[depth//2] if half else ())
        t=time.perf_counter()-a
        for v,b in out.items():
            if v!=depth:continue
            x=b[0].half().numpy()
            assert np.isfinite(x).all()
            tm=cache/f'{d}_{k}.partial.npy'
            np.save(tm,x)
            tm.replace(cache/f'{d}_{k}.npy')
        records.append((k,t*1000))
        if i%10==0 or i<3:print(i,k,'elapsed_s',round(time.perf_counter()-t0,3),'latest_ms',round(t*1000,3),flush=True)
    Path(f'capture_{d}.json').write_text(json.dumps(records))
    print('done',len(records),time.perf_counter()-t0)
if __name__=='__main__':
    import sys
    run(sys.argv[1] if len(sys.argv)>1 else '12',refs_only='--refs-only' in sys.argv)
