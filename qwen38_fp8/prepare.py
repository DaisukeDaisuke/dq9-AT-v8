"""Verify private inputs and export only the field screen of each MKV."""
from pathlib import Path
import zipfile,glob,cv2 as cv,numpy as np,json,os,hashlib
cv.setNumThreads(1)
src=Path(os.environ.get('HFZIP',next(iter(glob.glob('src/*HF*zip')),'')))
db=Path(os.environ['MKVS'])
frames=Path('frames');frames.mkdir(exist_ok=True)
with zipfile.ZipFile(src) as z:
    sched=json.loads(z.read('base/zipdepth/input.json'));sample=json.loads(z.read('sample.json'))
    gt=json.loads(z.read('base/labels/visual_db.json'));gt['multi']=json.loads(z.read('multi.json'))
    r=Path(os.environ.get('RESCORE',next(iter(glob.glob('src/*ROM*zip')),'')))
    if r.is_file():
        with zipfile.ZipFile(r)as u: assert json.loads(u.read('visual_db.json'))=={k:v for k,v in gt.items()if k!='multi'}
    Path('truth.json').write_text(json.dumps(gt))
    Path('sample.json').write_text(json.dumps(sample))
    Path('all.json').write_text(json.dumps(sched['label_frames']))
    Path('schedule.json').write_text(json.dumps(sched))
def key(w):return w['clip']+'_'+str(w['tick'])
todo={}
for w in sample+sched['label_frames']+[dict(clip='7534_8253',tick=j) for j in range(6972,6988,3)]:
    todo.setdefault(w['clip'],set()).add(w['tick'])
cache=Path(os.environ.get('CACHE','optional-cache'))
for name,Tm in todo.items():
    fn=db/(name+'.mkv')
    with fn.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sched['mkv_sha256'][name]
    dec=cv.VideoCapture(str(fn));assert dec.isOpened()
    prev=-500
    for k in sorted(Tm):
        if k-prev>60:assert dec.set(cv.CAP_PROP_POS_MSEC,max(k-6,0)*1000/15.)
        while dec.grab():
            t=dec.get(cv.CAP_PROP_POS_MSEC)/1000
            if t+0.00075<k/15.:continue
            assert abs(t-k/15.)<0.00075
            yes,img=dec.retrieve();assert yes and img.shape==(1080,1920,3)
            bgr=cv.resize(img[:720],(512,192),interpolation=cv.INTER_AREA)[:,256:].copy()
            assert cv.imwrite(str(frames/f'{name}_{k}.png'),bgr)
            prev=k;break
        assert prev==k
    print(name,len(Tm),'decoded/verified',flush=True)
    dec.release()
for s in ('real','fresh'):
    if (cache/s/'stacked.npy').is_file():
        a=np.load(cache/s/'stacked.npy',mmap_mode='r')
        b=[w for w in sched['label_frames'] if w['split']==s]
        assert all(np.array_equal(cv.imread('frames/'+key(w)+'.png'),a[w['index'],-1,192:])for w in b)
        print(s,len(b),'equal')
