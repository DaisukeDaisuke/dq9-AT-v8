"""Regenerable private diagnostics cache. No weight files are written. Optional QPATCH_CACHE points to free local storage.
Cache only the unmodified prefix. The edited block and its original can then be compared with identical hidden inputs."""
import os,hashlib,json,time
from pathlib import Path
import cv2 as cv,numpy as np
from tower import Tower,packed,torch
from history import rows,load4
from retrieval import plan
from rom_icon import icons
from confirm10 import icon_bank
cv.setNumThreads(1)
home=Path(os.getenv('QPATCH_CACHE','patch_features'))
def read(p):return json.loads(Path(p).read_text())
def inputs():
    meta=read('ref.json')
    focus=['4697_4910_1165']+rows()
    p=list(dict.fromkeys(focus+list(plan())))
    assert len(p)==226 and len(meta)==191
    for k in p[:14]:yield 'field',k,cv.imread('frames/'+k+'.png')
    for k in meta:yield 'rom',k,cv.imread('refs/'+k+'.png')
    for k in p[14:]:yield 'field',k,cv.imread('frames/'+k+'.png')
def path(kind,k):
    assert kind in ('field','rom')and Path(k).name==k
    return home/(kind+'_'+k+'.npy')
def load(kind,k):
    return torch.from_numpy(np.load(path(kind,k),allow_pickle=False))
@torch.inference_mode()
def run():
    t=Tower(9);s=time.perf_counter()
    home.mkdir(mode=0o700,parents=True,exist_ok=True)
    if (home/'index.json').exists():raise FileExistsError('use a new private cache or reuse the current one directly')
    rows0=[]
    for i,(kind,k,im)in enumerate(inputs()):
        assert im.shape==(192,256,3)
        z=packed(t([im])[9]).contiguous().cpu().numpy()
        assert z.shape==(768,1152)and z.dtype==np.float32
        f=path(kind,k);stage=f.with_suffix('.writing.npy')
        np.save(stage,z,allow_pickle=False);stage.replace(f)
        rows0.append(dict(kind=kind,key=k,source_sha256=hashlib.sha256(im.tobytes()).hexdigest(),feature_sha256=hashlib.sha256(z).hexdigest()))
        if i in (0,13,204)or i%25==0:print(i+1,kind,k,round(time.perf_counter()-s,2),flush=True)
    assert len(rows0)==417
    (home/'index.json').write_text(json.dumps(rows0))
    print('completed',len(rows0),flush=True)
if __name__=='__main__':run()
