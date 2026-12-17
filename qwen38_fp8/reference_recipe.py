"""Rebuild the same references without a copy of exact-bank.npz. Only numeric ROI recipes and SHA-256 are distributed."""
from pathlib import Path
import json,cv2 as cv,numpy as np,hashlib,os,sys,collections
cv.setNumThreads(1)
def sha(im):return hashlib.sha256(im.tobytes()).hexdigest()
def prep():
    # Optional provenance step after references.py, not required to use the included recipe.
    orig=json.loads(Path('ref.json').read_bytes())
    items={}
    for k,rows in orig.items():
        h=sha(cv.imread('refs/'+k+'.png'))
        items[k]=dict(sha256=h,actors=[{z:q[z]for z in ('idx','sid','box')}for q in rows])
    obj=dict(ref_sha=hashlib.sha256(Path('ref.json').read_bytes()).hexdigest(),items=items)
    Path('roi_recipe.json').write_text(json.dumps(obj,indent=1))
def run(check=False):
    obj=json.loads(Path('roi_recipe.json').read_bytes())
    groups=collections.defaultdict(dict);recovered={}
    for key,recipe in obj['items'].items():
        name,t=key.split('@');groups[name][int(t)]=key
    folder=Path('refs')
    if not check:folder.mkdir(exist_ok=True)
    for name,entries in groups.items():
        positive=not name.startswith('hidden-')
        if positive:
            parent=Path(os.environ['CORPUS'])/name
            mask=cv.VideoCapture(str(parent/'masks.avi'));assert mask.isOpened()
            cap=cv.VideoCapture(str(parent/'footage.avi'))
        else:
            parent=Path(os.environ['TWIN'])/name.removeprefix('hidden-')
            cap=cv.VideoCapture(str(parent/'hidden.avi'))
        assert cap.isOpened()
        for i in range(4,max(entries)+1,4):
            assert cap.grab()
            if positive:assert mask.grab()
            if i not in entries:continue
            k=entries[i];rec=obj['items'][k]
            ok,pix=cap.retrieve();assert ok
            im=pix[192:] if positive else pix
            assert im.shape==(192,256,3)and sha(im)==rec['sha256'],k
            if positive:
                ok,a=mask.retrieve();assert ok
                a=a[:,:,0]>=128
                assert a.shape==(192,256)
            rows=[]
            for target in rec['actors']:
                assert positive
                l,t,r,b=target['box'];roi=np.zeros_like(a,dtype=np.uint8)
                roi[t:b,l:r]=a[t:b,l:r]
                rows.append(dict(**target,mask=roi.reshape(24,8,32,8).sum((1,3)).tolist()))
            recovered[k]=rows
            if not check:assert cv.imwrite(str(folder/(k+'.png')),im)
        cap.release()
        if positive:mask.release()
    cards={k:recovered[k] for k in obj['items']}
    blob=json.dumps(cards).encode()
    assert hashlib.sha256(blob).hexdigest()==obj['ref_sha']
    if check:assert blob==Path('ref.json').read_bytes()
    else:Path('ref.json').write_bytes(blob)
    print('verified',len(cards),'reference frames',sum(len(q)for q in cards.values()),'views',obj['ref_sha'])
if __name__=='__main__':
    if '--export' in sys.argv:prep()
    run('--check' in sys.argv)
