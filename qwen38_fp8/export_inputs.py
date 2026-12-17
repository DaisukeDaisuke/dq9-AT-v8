"""Optional private rebuild: extract compact diagnostic twins. Do not publish generated data or the private archive."""
from pathlib import Path
import cv2 as cv,numpy as np,json,hashlib,os
from causal import pairs_uncached
cv.setNumThreads(1)
def build():
    d=Path('witness');d.mkdir(exist_ok=True)
    items=[]
    for i,(scene,frame,im,neg,m) in enumerate(pairs_uncached()):
        assert np.array_equal(np.any(im!=neg,-1),m)
        key=f'pair{i:02d}'
        assert cv.imwrite(str(d/(key+'-on.png')),im)
        assert cv.imwrite(str(d/(key+'-off.png')),neg)
        items.append(dict(scene=scene,frame=frame,key=key,sha256=hashlib.sha256(im.tobytes()+neg.tobytes()).hexdigest()))
    assert len(items)==11 and len({r['sha256']for r in items})==10
    (d/'pairs.json').write_text(json.dumps(items))
    # All ID-3 references, not only the diagnostic pivots.
    needs={int(k.split('@')[1]):k for k,rows in json.loads(Path('ref.json').read_bytes()).items()if any(p['sid']==3 for p in rows)}
    assert len(needs)==16 and all(k.startswith('train-d04-c@')for k in needs.values())
    root=Path(os.environ['TWIN'])/'train-d04-c'
    meta=[json.loads(r)for r in (root/'oracle.jsonl').read_text().splitlines()]
    raw,hidden=[cv.VideoCapture(str(root/p))for p in ('footage.avi','hidden.avi')]
    erased={}
    for i in range(4,1+max(needs),4):
        assert raw.grab()and hidden.grab()
        if i not in needs:continue
        org=raw.retrieve()[1][192:];off=hidden.retrieve()[1]
        key=needs[i]
        assert np.array_equal(org,cv.imread('refs/'+key+'.png'))
        assert meta[i]['logic_agrees']and not meta[i].get('restore_warmup')and not meta[i].get('top_mismatch')
        count=int(np.any(org!=off,-1).sum())
        assert count==meta[i]['changed_bottom_pixels']
        assert cv.imwrite(str(d/(key+'-off.png')),off)
        erased[key]=dict(pixels=count,sha256=hashlib.sha256(org.tobytes()+off.tobytes()).hexdigest())
    raw.release();hidden.release()
    (d/'erased.json').write_text(json.dumps(erased))
    print('exported private controls',len(items),len(erased))
if __name__=='__main__':build()
