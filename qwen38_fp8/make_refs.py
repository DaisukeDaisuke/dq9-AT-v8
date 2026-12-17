"""Optional custom gallery for inference without the private benchmark. See README; masks use white = visible body."""
import json,sys,cv2 as cv,numpy as np
from pathlib import Path
def build(spec):
    out=Path('refs');cards={};ordinal=0
    if Path('ref.json').exists() or out.exists() or Path('feature_cache').exists():raise SystemExit('use a fresh private work directory')
    groups=json.loads(spec.read_bytes())
    out.mkdir()
    if not any(not q['objects']for q in groups):raise ValueError('include an enemy-free negative field')
    for i,q in enumerate(groups):
        im=cv.imread(str(spec.parent/q['image']))
        if im is None or im.shape!=(192,256,3):raise ValueError('every image must be a 256x192 BGR field')
        name='custom-%05d'%i;actors=[]
        for r in q['objects']:
            m=cv.imread(str(spec.parent/r['mask']),cv.IMREAD_GRAYSCALE)
            if m is None or m.shape!=(192,256):raise ValueError('every mask must cover the full field')
            m=m>=128
            yy,xx=np.where(m)
            a=m.reshape(24,8,32,8).sum((1,3))
            if not np.any(a>=20):raise ValueError('no eligible masked patch')
            k=int(r['id'])
            if k<0 or k>65535:raise ValueError('use an integer reference ID 0..65535')
            box=list(map(int,[xx.min(),yy.min(),xx.max()+1,yy.max()+1]))
            actors.append(dict(idx=ordinal,sid=k,box=box,mask=a.tolist()))
            ordinal+=1
        cards[name]=actors
        assert cv.imwrite(str(out/(name+'.png')),im)
    if not ordinal:raise ValueError('include at least one positive field')
    Path('ref.json').write_text(json.dumps(cards))
    print(len(cards),'fields',ordinal,'reference objects')
if __name__=='__main__':build(Path(sys.argv[1]))
