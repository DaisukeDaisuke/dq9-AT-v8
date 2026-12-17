"""Same game scene with enemy display disabled. Trace direct transmission, never tune on MKV."""
import cv2 as cv
from tower import *
cv.setNumThreads(1)
def pairs():
    d=Path('witness');f=d/'pairs.json'
    if not f.exists():
        yield from pairs_uncached()
        return
    for r in json.loads(f.read_bytes()):
        key=r['key']
        im,neg=[cv.imread(str(d/(key+'-'+tag+'.png')))for tag in ('on','off')]
        assert hashlib.sha256(im.tobytes()+neg.tobytes()).hexdigest()==r['sha256']
        yield r['scene'],r['frame'],im,neg,np.any(im!=neg,axis=-1)
def pairs_uncached():
    root=Path(os.environ['TWIN'])
    for f in sorted(root.glob('train-*')):
        a,b,c=[cv.VideoCapture(str(f/g))for g in ('footage.avi','hidden.avi','masks.avi')]
        rows=[json.loads(x) for x in (f/'oracle.jsonl').read_text().splitlines()]
        used=set()
        for i in range(1,int(a.get(cv.CAP_PROP_FRAME_COUNT))+1):
            im=a.read()[1][192:];neg=b.read()[1];mask=c.read()[1][:,:,0]>127
            r=rows[i*4];half=int(i>=a.get(cv.CAP_PROP_FRAME_COUNT)/2)
            if i<5 or half in used or not r.get('logic_agrees')or r.get('restore_warmup')or r.get('top_mismatch'):continue
            if not 100<=int(mask.sum())<=6000:continue
            assert np.array_equal(np.any(im!=neg,-1),mask)
            if not int(mask.sum())==r.get('changed_bottom_pixels'):continue
            used.add(half)
            yield f.name,i*4,im,neg,mask
            if len(used)==2:break
        for p in [a,b,c]:p.release()
def trace(t,im,neg,m):
    q=torch.from_numpy(m).reshape(24,8,32,8).sum((1,3))
    src=(q>0);outside=~(F.max_pool2d(src[None,None].float(),3,1,1).squeeze().bool())
    hooks=[];log=[]
    def push(j,what,x):
        a,b=raster(x,2);d=a-b;s=d.square().sum(-1);e=s.sum().clamp_min(1e-20)
        c=1-F.cosine_similarity(a,b,dim=-1)
        top=s.argmax().item();ch=d.square().sum((0,1));v,ii=ch.topk(4)
        log.append(dict(block=j,stage=what,peak=bool(src.flatten()[top]),peakxy=[int(top%32),int(top//32)],npatch=int(src.sum()),
            on=float(s[src].sum()/e),far=float(s[outside].sum()/e),energy=float(e),top4=float(v.sum()/e),channels=ii.tolist(),
            on_angle=float(c[src].mean()),far_angle=float(c[outside].mean()),on_norm=float(a[src].norm(dim=-1).median()),delta_norm=float(s[src].sqrt().median())))
    hooks.append(t.model.blocks[0].register_forward_pre_hook(lambda _,args:push(0,'stem',args[0])))
    for j,k in enumerate(t.model.blocks,1):
        for what,p in [('attention',k.attn),('mlp',k.mlp),('out',k)]:
            hooks.append(p.register_forward_hook(lambda _,a,y,j=j,what=what:push(j,what,y)))
    try:t([im,neg])
    finally:
        for h in hooks:h.remove()
    return log
if __name__=='__main__':
    t=Tower(27);allrows=[]
    for n,k,im,neg,m in pairs():
        s=time.perf_counter()
        allrows.append(dict(scene=n,frame=k,pixels=int(m.sum()),log=trace(t,im,neg,m)))
        print(n,k,int(m.sum()),'sec',round(time.perf_counter()-s,3))
    Path('causal.json').write_text(json.dumps(allrows,indent=1))
    for row in zip(*(r['log']for r in allrows)):
        if row[0]['stage']in ('out','stem'):
            print(row[0]['block'],sum(z['peak']for z in row),*[round(float(np.median([z[f]for z in row])),6)for f in ['on','far','top4','on_angle','far_angle','on_norm','delta_norm']])
