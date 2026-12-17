"""Private regenerable feature cache for diagnostics, preserving original reference order."""
from branch import *
from footprint import Coverage
from hashlib import sha256
def fingerprint(meta):
    h=sha256(Path('ref.json').read_bytes())
    for k in meta:h.update(Path('refs/'+k+'.png').read_bytes())
    return h.hexdigest()
@torch.inference_mode()
def index(t,build=False):
    name=Path('private_gallery10.npz')
    ix=Index()
    meta=json.loads(Path('ref.json').read_text())
    sig=fingerprint(meta)
    if name.exists() and not build:
        with np.load(name,allow_pickle=False)as d:
            assert str(d['sha256'])==sig and int(d['depth'])==t.depth==10
            ix.p,ix.n,ix.geom=torch.from_numpy(d['p']),torch.from_numpy(d['n']),d['geom']
            ix.ids=np.unique(ix.geom[:,0])
    else:
        s=time.perf_counter()
        for i,(k,objs)in enumerate(meta.items()):
            ix.append(t([cv.imread('refs/'+k+'.png')])[10][0].cpu(),objs)
            if i%20==0:print('ROM',i,round(time.perf_counter()-s,2),flush=True)
        ix.finalize()
        part=name.with_suffix('.writing.npz')
        np.savez(part,sha256=sig,depth=t.depth,p=ix.p.numpy(),n=ix.n.numpy(),geom=ix.geom)
        part.replace(name)
    assert ix.p.shape==(2957,1152)and ix.n.shape==(9216,1152)
    return ix
def predict(ix,rule,feat):
    q=dict(zip(['s','n','m','ix'],ix.similarity(feat.half().float())))
    return rule.apply(q)[2],q
if __name__=='__main__':index(Tower(10),True)
