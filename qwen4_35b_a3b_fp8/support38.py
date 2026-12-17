"""Same optional cross-depth criterion as support4.py, applied to the Qwen3.8 frozen 20-block control.
Run in the pinned Qwen3.8 environment. Earlier private galleries are optional and verified against the inputs."""
from control38 import *
import argparse
def accept(rule,q10,confirmed20):
    y,x=np.indices(q10['ix'].shape)
    x=8*x+4;y=8*y+4
    # Exact pre-component thresholds used in Coverage.apply, with the same icon filter and no isolated-cell cutoff.
    active=(rule.ids[q10['ix']]==3)&(q10['m']>=.075)&(q10['s']>=.35)
    pred=[];votes=[]
    for a in confirmed20:
        c,score,(l,u,r,b)=a
        if c!=3:pred.append(a);continue
        n=int(((x>=l)&(x<=r)&(y>=u)&(y<=b)&active).sum())
        votes.append(n)
        if n:pred.append(a)
    return dict(pred=pred,supporting_cells=votes)

def signature(meta):
    h=hashlib.sha256(Path('ref.json').read_bytes())
    for k in meta:h.update(Path('refs/'+k+'.png').read_bytes())
    return h.hexdigest()
class Check(Control):
    def __init__(self,cache):
        self.net=Tower(10);self.layers=(10,)
        self.ix={10:Index()};self.rule=Coverage();self.cache=None
        if cache is None:
            self.gallery()
            return
        meta=read('ref.json');i=self.ix[10]
        with np.load(cache,allow_pickle=False)as z:
            assert int(z['depth'])==10 and str(z['sha256'])==signature(meta)
            i.p=torch.from_numpy(z['p']);i.n=torch.from_numpy(z['n']);i.geom=z['geom']
        bank=[];items=icons()[0]
        for n,bg in enumerate([k for k,v in meta.items()if not v][:2]):
            im=cv.imread('refs/'+bg+'.png');mask=np.zeros(im.shape[:2],np.bool_)
            for j,(b,m)in enumerate(items.values()):
                x=64+128*(j%2)+4*n-12;y=48+96*(j//2)+4*n-12
                im[y:y+24,x:x+24][m]=b[m]
                mask[y:y+24,x:x+24]=m
            active=mask.reshape(24,8,32,8).sum((1,3))>=20
            bank.append(desc(self.direct(im)[10].half().float())[active])
        self.bank={10:torch.cat(bank)}
    def check(self,fields,files):
        out={}
        for k,r in fields.items():
            chosen=r['20']['confirmed']
            if not any(c==3 for c,s,b in chosen):
                out[k]=dict(pred=chosen,supporting_cells=[]);continue
            z=self.direct(cv.imread(str(files[k])))[10]
            pred,q=self.match(10,z)
            assert [(c,b)for c,s,b in pred]==[(c,b)for c,s,b in r['10']['raw']],k
            sim=(desc(z.half().float())@self.bank[10].T).amax(-1).numpy()
            q['m'][sim>q['s']]=-1
            out[k]=accept(self.rule,q,chosen)
            print(k,out[k]['supporting_cells'],flush=True)
        return out
@torch.inference_mode()
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gallery',type=Path,help='optional original private_gallery10.npz')
    p.add_argument('--neighbours',action='store_true')
    a=p.parse_args()
    t=Check(a.gallery);d=read('q38_fields.json');assert len(d)==226
    out=t.check(d,{k:'frames/'+k+'.png'for k in d})
    Path('q38_support.json').write_text(json.dumps(out))
    if a.neighbours:
        d=read('q38_neighbours.json');assert len(d)==22
        paths={r['key']:'patch_new/%02d_now.png'%r['index']for r in read('patch_new/schedule.json')}
        Path('q38_support_neighbours.json').write_text(json.dumps(t.check(d,paths)))
if __name__=='__main__':run()
