"""Single-pass causal comparison. Retain block 9 (before leakage) and block 12 after projecting out the nine identified MLP edges at 10."""
from tower import Tower
from retrieval import *
class Index(Matcher):
    def __init__(self):
        self.process=desc;self.pos=[];self.neg=[];self.geom=[]
    def append(self,raw,objs):
        t=desc(raw.half().float())
        if not objs:
            self.neg.append(t.flatten(0,1));return
        for o in objs:
            m=torch.tensor(o['mask'])>=20
            self.pos.append(t[m])
            for y,x in m.nonzero().tolist():
                self.geom.append([o['sid'],o['idx'],8*x+4,8*y+4,*o['box']])
    def finalize(self):
        self.p=torch.cat(self.pos);self.n=torch.cat(self.neg);self.geom=np.array(self.geom)
        self.ids=np.unique(self.geom[:,0])
        print('gallery',self.p.shape,self.n.shape)
    def predict(self,r):return super().predict(r.half().float())
def edgecut(t):
    layer=t.model.blocks[9].mlp.linear_fc2
    v=layer.weight[514];ix=(v>.5).nonzero().flatten();sel=v[ix]
    assert ix.tolist()==[766,770,840,1281,2511,3125,3516,3576,3708]
    def tap(_,a,y):
        out=y.clone();out[:,514]-=a[0][:,ix]@sel
        return out
    return layer.register_forward_hook(tap)
@torch.inference_mode()
def run_branch():
    t=Tower(12);handle=edgecut(t)
    tags=['prefix9','edgecut12']
    ix=[Index(),Index()]
    out=[{},{}]
    def process(p):
        f=t([cv.imread(str(p))],taps=(9,))
        return f[9][0],f[12][0]
    ref=json.loads(Path('ref.json').read_text())
    t0=time.perf_counter()
    for i,(k,targets)in enumerate(ref.items()):
        for j,v in enumerate(process(Path('refs')/(k+'.png'))):ix[j].append(v,targets)
        if i%20==0:print('ROM',i,round(time.perf_counter()-t0,2),flush=True)
    for index in ix:index.finalize()
    for i,k in enumerate(plan()):
        for j,v in enumerate(process(Path('frames')/(k+'.png'))):out[j][k]=dict(pred=ix[j].predict(v))
        if i in [16,28,45] or i%25==0:
            for tag,p in zip(tags,out):Path(tag+'.json').write_text(json.dumps(p))
            print('MKV',i+1,round(time.perf_counter()-t0,2),flush=True)
    for tag,p in zip(tags,out):Path(tag+'.json').write_text(json.dumps(p))
    handle.remove()
    print('done',len(out[0]))
if __name__=='__main__':run_branch()
