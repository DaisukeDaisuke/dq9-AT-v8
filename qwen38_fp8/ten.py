"""Same input and output rules, shared prefix. Read block 9, block 10 residual before norm2, and block 10 after its MLP.
Class IDs are never passed into the vision model or used to select a depth."""
from branch import *
from tower import raster
from footprint import Coverage
@torch.inference_mode()
def run10():
    t=Tower(10);view={}
    def pre(_,args):view['a']=raster(args[0],1)[0]
    h=t.model.blocks[9].norm2.register_forward_pre_hook(pre)
    tags=['prefix9','attention10','prefix10']
    meta=json.loads(Path('ref.json').read_text())
    ix=[Index()for _ in tags]
    rule=Coverage()
    def vec(im):
        v=t([im],taps=(9,))
        return (v[9][0],view['a'],v[10][0])
    s=time.perf_counter()
    for i,(k,objs)in enumerate(meta.items()):
        for j,z in enumerate(vec(cv.imread('refs/'+k+'.png'))):ix[j].append(z,objs)
        if i%20==0:print('ROM',i,round(time.perf_counter()-s,3),flush=True)
    for index in ix:index.finalize()
    out={}
    for tag in tags:
        out[tag]={};out[tag+'_footprint']={}
    def save():
        for tag,data in out.items():
            base='shared9' if tag=='prefix9' else tag
            p=Path(base+'.partial')
            p.write_text(json.dumps(data));p.replace(base+'.json')
    for i,k in enumerate(plan()):
        for j,z in enumerate(vec(cv.imread('frames/'+k+'.png'))):
            q=ix[j].similarity(z.half().float())
            a,b,c,e=rule.apply(dict(zip(['s','n','m','ix'],q)))
            assert a==ix[j].read(q)
            out[tags[j]][k]=dict(pred=a)
            out[tags[j]+'_footprint'][k]=dict(pred=c,evidence=e)
        if i in [16,28,45] or i%25==0:
            save()
            print('MKV',i+1,round(time.perf_counter()-s,2),flush=True)
    save()
    h.remove();print('done',len(out['prefix10']))
if __name__=='__main__':run10()
