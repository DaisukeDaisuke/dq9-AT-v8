"""Post-hoc transfer diagnostic, not an inference step. No optimization, labels, saved activations or parameter edits.
The cell was fixed by the earlier Qwen3.8 miss. Verified positive and negative endpoints are frozen per readout.
A single query-only branch ablation follows its largest late positive projection, with a fixed reference gallery.
"""
from detect4 import *
from vision4 import grid
from torch.nn import functional as F
K='4697_4910_1165'
XY=(132,52)
def centered(a):
    x,y=XY
    z=grid(a)
    return z[y//8,x//8]-z.mean((0,1))
def collect(net,imgs):
    data={};handles=[]
    def first(_,args):data[0,'stem']=(None,None,centered(args[0]))
    handles.append(net.v.m.blocks[0].register_forward_pre_hook(first))
    for i,layer in enumerate(net.v.m.blocks,1):
        for key,project in [('attn',layer.attn.proj),('mlp',layer.mlp.linear_fc2)]:
            def watch(mod,a,b,i=i,kind=key):data[i,kind]=(mod,centered(a[0]),centered(b))
            handles.append(project.register_forward_hook(watch))
    try:final=net.v(*imgs)
    finally:
        for h in handles:h.remove()
    return final,data
def readout(net,j,y):
    ix=net.ix[j];x0,y0=[k//8 for k in XY]
    p,q=net.match(j,y)
    u=desc(y.half().float())[y0,x0]
    pos=ix.p@u;neg=ix.n@u
    # Metal direction is used only for analysis; the detector still competes against all ten classes.
    target=(ix.geom[:,0]==3)
    i=int(pos.masked_fill(torch.as_tensor(~target),-1e6).argmax())
    n=int(neg.argmax());v=int(q['ix'][y0,x0])
    s=float(q['s'][y0,x0]);bn=float(q['n'][y0,x0]);m=float(q['m'][y0,x0])
    _,cc,st,_=cv.connectedComponentsWithStats(((q['m']>=.075)&(q['s']>=.35)).astype(np.uint8),8)
    cid=cc[y0,x0];area=int(st[cid,4])if cid>0 else 0
    actual=[float(t)for t in (s,bn,m)]
    result=dict(positive=i,negative=n,positive_class=int(ix.geom[v,0]),component_cells=area,s=actual[0],n=actual[1],
        margin=actual[2],best_metal_s=float(pos[i]),underlying_peak=float((pos[i]-neg[n])/(1-neg[n]).clamp_min(1e-6)),
        pred=p,hit=confirmed([XY[0],XY[1],XY[0],XY[1]],p))
    return result,ix.p[i],ix.n[n]
def projection(net,j,y,events):
    r,p,n=readout(net,j,y)
    x0,y0=[k//8 for k in XY]
    f=y[y0,x0]-y.mean((0,1));den=f.norm()
    seq={}
    for tau,name in [(0.,'gap'),(.25,'singleton')]:
        axis=p-(1.-tau)*n;parts=[]
        for (layer,what),(mod,a,b)in events.items():
            if layer>j:continue
            s=float((b@axis)/den)
            part=dict(layer=layer,type_code={'stem':0,'attn':1,'mlp':2}[what],score=s)
            if mod is not None:
                contrib=a*(mod.weight.T@axis)/den
                part['err']=abs(float(contrib.sum())-s)
                if what=='attn':contrib=contrib.reshape(16,-1).sum(-1)
                max_i=int(contrib.argmax());min_i=int(contrib.argmin())
                part.update(max_idx=max_i,max_value=float(contrib[max_i]),min_idx=min_i,min_value=float(contrib[min_i]))
            parts.append(part)
        total=sum(v['score']for v in parts)-tau
        score=float(f@axis/den)-tau
        assert abs(total-score)<1e-4
        seq[name]=dict(parts=parts,exact=score,net_first10=sum(v['score']for v in parts if v['layer']<=10),
                       net_late=sum(v['score']for v in parts if v['layer']>10),
                       decomposition_error=abs(score-total),stored=r['best_metal_s']-(1.-tau)*r['n']-tau)
    r.update(seq)
    return r
def strength(net):
    h=hashlib.sha256()
    for k,v in net.v.m.named_parameters():
        h.update(k.encode());h.update(v.detach().numpy())
    return h.hexdigest()
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path)
    args=p.parse_args()
    net=Detector((10,20),verify=False,cache=args.cache,expected=Path('fingerprint20.json'))
    before=strength(net)
    now=cv.imread('frames/'+K+'.png');past=cv.imread('history/'+K+'_-30.png')
    out={}
    for tag,images in [('current',[now]),('pair',[past,now])]:
        f,events=collect(net,images)
        out[tag]={j:projection(net,j,y,events)for j,y in f.items()}
        for j,r in out[tag].items():
            print(tag,j,{k:r[k]for k in ('positive_class','s','n','margin','component_cells','hit')},
                  'first/late',r['singleton']['net_first10'],r['singleton']['net_late'],flush=True)
    selected=max([q for q in out['current'][20]['singleton']['parts']if q['layer']>10],key=lambda q:q['score'])
    layer=net.v.m.blocks[selected['layer']-1]
    project=layer.attn.proj if selected['type_code']==1 else layer.mlp.linear_fc2
    # This intervention removes the branch after the projection. It is a forward hook; there is no in-place edit.
    h=project.register_forward_hook(lambda mod,args,y:torch.zeros_like(y))
    try:
        ablated=readout(net,20,net.v(now)[20])[0]
    finally:h.remove()
    assert before==strength(net)
    out['diagnostic']=dict(branch=selected,ablated_current=ablated,model_unchanged=True)
    Path('transfer4.json').write_text(json.dumps(out,indent=1))
    print('late branch',selected,'ablation',ablated,flush=True)
if __name__=='__main__':main()
