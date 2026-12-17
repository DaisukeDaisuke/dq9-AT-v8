"""One causal test derived from the near-equal Conv3D kernels: keep the 4 images physically separate through block 9.
Open attention in block 10 across the four time points. No learned temporal encoding, no future frame, no retraining."""
from gallery10 import *
from tower import raster
import history
from temporal10 import scores,rel,read
def kernel(w):
    a,b=w.double().unbind(2)
    return dict(t0_norm=float(a.norm()),t1_norm=float(b.norm()),t0_t1_cosine=float((a*b).sum()/(a.norm()*b.norm())),
        antisymmetric_share=float((a-b).square().sum()/(2*w.double().square().sum())))
@torch.inference_mode()
def run():
    data=history.rows();base=read('prefix10_footprint.json')
    t=Tower(10);ix=index(t);rule=Coverage();blk=t.model.blocks[-1]
    w=t.model.patch_embed.proj.weight
    kernel_info=kernel(w)
    print(kernel_info,flush=True)
    records={};s=time.perf_counter()
    def snap(_,args,kwargs):
        trace['z']=args[0];trace['kw']=dict(kwargs)
    for i,k in enumerate(data):
        images=history.load4(k)
        pix,grid=t.prep(images)
        a=pix.view(4,768,3,2,16,16)[:,:,:,0]
        # Linear decomposition, before bias. Compare average and temporal-difference responses for the latest actual pair.
        mean=(a[-1]+a[-2])*.5
        diff=(a[-1]-a[-2])*.5
        sm=mean.reshape(768,-1)@(w[:,:,0]+w[:,:,1]).reshape(1152,-1).T
        dt=diff.reshape(768,-1)@(w[:,:,1]-w[:,:,0]).reshape(1152,-1).T
        pair=a[-2:].permute(1,2,0,3,4).reshape(768,-1)
        orig=t.model.patch_embed(pair)-t.model.patch_embed.proj.bias
        check=rel(orig,sm+dt);assert check<5e-6
        trace={}
        h=blk.register_forward_pre_hook(snap,with_kwargs=True)
        try:y=t.model(pix,grid_thw=grid).last_hidden_state
        finally:h.remove()
        cu=trace['kw']['cu_seqlens'];assert cu.tolist()==[0,768,1536,2304,3072]
        z=trace['z'];kw=trace['kw']
        def linked(z):
            return blk(z,**dict(kw,cu_seqlens=cu[[0,4]]))[-768:]
        q=linked(z);single=y[-768:]
        def preds(z):return predict(ix,rule,raster(z)[0])[0]
        def shape(p):return [(c,b)for c,v,b in p]
        single_pred=preds(single);assert shape(single_pred)==shape(base[k]['pred']),k
        # Earlier images only contribute through K,V of the newly linked block; no temporal index is supplied.
        # Changing the order of history should have negligible effect. Repeating the current frame removes all history.
        no_history=linked(z[-768:].repeat(4,1))
        reversed_history=linked(z.reshape(4,768,-1)[[2,1,0,3]].reshape(3072,-1))
        row=dict(single=single_pred,linked4=preds(q),decomp_rel=check,
                 time_difference_over_mean_norm=float(dt.norm()/sm.norm()),
                 rel_history=rel(q,no_history),rel_history_reversal=rel(q,reversed_history),control_rel=rel(single,no_history))
        records[k]=row
        print(i,k,[c for c,v,b in row['linked4']],row['rel_history'],row['rel_history_reversal'],round(time.perf_counter()-s,2),flush=True)
        paired=scores({k:dict(single=v['single'],native=v['linked4'],linked10=v['linked4'])for k,v in records.items()})
        Path('cross4.json').write_text(json.dumps(dict(kernel=kernel_info,records=records,metal=dict(single=paired['single'],linked4=paired['native'])),indent=1))
    print('done',paired['native'],flush=True)
if __name__=='__main__':run()
