"""Analytic copy-only interventions. No optimizer, labels, model save, parameter search or checkpoint writes.
The one-sample edit can overfit that input. The two directions are computed only in private RAM."""
from pathlib import Path
from copy import copy,deepcopy
import hashlib,json,numpy as np,torch,cv2 as cv
from tower import Tower,packed,raster
from retrieval import desc
from gallery10 import index,Coverage,predict
from confirm10 import icon_bank,confirmed
from rom_icon import icons
cv.setNumThreads(1)
def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def hash_state(t):
    return {k:digest(v)for k,v in t.model.state_dict().items()}
def independent(t):
    r=copy(t);r.model=deepcopy(t.model)
    assert all(a.data_ptr()!=b.data_ptr()and torch.equal(a,b)for a,b in zip(t.model.parameters(),r.model.parameters()))
    return r
def state_check(t,prior,edited,expected):
    assert prior==hash_state(t)
    after=hash_state(edited)
    changed=[k for k in prior if prior[k]!=after[k]]
    assert set(changed)==set(expected),changed
    return dict(original_unchanged=True,original_tensors=len(prior),untouched_copies=len(prior)-len(changed),changed=changed)
@torch.inference_mode()
def skew(t):
    w=t.model.patch_embed.proj.weight
    before=w.clone()
    # Equal duplicate frames preserve their exact mathematical output, while the old time tap is halved.
    w[:,:,0].copy_(before[:,:,0]*.5);w[:,:,1].copy_(before[:,:,1]+before[:,:,0]*.5)
    delta=((w[:,:,0]+w[:,:,1])-(before[:,:,0]+before[:,:,1])).abs().max()
    return dict(max_equal_frame_sum_error=float(delta),relative_change=float((w-before).norm()/before.norm()))
def pack_two(t,past,now):
    pix,grid=t.prep([past,now]);a=pix.view(2,768,3,2,16,16)
    assert torch.equal(a[:,:,:,0],a[:,:,:,1])
    return a[:,:,:,0].permute(1,2,0,3,4).reshape(768,-1),grid[:1]
def pair(t,past,now):
    p,g=pack_two(t,past,now)
    return raster(t.model(p,grid_thw=g).last_hidden_state)[0]
def normalize(p):return [(c,b)for c,s,b in p]
def get(name):return json.loads(Path(name).read_bytes())
def grid_outputs(ix,rule,z,bank=None):
    p,q=predict(ix,rule,z)
    if bank is None:return p,q
    sim=(desc(z.half().float())@bank.T).amax(-1).numpy()
    q['m'][sim>q['s']]=-1.
    return rule.apply(q)[2],q
def last_kw(t,im):
    kw={}
    h=t.model.blocks[-1].register_forward_pre_hook(lambda _,args,kwargs:kw.update(kwargs),with_kwargs=True)
    try:t([im])
    finally:h.remove()
    return kw
def capture_last(t,z,kw):
    saved={}
    def hook(_,a,y):saved['u']=a[0]
    h=t.model.blocks[-1].mlp.linear_fc2.register_forward_hook(hook)
    try:y=t.model.blocks[-1](z,**kw)
    finally:h.remove()
    return raster(y)[0],raster(saved['u'])[0]
def local(a,xy):
    x,y=xy;return a[y//8,x//8]-a.mean((0,1))
@torch.inference_mode()
def edit(t,edited,saved,kw):
    # y is the final vector in a mean-centred cell. h is the matching MLP input, centred in exactly the same way.
    # Choose the positive/negative pair from the original readout. No thresholds, boxes, or species lists are changed.
    source=saved['sample'];refs=saved['refs'];xy=saved['xy'];q,h=capture_last(t,source,kw)
    p,hp=capture_last(t,refs[0][0],kw);n,hn=capture_last(t,refs[1][0],kw)
    u=local(h,xy);q0=local(q,xy);p0=local(p,refs[0][1]);n0=local(n,refs[1][1])
    # Remove the two control keys to guarantee that these exact reference directions are unchanged.
    a=local(hp,refs[0][1]);b=local(hn,refs[1][1])
    a=a/a.norm();b=b-(b@a)*a;b=b/b.norm()
    v=u-(u@a)*a-(u@b)*b
    assert float(v.norm()/u.norm())>1.e-3
    key=v/(v@u)
    # One half step on the chord to the original winning ROM prototype, in normalized coordinates.
    correction=.5*(p0*(q0.norm()/p0.norm())-q0)
    delta=correction[:,None]*key[None,:]
    w=edited.model.blocks[-1].mlp.linear_fc2.weight
    w0=t.model.blocks[-1].mlp.linear_fc2.weight
    assert w.data_ptr()!=w0.data_ptr()and torch.equal(w,w0)
    w.add_(delta)
    out=dict(shift_rank=1,key_relative_norm=float(v.norm()/u.norm()),control_key_response=[float(local(hp,refs[0][1])@key),float(local(hn,refs[1][1])@key)],
       delta_relative=float(delta.norm()/w0.norm()),source_response=float(u@key),shift_over_query=float(correction.norm()/q0.norm()),
       control_ref_cos=float((p0@n0)/(p0.norm()*n0.norm())))
    target=q0+correction
    q1=local(capture_last(edited,source,kw)[0],xy)
    out['relative_write_error']=float((q1-target).norm()/target.norm())
    return out,key
def recipe():
    # Output coordinates of the missed patch (not a deployment-time condition), and the observed nearest references.
    return dict(key='4697_4910_1165',xy=[132,52],pos=['train-d04-c@536',204,76],neg=['hidden-train-f05-b@868',148,68])
def from_cache(load):
    r=recipe()
    return dict(xy=r['xy'],sample=load('field',r['key']),refs=[(load('rom',r[j][0]),r[j][1:])for j in ('pos','neg')])
