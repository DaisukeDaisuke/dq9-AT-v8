"""Qwen4 analytic rank-one difference, off by default; never modify a checkpoint.
Same deterministic half-step as the 3.8 copy test. Only one calibration query,
one positive reference cell and one background reference cell are used. The
unchanged image gallery and original verification logic apply to either path.
The learned-by-construction vectors are private and are not a model distribution.
"""
import argparse,json,math,os,time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from trace_depth import Native,Gallery,image,images,inspect,cell,as_grid,write,feats_sha
from match4 import confirmed,plan,read
from contextlib import contextmanager
from score_depth import rects

def project(layer,forward):
    h={}
    def see(_,a,out):h['fc_input']=a[0]
    handle=layer.register_forward_hook(see)
    try:
        z=forward()
    finally:handle.remove()
    return z,h['fc_input']

@contextmanager
def use(layer,edit):
    if edit is None:
        yield
        return
    key,correction=edit
    handle=layer.register_forward_hook(lambda _,a,y:y+(a[0]@key).unsqueeze(-1)*correction)
    try:yield
    finally:handle.remove()

def compare_point(g,j,z,row):
    x,y=[q//8 for q in row['xy']]
    roi=np.zeros((24,32),bool);roi[y,x]=True
    r,v=inspect(g,j,z,x,y,row['box'],roi)
    return {k:r[k]for k in ('s','n','r','margin','winner','cell_component','singleton_reject','local_raw','local_icon')},v

def reference(g,j,tar):
    meta=read('ref.json')
    indexed={r['idx']:k for k,v in meta.items()for r in v}
    k=g.ix[j].geom[tar['p']]
    pos=(indexed[int(k[1])],int(k[2])//8,int(k[3])//8)
    n=tar['neg'];k=[k for k,v in meta.items()if not v][n//768]
    negative=(k,n%32,(n%768)//32)
    return pos,negative

def native_cell(net,layer,j,im,x,y):
    obj,h=project(layer,lambda:net.run(im,[j])[j])
    return obj,cell(obj,x,y),h,cell(as_grid(h),x,y)

def details(net,gal,row,layer,j,edit):
    k=row['key'];past,now=images(k)
    with use(layer,edit):
        solo=net.run([now],[j])[j];pair=net.run([past,now],[j])[j]
    before=compare_point(gal,j,solo,row)[0]
    timev=compare_point(gal,j,pair,row)[0]
    return dict(solo=before,pair=timev,pixels=[feats_sha(past),feats_sha(now)])

def derive(net,gal,j,row,model_sig):
    old,now=images(row['key']);x,y=map(lambda u:u//8,row['xy'])
    linear=net.m.blocks[j-1].mlp.linear_fc2
    z,q0,raw_h,u=native_cell(net,linear,j,[now],x,y)
    m=np.zeros((24,32),bool);m[y,x]=True
    r,_=inspect(gal,j,z,x,y,row['box'],m)
    (k,rx,ry),(nk,nx,ny)=reference(gal,j,r)
    _,p0,_,a0=native_cell(net,linear,j,[image(Path('refs')/(k+'.png'))],rx,ry)
    _,n0,_,b0=native_cell(net,linear,j,[image(Path('refs')/(nk+'.png'))],nx,ny)
    a=a0/a0.norm();b=b0-(b0@a)*a;b=b/b.norm()
    v=u-(u@a)*a-(u@b)*b
    assert float(v.norm()/u.norm())>1.e-3
    key=v/(v@u)
    correction=.5*(p0*(q0.norm()/p0.norm())-q0)
    edit=(key,correction)
    with use(linear,edit):
        qq=cell(net.run([now],[j])[j],x,y)
    with use(linear,None):
        off=net.run([now],[j])[j]
    assert torch.equal(off,z)
    # Isolate only the one copied projection for a mathematical equivalence
    # control; the inference path uses neither this copy nor an edited model.
    copied=deepcopy(linear)
    assert copied.weight.data_ptr()!=linear.weight.data_ptr() and torch.equal(copied.weight,linear.weight)
    d=correction[:,None]*key[None,:];copied.weight.add_(d)
    analytic=linear(raw_h)+(raw_h@key).unsqueeze(-1)*correction
    changed_copy=copied(raw_h)
    error=float((analytic-changed_copy).norm()/analytic.norm())
    assert error<2e-6 and float((qq-q0-correction).norm()/qq.norm())<2e-5
    assert model_sig==net.digest()
    diagnostics=dict(layer=j,changed_weight_count=0,projected_rank=1,fixed_half_step=.5,
            source_response=float(u@key),control_response=[float(a0@key),float(b0@key)],
            rel_delta=float(d.norm()/linear.weight.norm()),relative_copy_error=error,
            relative_centered_readback_error=float((qq-q0-correction).norm()/qq.norm()),
            shift_norm_ratio=float(correction.norm()/q0.norm()),
            no_edit=details(net,gal,row,linear,j,None),patched=details(net,gal,row,linear,j,edit),unchanged=True)
    return edit,diagnostics

def run(net,g,j,linear,edit,k):
    now=image(Path('frames')/(k+'.png'))
    with use(linear,edit):
        z=net.run([now],[j])[j]
        (_,_,raw,_),q=g.match(j,z);ic,_=g.veto(j,z,q)
        out=dict(raw=raw,icon=ic,confirmed=ic)
        if any(a[0]==3 for a in ic):
            past,_=images(k);p=net.run([past,now],[j])[j]
            pair=g.match(j,p)[0][2]
            out['pair']=pair
            out['confirmed']=[a for a in ic if a[0]!=3 or confirmed(a[2],pair)]
    return out

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--layer',type=int,default=10);ap.add_argument('--cache',type=Path);ap.add_argument('--loaded-depth',type=int,default=20)
    ap.add_argument('--diagnostic',type=Path,default=Path('patch_depth_diagnostic.json'));ap.add_argument('--probes',type=Path)
    ap.add_argument('--edit-file',type=Path);ap.add_argument('--case',default='T0');ap.add_argument('--disable',action='store_true')
    ap.add_argument('--frames',type=Path);ap.add_argument('--out',type=Path)
    a=ap.parse_args();j=a.layer
    assert 1<=j<=a.loaded_depth<=20
    if a.probes and a.disable:ap.error('cannot derive with --disable')
    net=Native('4',a.loaded_depth);sig=net.digest()
    g=Gallery(net,(j,),sig,a.cache)
    edit=None
    if a.probes:
        q=next(r for r in read(a.probes)if r['case']==a.case)
        edit,diag=derive(net,g,j,q,sig)
        write(a.diagnostic,diag)
        if a.edit_file:
            f=a.edit_file.with_suffix('.writing.npz')
            np.savez(f,key=edit[0].numpy(),shift=edit[1].numpy(),sha=sig,layer=j)
            f.replace(a.edit_file)
    elif a.edit_file and not a.disable:
        with np.load(a.edit_file,allow_pickle=False)as z:
            assert str(z['sha'])==sig and int(z['layer'])==j
            edit=(torch.from_numpy(z['key']),torch.from_numpy(z['shift']))
        assert edit[0].dtype==edit[1].dtype==torch.float32
        assert all(torch.isfinite(v).all() for v in edit)
    layer=net.m.blocks[j-1].mlp.linear_fc2
    frozen=read('q4_fields.json')if a.out and j in (10,20)else {}
    if a.out:
        out={};keys=read(a.frames)if a.frames else plan()
        start=time.monotonic()
        for q,k in enumerate(keys,1):
            out[k]=run(net,g,j,layer,edit,k)
            if q in (1,11,43,99,177) and k in frozen:
                off=run(net,g,j,layer,None,k)
                for tag in ('raw','icon','confirmed'):
                    assert rects(off[tag])==rects(frozen[k][str(j)][tag]),(k,tag)
            if q==1 or q%15==0 or q==len(keys):
                write(a.out,out);print('PATCHED' if edit else 'UNPATCHED',q,len(keys),round(time.monotonic()-start,2),flush=True)
        assert len(out)==len(keys) and net.digest()==sig
if __name__=='__main__':main()

