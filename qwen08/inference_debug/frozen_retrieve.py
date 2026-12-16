"""Frozen Qwen spatial retrieval. No fit, no gradients, no weights written.

Only external input to a query is its current field image and a reference
sprite bank. A model and optional physical scene labels are read separately
for measurement. ROIs in the optional debug mode are not used in detection.
"""
from pathlib import Path
from collections import defaultdict
import argparse, json, math, time
import numpy as np
import cv2 as cv
from scipy.ndimage import uniform_filter
from scipy.optimize import linear_sum_assignment
from qwen_visual import Encoder
cv.setNumThreads(1)

MODES=('raw','linear','angle')
LAYERS=(0,2,4,8,12,'merged')
SIZE=(10,16,23,32,44)
CELL=(4,4)
RA=1


def unit(x):
    return x/(np.linalg.norm(x,axis=-1,keepdims=True)+1e-6)


def contrast(x):
    # Subtract a local center-surround mean, without fitting feature weights.
    return x-uniform_filter(x,size=(1,7,7,1),mode='mirror')


def features(x,mode):
    x=np.asarray(x,dtype='f')
    if mode=='raw':return x
    if mode in ('drop12-raw','drop12-angle','drop12-cap'):
        x=x.copy()
        if mode=='drop12-cap':
            lim=8*np.maximum(np.median(np.abs(x),axis=-1,keepdims=True),1.e-4)
            x=np.clip(x,-lim,lim)
        else:
            x[..., [145,301]]=0
        return x if mode=='drop12-raw' else unit(contrast(unit(x)))
    if mode=='angle':return unit(contrast(unit(x)))
    if mode=='linear':return contrast(x)
    raise ValueError(mode)


def rgba64(tile,fh,root,phase):
    x0,y0,bw,bh=cv.boundingRect(tile[:,:,3].copy())
    small=tile[y0:y0+bh,x0:x0+bw]
    if min(bw,bh)<2:return None
    rat=min(fh/bh,48./bw)
    w,h=max(3,round(rat*bw)),max(3,round(rat*bh))
    parts=cv.resize(small,(w,h),interpolation=cv.INTER_AREA).astype('f')/255
    px,py=36+phase[0],36+phase[1]
    u,v=round(px-w/2),round(py-h/2)
    image=np.zeros((64,64,4),'f')
    image[v:v+h,u:u+w]=parts
    return image, (u+root[0]*w-36,v+root[1]*h-36)


def bank(path, limit):
    from itertools import cycle
    d=np.load(path,allow_pickle=False)
    labels=[int(name.split('_')[0])for name in d['views']]
    indices=defaultdict(list)
    for j,n in enumerate(labels):indices[n].append(j)
    indices={n:[v[i]for i in np.linspace(0,len(v)-1,min(len(v),limit),dtype=int)]for n,v in indices.items()}
    seq=[];meta=[]
    phases=cycle([(0,0),(-2,1),(2,-1),(0,1)])
    for n,js in indices.items():
        for j in js:
            for size in SIZE:
                pair=rgba64(d['bgra'][j],size,d['root'][j],next(phases))
                if pair is None:continue
                sprite,delta=pair
                seq.append(sprite);meta.append((n,size,*delta))
    return np.stack(seq),np.asarray(meta,'f')


def vec_grid(x,mode):
    x=features(x,mode)
    x=np.pad(x,((0,0),(RA,RA),(RA,RA),(0,0)),mode='edge')
    v=np.lib.stride_tricks.sliding_window_view(x,(2*RA+1,2*RA+1),axis=(1,2))
    z=v.transpose(0,1,2,4,5,3)
    # Center/near neighbors have more support than diagonals.
    kernel=np.array([[.5,.78,.5],[.78,1.,.78],[.5,.78,.5]],'f')
    z=z*kernel[None,None,None,:,:,None]
    return z.reshape(*z.shape[:3],-1)


def refs(encoder,sprites,meta,batch=8,ablate=False,selected=None):
    # One deliberately neutral background for these written templates.
    # The no-sprite control follows the very same weights and preprocessing.
    yy,xx=np.indices((64,64))
    back=np.stack([112+xx*.16-yy*.28,117+yy*.19-xx*.28,117+xx*.06+yy*.09],-1)
    base=np.clip(back,0,255).astype('uint8')
    layers,merge=((12,),False) if ablate else (LAYERS[:-1],True)
    key_modes={}
    if selected:
        for literal in selected:
            lay,m=literal.split('-',1)
            key=lay if lay=='merged' else int(lay)
            key_modes.setdefault(key,[]).append(m)
        layers=tuple(sorted(k for k in key_modes if k!='merged'))
        merge='merged' in key_modes
    plain=encoder(base,hw=(128,128),layers=layers,merge=merge)
    by=defaultdict(list)
    for i in range(0,len(sprites),batch):
        x=sprites[i:i+batch]
        im=np.clip(255*x[:,:,:,:3]*x[:,:,:,3:]+back*(1-x[:,:,:,3:]),0,255).astype('uint8')
        y=encoder(im,hw=(128,128),layers=layers,merge=merge)
        for k,v in y.items():
            raw=v.float().numpy()
            bg=plain[k].float().numpy()
            cell=CELL if k!='merged' else (2,2)
            modes=key_modes[k] if selected else (('raw','angle','drop12-raw','drop12-angle','drop12-cap') if ablate else MODES)
            for m in modes:
                # Keep only what changed when the body was added at this
                # location; baseline cancels the templating background.
                dl=vec_grid(raw,m)-vec_grid(bg,m)
                by[k,m].append(unit(dl[:,cell[0],cell[1]]))
    return {k:np.concatenate(v)for k,v in by.items()}


def frames(data, split):
    b=data/split
    doc=json.loads((b/'metadata.json').read_text())
    image=np.load(b/'stacked.npy',mmap_mode='r',allow_pickle=False)
    assert image.shape[0]==len(doc['windows'])
    return doc['windows'],image[:,-1,192:]


def keep(d,m,unitpix,thresh,keep_count=10):
    h,w,r=d.shape
    s=np.max(d,axis=-1)
    rank=np.argmax(d,axis=-1)
    b=(s>=cv.dilate(s,np.ones((3,3),'uint8')))&(s>thresh)
    p=[]
    root_ref=36. if unitpix==8 else 40.
    for ny,nx in sorted(zip(*np.nonzero(b)),key=lambda rc:-s[rc])[:keep_count*2]:
        j=rank[ny,nx]
        typ,size,dx,dy=m[j]
        xy=[(nx+.5)*unitpix+dx-(root_ref-36),(ny+.5)*unitpix+dy-(root_ref-36)]
        if not (0<=xy[0]<256 and 0<=xy[1]<192):continue
        if any(math.dist(xy,q['foot'])<18 for q in p):continue
        other=np.max(d[ny,nx,m[:,0]!=typ],initial=-1.)
        p.append(dict(foot=[round(float(z),3)for z in xy],species=int(typ),score=float(s[ny,nx]),margin=float(s[ny,nx]-other)))
        if len(p)==keep_count:break
    return p


def infer(encoder,model,meta,image):
    layers=tuple(sorted({l for l,m in model if l!='merged'}))
    y=encoder(image,hw=(384,512),layers=layers,merge=any(l=='merged' for l,m in model))
    out={}
    for (layer,mode),r in model.items():
        q=y[layer].float().numpy()
        x=unit(vec_grid(q,mode))
        dot=(x@r.T)[0]
        out[f'{layer}-{mode}']=keep(dot,meta,16 if layer=='merged' else 8,.005)
    return out


def match(gt,pred,typed,r=18.):
    dx=np.linalg.norm(np.asarray([q[1:]for q in gt],'f').reshape(-1,2)[:,None,:]-np.asarray([q['foot']for q in pred],'f').reshape(-1,2)[None,:,:],axis=-1)
    valid=dx<=r
    if typed:
        valid &= np.asarray([q[0]for q in gt],int)[:,None]==np.asarray([x['species'] if x['species'] is not None else -9 for x in pred],int)[None,:]
    i,j=linear_sum_assignment(np.where(valid,dx,1.e6))
    good=[(int(a),int(b),round(float(dx[a,b]),2))for a,b in zip(i,j)if valid[a,b]]
    return np.array([len(good),len(pred)-len(good),len(gt)-len(good)],int),good


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('bank',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--splits',nargs='+',default=['dev','real','events','fresh'])
    p.add_argument('--ablate-last',action='store_true',help='test frozen last-layer appearance after suppressing dominant channels')
    p.add_argument('--methods',nargs='+',help='only run named layer-mode readouts; optimize after development')
    p.add_argument('--views',type=int,default=12)
    p.add_argument('--max-frames',type=int)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    E=Encoder(args.model)
    print('Official visual weights loaded:',len(E.w),flush=True)
    S,M=bank(args.bank,args.views)
    t=time.perf_counter();R=refs(E,S,M,ablate=args.ablate_last,selected=args.methods)
    print('refs',len(M),time.perf_counter()-t,flush=True)
    for k in args.splits:
        rows,imgs=frames(args.cache,k)
        with (args.out/(k+'.jsonl')).open('w')as f:
            for n,(w,img) in enumerate(zip(rows[:args.max_frames],imgs[:args.max_frames])):
                t=time.perf_counter()
                result=infer(E,R,M,img)
                f.write(json.dumps(dict(index=n,ms=round((time.perf_counter()-t)*1000,3),methods=result))+'\n')
                f.flush()
                if n%10==0:print(k,n,round((time.perf_counter()-t)*1000,1),flush=True)


if __name__=='__main__':main()

