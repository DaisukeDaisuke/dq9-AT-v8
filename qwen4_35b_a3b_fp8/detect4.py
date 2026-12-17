"""Direct native Qwen4 visual prefix, patch retrieval, optional ROM-! competition and causal 0.5 s confirmation.
No text prompt, labels, map, prior detector or timestamp rules in Detector. Runs on 256x192 BGR fields."""
import argparse,time,hashlib,json,os
from pathlib import Path
import cv2 as cv,numpy as np,torch
from match4 import Index,Coverage,read,confirmed,desc,decode
from vision4 import Vision
from fetch_qwen4 import require,REV
from rom_icon import icons
def signature(ref):
    h=hashlib.sha256(REV.encode()+Path('ref.json').read_bytes())
    for k in ref:h.update(Path('refs/'+k+'.png').read_bytes())
    return h.hexdigest()
class Detector:
    @torch.inference_mode()
    def __init__(self,layers=(10,20),verify=True,device='cpu',cache=None,expected=None):
        self.v=Vision(layers,device=device,expected=expected)
        self.depths=self.v.layers;self.rule=Coverage();self.verify=verify
        self.ix={j:Index()for j in self.depths};self.bank={}
        meta=read('ref.json');sig=signature(meta)
        paths={j:Path(cache)/('gallery_%02d.npz'%j)for j in self.depths}if cache else {}
        if paths and all(p.exists()for p in paths.values()):
            for j,p in paths.items():
                with np.load(p,allow_pickle=False)as data:
                    require(str(data['sig'])==sig and int(data['depth'])==j,'wrong gallery or checkpoint')
                    self.ix[j].p=torch.from_numpy(data['p']);self.ix[j].n=torch.from_numpy(data['n'])
                    self.ix[j].geom=data['geom']
        else:
            start=time.monotonic()
            for i,(k,objs)in enumerate(meta.items(),1):
                feat=self.v(cv.imread('refs/'+k+'.png'))
                for j in self.depths:self.ix[j].append(feat[j],objs)
                if i==1 or i%20==0 or i==len(meta):print('ROM',i,round(time.monotonic()-start,2),flush=True)
            for j,ix in self.ix.items():
                ix.finalize()
                if paths:
                    p=paths[j];p.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
                    tmp=p.with_suffix('.writing.npz')
                    np.savez(tmp,p=ix.p.numpy(),n=ix.n.numpy(),geom=ix.geom,depth=j,sig=sig)
                    tmp.replace(p)
        if verify:self.add_icons(meta)
    def add_icons(self,meta):
        items=icons()[0];empty=[k for k,v in meta.items()if not v]
        require(len(empty)>=2,'two negative fields needed for icon control')
        bank={j:[]for j in self.depths}
        for n,bg in enumerate(empty[:2]):
            im=cv.imread('refs/'+bg+'.png');mask=np.zeros(im.shape[:2],np.bool_)
            for i,(b,m)in enumerate(items.values()):
                x=64+128*(i%2)+4*n-12;y=48+96*(i//2)+4*n-12
                im[y:y+24,x:x+24][m]=b[m]
                mask[y:y+24,x:x+24]=m
            active=mask.reshape(24,8,32,8).sum((1,3))>=20
            for j,z in self.v(im).items():bank[j].append(desc(z.half().float())[active])
        self.bank={j:torch.cat(v)for j,v in bank.items()}
    def match(self,j,z):
        raw=z.half().float();values=self.ix[j].similarity(raw)
        q=dict(zip(('s','n','m','ix'),values));pred=self.rule.apply(q)[2]
        return pred,q
    @torch.inference_mode()
    def run(self,current,history=None):
        out={};use=[]
        for j,z in self.v(current).items():
            p,q=self.match(j,z)
            out[j]={'raw':p}
            if not self.verify:continue
            sim=(desc(z.half().float())@self.bank[j].T).amax(-1).numpy()
            q['m'][sim>q['s']]=-1
            p=self.rule.apply(q)[2]
            out[j].update(icon=p,confirmed=p)
            if any(c==3 for c,v,b in p):use.append(j)
        if use:
            if history is None:raise ValueError('need a field from 0.5 s earlier for confirmation')
            old=history()if callable(history)else history
            feats=self.v(old,current)
            for j in use:
                video=self.match(j,feats[j])[0]
                out[j]['pair']=video
                out[j]['confirmed']=[a for a in out[j]['icon']if a[0]!=3 or confirmed(a[2],video)]
        return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layers',type=int,nargs='+',default=[10,20])
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--cache',type=Path)
    p.add_argument('--expected',type=Path)
    p.add_argument('--verify',action='store_true',help='also run the ! and two-time comparison')
    p.add_argument('--fields',type=Path,nargs='+')
    p.add_argument('--mkv',type=Path);p.add_argument('--ticks',type=int,nargs='+')
    p.add_argument('--out',type=Path,default=Path('predictions.json'))
    a=p.parse_args()
    if bool(a.fields)==bool(a.mkv and a.ticks):p.error('supply fields or a video and ticks')
    if a.fields and len(a.fields)!=(2 if a.verify else 1):p.error('supply CURRENT or --verify OLD CURRENT')
    if a.ticks and min(a.ticks)<(8 if a.verify else 0):p.error('missing input history')
    d=Detector(a.layers,a.verify,a.device,a.cache,a.expected);out={}
    if a.fields:
        images=[cv.imread(str(x))for x in a.fields]
        out[a.fields[-1].stem]=d.run(images[-1],images[0]if a.verify else None)
    else:
        for t in a.ticks:
            fields=list(decode(a.mkv,[t-7.5,t]if a.verify else [t]))
            out[fields[-1][0]]=d.run(fields[-1][1],fields[0][1]if a.verify else None)
    a.out.write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
