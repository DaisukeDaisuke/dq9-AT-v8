"""Experimental causal confirmation. No labels or evaluation files are imported. The previous frame is 0.5 s old.
Output boxes and all non-confirmed scores come only from the current image, never the temporal blend."""
from gallery10 import Tower,index,Coverage,predict,desc,torch
from tower import raster
from rom_icon import icons
from detect import decode
from pathlib import Path
import numpy as np,cv2 as cv,json,argparse
cv.setNumThreads(1)
def icon_bank(t,items):
    empty=[k for k,v in json.loads(Path('ref.json').read_text()).items()if not v]
    tensors=[]
    for n,bg in enumerate(empty[:2]):
        im=cv.imread('refs/'+bg+'.png');mask=np.zeros(im.shape[:2],np.bool_)
        for i,(b,m)in enumerate(items.values()):
            x=64+128*(i%2)+4*n-12;y=48+96*(i//2)+4*n-12
            im[y:y+24,x:x+24][m]=b[m]
            mask[y:y+24,x:x+24]=m
        active=mask.reshape(24,8,32,8).sum((1,3))>=20
        f=desc(t([im])[10][0].half().float())
        tensors.append(f[active])
    return torch.cat(tensors)
def exempt(im,pred,templates):
    if not pred:return pred
    covered=np.zeros(im.shape[:2],np.bool_)
    for b,m in templates.values():
        res=cv.matchTemplate(im,b,cv.TM_CCOEFF_NORMED,mask=m.astype('uint8'))
        for y,x in zip(*np.where(np.isfinite(res)&(res>=.8)&(res<=1.0001))):
            covered[y:y+24,x:x+24]|=m
    out=[]
    for p in pred:
        l,u,rgt,bot=p[2];x,y=int((l+rgt)/2),int((u+bot)/2)
        if not covered[y,x]:out.append(p)
    return out
def confirmed(box,pred,sid=3):
    x=(box[0]+box[2])/2;y=(box[1]+box[3])/2
    return any(c==sid and a<=x<=b and t<=y<=u for c,v,(a,t,b,u)in pred)
class Confirm:
    @torch.inference_mode()
    def __init__(self,alerts='vectors',device='cpu'):
        self.t=Tower(10,device=device);self.ix=index(self.t);self.rule=Coverage();self.alerts=alerts
        assert alerts in ('pixels','vectors','off')
        if alerts!='off':self.icons=icons()[0]
        if alerts=='vectors':self.bank=icon_bank(self.t,self.icons)
    @torch.inference_mode()
    def pair(self,old,current):
        t=self.t
        pix,grid=t.prep([old,current])
        a=pix.view(2,768,3,2,16,16)
        assert torch.equal(a[:,:,:,0],a[:,:,:,1])
        pair=a[:,:,:,0].permute(1,2,0,3,4).reshape(768,-1)
        z=t.model(pair,grid_thw=grid[:1]).last_hidden_state
        return predict(self.ix,self.rule,raster(z)[0].cpu())[0]
    @torch.inference_mode()
    def run(self,old,current):
        for im in (old,current):
            if im is None or im.shape!=(192,256,3)or im.dtype!=np.uint8:raise ValueError('two BGR fields of 256x192 required')
        z=self.t([current])[10][0]
        p,q=predict(self.ix,self.rule,z.cpu())
        if self.alerts=='pixels':p=exempt(current,p,self.icons)
        if self.alerts=='vectors':
            score=(desc(z.half().float())@self.bank.T).amax(-1).cpu().numpy()
            q['m'][score>q['s']]=-1
            p=self.rule.apply(q)[2]
        if not any(c==3 for c,v,b in p):return p
        video=self.pair(old,current)
        return [a for a in p if a[0]!=3 or confirmed(a[2],video)]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields',type=Path,nargs=2,metavar=('OLD','CURRENT'))
    p.add_argument('--mkv',type=Path);p.add_argument('--ticks',type=int,nargs='+')
    p.add_argument('--out',type=Path,default=Path('confirmed.json'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--alerts',choices=('vectors','pixels','off'),default='vectors')
    a=p.parse_args()
    if bool(a.fields)==bool(a.mkv and a.ticks):p.error('supply two fields, or a MKV file and ticks')
    if a.ticks and min(a.ticks)<8:p.error('at least 0.5 s of history is needed')
    d=Confirm(a.alerts,a.device);out={}
    if a.fields:
        out[a.fields[1].stem]=dict(pred=d.run(*(cv.imread(str(v))for v in a.fields)))
    else:
        for t in a.ticks:
            (_,old),(key,now)=decode(a.mkv,[t-7.5,t])
            out[key]=dict(pred=d.run(old,now))
    a.out.write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
