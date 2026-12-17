"""Full-field, zero fitting. Infer directly on one or more unlabeled 256x192 BGR fields or private MKV ticks.
No access to GT, timestamp, map, context, expected type, number of monsters, existing detectors, or language tokens in predict()."""
from pathlib import Path
import json,argparse,os,cv2 as cv,numpy as np,time,torch
from tower import Tower
from retrieval import Matcher
from footprint import Coverage
cv.setNumThreads(1)
class Detector:
    def __init__(self,device='cpu',bf16=False,stop='12'):
        self.depth=10 if stop=="10a" else int(stop)
        self.v=Tower(self.depth,attention_only=(stop=="10a"),device=device,precision=torch.bfloat16 if bf16 else torch.float32)
        self.m=Matcher(level=stop)
        if device!='cpu':
            self.m.p=self.m.p.to(device)
            self.m.n=self.m.n.to(device)
        self.rule=Coverage()
    @torch.inference_mode()
    def predict(self,bgr):
        if bgr.shape!=(192,256,3) or bgr.dtype!=np.uint8:raise ValueError('256 x 192 BGR uint8 input needed')
        x=self.v([bgr])[self.depth][0].half().float()
        raw=self.m.similarity(x)
        values=dict(zip(['s','n','m','ix'],raw))
        _,_,pred,e=self.rule.apply(values)
        return pred
def decode(mkv,ticks):
    v=cv.VideoCapture(str(mkv));assert v.isOpened()
    for tick in ticks:
        assert v.set(cv.CAP_PROP_POS_MSEC,max(tick-6,0)*1000/15)
        while v.grab():
            t=v.get(cv.CAP_PROP_POS_MSEC)/1000
            if t+.00075<tick/15:continue
            assert abs(t-tick/15)<.00075
            ok,im=v.retrieve();assert ok and im.shape==(1080,1920,3)
            yield mkv.stem+'_'+str(tick),cv.resize(im[:720],(512,192),interpolation=cv.INTER_AREA)[:,256:].copy()
            break
        else:raise EOFError(tick)
    v.release()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields',nargs='+',type=Path)
    p.add_argument('--mkv',type=Path)
    p.add_argument('--ticks',nargs='+',type=int)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--stop',choices=['9','10a','10','12'],default='12')
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--out',default='live.json',type=Path)
    a=p.parse_args()
    if bool(a.fields)==bool(a.mkv and a.ticks):p.error('pass fields OR an MKV and ticks')
    it=((k.stem,cv.imread(str(k)))for k in a.fields)if a.fields else decode(a.mkv,a.ticks)
    model=Detector(device=a.device,bf16=a.bf16,stop=a.stop)
    rows={}
    for name,im in it:
        t=time.perf_counter()
        pred=model.predict(im)
        ms=(time.perf_counter()-t)*1000
        rows[name]=dict(pred=pred,ms=ms)
        print(name,pred,'ms',round(ms,2),flush=True)
    a.out.write_text(json.dumps(rows,indent=1))
if __name__=='__main__':main()
