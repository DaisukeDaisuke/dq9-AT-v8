"""Independently decode the marked field frames from the user's private MKVs.
Usage: python repro/prepare.py /path/to/mkvs [--check-small]
The private cache omits the other screen and all preceding frames.
"""
from common import *
import argparse,shutil
def frame(cap,t):
    if not cap.set(cv2.CAP_PROP_POS_MSEC, max(0.,t*1000-42.)):
        raise RuntimeError('seek failed')
    for _ in range(20):
        if not cap.grab():raise RuntimeError('decode failed')
        pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000.
        if abs(pts-t)<.00075:
            ok,bgr=cap.retrieve()
            if not ok:raise RuntimeError('missing image')
            y,x=bgr.shape[:2]
            assert x*9==y*16 or x*3==y*8
            return cv2.resize(bgr[:round(x*3/8)],(512,192),interpolation=cv2.INTER_AREA)[:,256:].copy()
        if pts>t+.00075:break
    raise RuntimeError(('PTS mismatch',t,pts))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mkvs',type=Path)
    p.add_argument('--check-small',action='store_true')
    args=p.parse_args()
    recipes=recipe
    if not args.check_small:
        data.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(recipes/'evt-names.json',data/'evt-names.json')
    for k,idx in [('dev',[1,89]),('real',[3,20,47,67]),('events',[24,29,30,38,56]),('fresh',[0,21])]:
        meta=json.loads((recipes/f'{k}.json').read_text())
        rows=meta['windows']
        if not args.check_small:
            path=data/k
            path.mkdir(exist_ok=False)
            (path/'metadata.json').write_text(json.dumps(meta,indent=2))
            bank=np.lib.format.open_memmap(path/'stacked.npy','w+',dtype='uint8',shape=(len(rows),1,384,256,3))
        cap=None;clip=''
        try:
            for w in rows:
                i=w['index']
                if args.check_small and i not in idx:continue
                if clip!=w['clip']:
                    if cap:cap.release()
                    clip=w['clip']
                    cap=cv2.VideoCapture(str(args.mkvs/(clip+'.mkv')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
                    if not cap.isOpened():raise RuntimeError('cannot open '+clip)
                pix=frame(cap,w['source_pts'])
                h=hashlib.sha256(pix.tobytes()).hexdigest()
                if h!=w['sha256']:raise RuntimeError(('different field pixels',k,i,h,w['sha256']))
                if not args.check_small:bank[i,0,192:]=pix
                print(k,i,clip,w['source_pts'],h,flush=True)
        finally:
            if cap:cap.release()
        if not args.check_small:bank.flush()
if __name__=='__main__':main()

