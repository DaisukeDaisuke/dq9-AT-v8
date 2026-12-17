"""Recover exact masked ROM body locations in their original ROM raster; no screenshot from the MKV is in the reference set."""
import os,cv2 as cv,hashlib,json,collections
import numpy as np
from pathlib import Path
cv.setNumThreads(1)
bank=Path(os.environ['ROMBANK'])
root=Path(os.environ['CORPUS'])
twin=Path(os.environ['TWIN'])
def reference_frames():
    b=np.load(bank)
    assert hashlib.sha256(bank.read_bytes()).hexdigest()=='4df7608e6667b9bc17c7f863aa2ca5f71a8e43bdba888a9d1ec338f294b834c2'
    refs=b['bgra'];ids=collections.defaultdict(lambda:collections.defaultdict(list))
    for idx,n in enumerate(b['views']):
        k,_,scene,fr=n.split('_');assert scene.startswith('train-')
        ids[scene][int(fr)].append((idx,int(k)))
    for scene,frames in sorted(ids.items()):
        cap=cv.VideoCapture(str(root/scene/'footage.avi'));assert cap.isOpened()
        for i in range(4,max(frames)+1,4):
            assert cap.grab()
            if i not in frames:continue
            im=cap.retrieve()[1][192:]
            targets=[]
            for idx,k in frames[i]:
                spr=refs[idx];y,x=np.where(spr[:,:,3]>0);h,w=int(y.max())+1,int(x.max())+1
                _,_,(u,v),_=cv.minMaxLoc(cv.matchTemplate(im,spr[:h,:w,:3],cv.TM_SQDIFF))
                if not np.array_equal(im[v:v+h,u:u+w],spr[:h,:w,:3]):raise ValueError((scene,i,idx))
                mask=np.zeros((192,256),np.uint8);mask[v+y,u+x]=1
                targets.append(dict(idx=idx,sid=k,box=[u,v,u+w,v+h],mask=mask.reshape(24,8,32,8).sum((1,3)).tolist()))
            yield f'{scene}@{i}',im,targets
        cap.release()
def negative_frames():
    for folder in sorted(twin.glob('train-*')):
        cap=cv.VideoCapture(str(folder/'hidden.avi'));assert cap.isOpened()
        rows=[json.loads(q)for q in (folder/'oracle.jsonl').read_text().splitlines()]
        n=int(cap.get(cv.CAP_PROP_FRAME_COUNT));assert n>40
        for t in (n//3,2*n//3):
            assert cap.set(cv.CAP_PROP_POS_FRAMES,t)
            ok,im=cap.read();assert ok and im.shape==(192,256,3)
            assert rows[(t+1)*4].get('logic_agrees')
            yield f'hidden-{folder.name}@{(t+1)*4}',im,[]
        cap.release()
def main():
    folder=Path('refs');folder.mkdir(exist_ok=True)
    cards={}
    for fn in (reference_frames,negative_frames):
        for name,im,targets in fn():
            assert cv.imwrite(str(folder/(name+'.png')),im)
            cards[name]=targets
    print(len(cards),'ROM frames,',sum(len(g)for g in cards.values()),'exemplars,',sum(not g for g in cards.values()),'hidden frames')
    Path('ref.json').write_text(json.dumps(cards))
if __name__=='__main__':main()
