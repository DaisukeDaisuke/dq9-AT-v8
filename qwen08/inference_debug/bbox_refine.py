"""Classify a model-proposed bounding box using measured ROM render references.
This does not scan from a labelled location. It is a companion to official or
Q4 direct bounding boxes, without fitting any weights. Diagnostic only.
"""
from pathlib import Path
import argparse,json,math,re
from collections import defaultdict
import cv2 as cv
import numpy as np
from frozen_retrieve import frames,match
cv.setNumThreads(1)


def boxes(text):
    # A box must be complete, even if the entire JSON message was truncated.
    pat=r'\{\s*"bbox_2d"\s*:\s*\[\s*(\d+(?:\s*,\s*\d+){3})\s*\]'
    out=[]
    for found in re.findall(pat,text):
        z=list(map(int,found.split(',')))
        if all(0<=x<=1000 for x in z) and z[0]<z[2] and z[1]<z[3]:
            out.append([z[0]*.256,z[1]*.192,z[2]*.256,z[3]*.192])
    return out


def features(a):
    a=a.astype('f')/255.
    b,g,r=a.transpose(2,0,1)
    y=(b+2*g+r)/4
    return np.stack([(b-g)/(y+.24),(r-g)/(y+.24),y],-1).copy()


def sprites(path):
    d=np.load(path,allow_pickle=False)
    out=[]
    for i,key in enumerate(d['views']):
        tile=d['bgra'][i]
        x,y,w,h=cv.boundingRect(tile[:,:,3].copy())
        rc=d['root'][i]
        out.append((int(key.split('_')[0]),tile[y:y+h,x:x+w],np.asarray(rc,'f')))
    return out


def scan(a,b,templates):
    x,y,u,v=b
    bw,bh=u-x,v-y
    x0=max(0,math.floor(x-bw*.58-6));x1=min(256,math.ceil(u+bw*.58+6))
    y0=max(0,math.floor(y-bh*.55-6));y1=min(192,math.ceil(v+bh*.36+4))
    if x1-x0<5 or y1-y0<5:return []
    field=features(a[y0:y1,x0:x1])
    # Constrain the displayed box center, not the root's truth label.
    mid=((x+u)/2,(y+v)/2)
    scores={}
    for sid,tile,root in templates:
        th,tw=tile.shape[:2]
        for ratio in (.45,.6,.8,1.0,1.25):
            f=min(ratio*bh/th,(bw*1.45+5)/tw)
            w,h=round(f*tw),round(f*th)
            if not (5<=w<=x1-x0 and 5<=h<=y1-y0):continue
            im=cv.resize(tile,(w,h),interpolation=cv.INTER_AREA)
            mask=np.sqrt(im[:,:,3].astype('f')/255.)
            if np.sum(mask*mask)<14:continue
            tem=features(im[:,:,:3])
            sq=[]
            for k in range(2):
                sq.append(cv.matchTemplate(field[:,:,k].copy(),tem[:,:,k].copy(),cv.TM_SQDIFF,mask=mask))
            f1=np.exp(-np.maximum(0.,sum(sq))/(np.sum(mask*mask)*.16+1.e-6))
            geom=cv.matchTemplate(field[:,:,2].copy(),tem[:,:,2].copy(),cv.TM_CCOEFF_NORMED,mask=mask)
            geom=np.nan_to_num(geom,nan=0.,posinf=0.,neginf=0.)
            yy,xx=np.indices(geom.shape)
            width=max(9.,bw*.33)
            height=max(9.,bh*.33)
            loc=(x0+xx+.5*w-mid[0])**2/width**2+(y0+yy+.5*h-mid[1])**2/height**2
            color_energy=np.average(tem[:,:,:2]**2,weights=np.repeat((mask*mask)[...,None],2,axis=2))
            weight=.5 if color_energy>=.02 else .25
            val=weight*f1+(1-weight)*geom-.095*loc-.042*(math.log(max(1.,bw)/w)**2+math.log(max(1.,bh)/h)**2)
            iy,ix=np.unravel_index(np.argmax(val),val.shape)
            s=float(val[iy,ix])
            if s>scores.get(sid,(-100,))[0]:
                scores[sid]=(s,[round(float(x0+ix+root[0]*w),3),round(float(y0+iy+root[1]*h),3)],[int(x0+ix),int(y0+iy),w,h])
    return [dict(species=sid,score=s,foot=foot,template_box=bb) for sid,(s,foot,bb) in sorted(scores.items(),key=lambda t:-t[1][0])]


def run(cache,source,bank,default):
    W={}
    sprites_=sprites(bank)
    res=[]
    for line in source.open():
        row=json.loads(line)
        if 'key'in row:
            key,n,*_=row['key'].split(':');n=int(n)
        else:
            key,n=default,int(row['index'])
        if key not in W:W[key]=frames(cache,key)
        ann,ims=W[key];w=ann[n]
        cols=[]
        for b in boxes(row['text']):
            s=scan(ims[n],b,sprites_)
            cols.append(dict(input_box=b,shortlist=s[:3]))
        pred=[x['shortlist'][0]for x in cols if x['shortlist']]
        c,p=match(w['targets'],pred,True)
        result=dict(clip=w['clip'],t=w['source_pts'],key=row.get('key'),index=n,c=c.tolist(),pair=p,targets=w['targets'],results=cols)
        print(key,n,result['t'],[s['shortlist'][:1]for s in cols],result['c'],flush=True)
        res.append(result)
    return res


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('bank',type=Path)
    p.add_argument('boxes',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--split',default='events')
    a=p.parse_args()
    q=run(a.cache,a.boxes,a.bank,a.split)
    print('Typed count (target frames only; same samples may be repeated)',np.sum([x['c']for x in q],axis=0))
    a.out.write_text(json.dumps(q,indent=1))

