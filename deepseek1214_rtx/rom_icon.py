"""Read two alert sprites from a user's own JPN ROM. Decode in memory; never write asset bytes."""
import hashlib,struct,mmap,os,json
from pathlib import Path
import numpy as np
def nitro_file(r,wanted):
    fnt,nf,fat,na=struct.unpack_from('<4I',r,0x40)
    assert 0<fnt<fnt+nf<=len(r)and 0<fat<fat+na<=len(r)
    index=0
    parts=wanted.split('/')
    for i,want in enumerate(parts):
        q=fnt+(index&4095)*8
        assert q+8<=fnt+nf
        pos,n,_=struct.unpack_from('<IHH',r,q);pos+=fnt
        while pos<fnt+nf and r[pos]:
            tag=r[pos];pos+=1;length=tag&127
            name=r[pos:pos+length];pos+=length
            if tag&128:
                sub=struct.unpack_from('<H',r,pos)[0];pos+=2
                if name==want.encode()and i+1<len(parts):
                    index=sub;break
            else:
                if name==want.encode()and i+1==len(parts):
                    assert 8*n+8<=na
                    a,b=struct.unpack_from('<II',r,fat+8*n)
                    assert 0<a<b<=len(r)
                    return r[a:b]
                n+=1
        else:raise KeyError(wanted)
    raise KeyError(wanted)
def decode(a):
    count,fmt=struct.unpack_from('<HH',a)
    assert count==2 and fmt==3
    p=4;frames=[]
    for _ in range(count):
        W,H,n,res=struct.unpack_from('<4H',a,p);p+=8
        assert (W,H,n,res)==(24,24,4,0)
        v=np.zeros((H,W),np.uint8);used=np.zeros((H,W),np.bool_)
        for _ in range(n):
            x,y,s,t=struct.unpack_from('<4H',a,p);p+=8
            assert max(s,t)<4
            w,h=8<<s,8<<t;assert x+w<=W and y+h<=H
            u=np.frombuffer(a,np.uint8,w*h//2,p);p+=w*h//2
            v[y:y+h,x:x+w]=np.stack((u&15,u>>4),-1).reshape(h,w)
            used[y:y+h,x:x+w]=True
        assert used.all();frames.append(v)
    size=struct.unpack_from('<I',a,p)[0];assert size==16
    palette=np.frombuffer(a,'<u2',size,p+4)
    bgr=np.stack([((palette>>q)&31)for q in (10,5,0)],-1)
    bgr=((bgr<<3)|(bgr>>2)).astype(np.uint8)
    return [(bgr[v],v!=0)for v in frames]
def icons():
    src=Path(os.environ['ROM'])
    with src.open('rb')as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as r:
        out={};info={}
        for name in ('fuki_in','fuki_hkn'):
            data=nitro_file(r,'data/ani/'+name+'.spr')
            info[name]=dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
            for i,asset in enumerate(decode(data)):out[name+str(i)]=asset
    return out,info
if __name__=='__main__':print(json.dumps(icons()[1],indent=1))
