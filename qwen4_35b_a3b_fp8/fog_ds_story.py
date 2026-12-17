"""Same-state renderer control on a *separate* DQ9 replay.
Use an existing trusted, local DeSmuME headless worker and your own ROM/state/movie.
No game/software files are edited. Disable only DISP3DCNT.EnableFog in a second
emulator process, and verify the compared game states and GPU register bits.
This cannot recover a savestate for an existing recording from its pixels.
"""
import argparse,base64,hashlib,json,struct,subprocess
from pathlib import Path
import numpy as np
import cv2 as cv

class Headless:
    def __init__(self,a):
        self.p=subprocess.Popen(['node',str(a.worker),'--assets',str(a.assets),'--rom',str(a.rom),
             '--state',str(a.state)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        h=json.loads(self.p.stdout.readline())
        if not h.get('ok'):raise RuntimeError(h)
        self.counter=0
    def ask(self,command,**args):
        self.counter+=1;i=self.counter
        self.p.stdin.write(json.dumps(dict(id=i,command=command,**args))+'\n');self.p.stdin.flush()
        for line in self.p.stdout:
            q=json.loads(line)
            if q.get('id')!=i:continue
            if not q.get('ok'):raise RuntimeError(q)
            return q['result']
        raise RuntimeError('worker exited during '+command)
    def mem(self,a,n):
        return bytes(self.ask('memory',address=a,cpu=9,length=n)['bytes'])
    def reg(self):
        return int.from_bytes(self.mem(0x04000060,2),'little')
    def fog_off(self):
        value=self.reg()
        self.ask('write-memory',cpu=9,address=0x04000060,size=1,value=value&0x7f)
        readback=self.reg()
        if readback!=(value&~0x80):raise RuntimeError(('only EnableFog may change',value,readback))
        return readback
    def bitmap(self):
        d=self.ask('capture-frame')
        x=d.get('pixels') or d.get('pixelsBase64')
        assert d['valid'] and x
        if isinstance(x,dict):x=x['data']
        raw=base64.b64decode(x)if isinstance(x,str)else bytes(x)
        return cv.cvtColor(np.frombuffer(raw,np.uint8).reshape(384,256,4),cv.COLOR_RGBA2BGR)
    def quit(self):
        try:self.ask('quit')
        except Exception:self.p.terminate()
        self.p.wait(timeout=40)

def read_side(e):
    def u32(b,i=0):return struct.unpack_from('<I',b,i)[0]
    h=e.mem(0x020f33e0,0x3e0)
    i=u32(h,0x3a4)
    player=e.mem(u32(h,4*i),0xc0)
    pmap=int.from_bytes(player[6:8],'little')
    coords=list(struct.unpack_from('<3i',player,0x44));yaw=u32(player,0x54)
    st=e.mem(0x020fdaac,4*0x314)
    base=next(k for k in range(0,len(st),0x314)if int.from_bytes(st[k:k+2],'little')==pmap)
    bank=st[base+2]&3
    out=[]
    for j in range(12):
        raw=u32(h,4*(0x70+12*bank+j))
        if not raw:continue
        z=e.mem(raw,0x16c)
        sid=int.from_bytes(z[2:4],'little')
        v=u32(z,0x6c)
        if 0<sid<8000 and not v&1:
            out.append([j,sid,v,*struct.unpack_from('<3i',z,0x44),u32(z,0x130),u32(z,0x54)])
    return dict(map=pmap,xyz=coords,yaw=yaw,wait=struct.unpack_from('<i',st,base+8)[0],
                rng=u32(e.mem(0x020eee90,4)),actors=out,
                scene_sig=hashlib.sha256(player+st+e.mem(0x04000358,8)+e.mem(0x04000360,32)).hexdigest())

def replay(a,side):
    run=Headless(a)
    try:
        rows=[s.rstrip().split('|')[2]for s in a.movie.open()if s.startswith('|0|')]
        key=('Right','Left','Down','Up','Start','Select','B','A','Y','X','L','R')
        old=None
        for i in range(a.prefix):
            mark=rows[a.start+i]
            if mark!=old:
                pad=[b for n,b in enumerate(key)if mark[n]not in '. ']
                u,v,t=(int(x)for x in mark[13:].split()[:3])
                run.ask('set-input',buttons=pad,**({'touch':[u,v]}if t else {}))
                old=mark
            assert run.ask('step',frames=1,render=False)['frames']==1
        origin=read_side(run)
        print('origin',side,origin['map'],origin['xyz'],origin['rng'],run.reg(),flush=True)
        before=origin;born=None;logic=0;last=None;records={}
        actions=[b for n,b in zip(a.actions,('','Up','Down')) for _ in range(n)]
        for i in range(1,max(a.frames)+1):
            k=actions[logic]if logic<len(actions)else ''
            if born is not None:k='Up'if 5<=i-born<=110 else ''
            if k!=last:
                run.ask('set-input',buttons=[k] if k else []);last=k
            pre=run.reg()
            if side==1:pre=run.fog_off()
            assert run.ask('step',frames=1,render=True)['frames']==1
            post=run.reg();cur=read_side(run)
            if cur['wait']!=before['wait']:logic+=1
            if cur['actors'] and born is None:born=i
            if i in a.frames:
                pix=run.bitmap();out=a.out/('%03d_%d.png'%(i,side));assert cv.imwrite(str(out),pix)
                print('SNAP',side,i,pre,post,cur['map'],cur['actors'],flush=True)
                records[i]=dict(pre=pre,post=post,state=cur)
            before=cur
        return origin,records
    finally:run.quit()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('worker','assets','rom','movie','state','out'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--start',type=int,required=True);p.add_argument('--prefix',type=int,required=True)
    p.add_argument('--frames',type=int,nargs='+',required=True);p.add_argument('--actions',type=int,nargs=3,required=True)
    a=p.parse_args();a.out.mkdir(mode=0o700,exist_ok=False)
    rom_sha=hashlib.sha256(a.rom.read_bytes()).hexdigest()
    orig,base=replay(a,0);trial,counter=replay(a,1)
    assert orig==trial
    report={}
    for i in a.frames:
        x,y=base[i],counter[i]
        left,right=[cv.imread(str(a.out/('%03d_%d.png'%(i,j))))for j in (0,1)]
        d=np.abs(left.astype(np.int16)-right.astype(np.int16))
        report[i]=dict(pre=[x['pre'],y['pre']],post=[x['post'],y['post']],
            same_state=x['state']==y['state'],only_fog_before=x['pre']==(y['pre']|128),
            only_fog_after=x['post']==(y['post']|128),diff_pixels=int(np.any(d>0,axis=2).sum()),
            rgb_mae=float(d.mean()),bottom_diff_pixels=int(np.any(d[192:]>0,axis=2).sum()),max_diff=int(d.max()))
        print(i,report[i],flush=True)
    (a.out/'private.json').write_text(json.dumps(dict(rom_hash=rom_sha,state_sha=hashlib.sha256(a.state.read_bytes()).hexdigest(),frames=report,base=base,counter=counter),indent=1))
    (a.out/'metrics.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':main()

