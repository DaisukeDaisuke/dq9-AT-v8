"""Compute an entire fixed-field evaluation; no label data consulted. Also run the separate adjacent frames if available."""
from detect4 import *
from match4 import plan
def previous_field(k,current):
    p=Path('history')/(k+'_-30.png')
    if p.is_file():
        im=cv.imread(str(p))
        require(im is not None and im.shape==current.shape,'old frame')
        return im
    clip,n=k.rsplit('_',1);tick=int(n)
    require(tick>=8,'less than half a second of history')
    src=Path(os.environ['MKVS'])/(clip+'.mkv')
    (_,old),(_,now)=decode(src,[tick-7.5,tick])
    require(np.array_equal(current,now),'current image does not match source')
    p.parent.mkdir(exist_ok=True)
    require(cv.imwrite(str(p),old),'history write')
    return old
def save(p,d):
    f=p.with_suffix('.writing')
    f.write_text(json.dumps(d,separators=(',',':')));f.replace(p)
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--expected',type=Path)
    p.add_argument('--raw-only',action='store_true')
    p.add_argument('--neighbours',action='store_true')
    p.add_argument('--layers',type=int,nargs='+',default=[10,20])
    args=p.parse_args();verify=not args.raw_only
    d=Detector(args.layers,verify,args.device,args.cache,args.expected)
    out={};clock=[];h={}
    for j,ix in d.ix.items():
        require(ix.p.shape==(2957,1152) and ix.n.shape==(9216,1152),'wrong reference gallery')
    names=plan();require(len(names)==226,'unexpected field count')
    s=time.monotonic()
    # Previously checked baseline cases first for a reproducibility check. Order does not affect predictions.
    keys=list(dict.fromkeys([k.name.removesuffix('_-30.png')for k in sorted(Path('history').glob('*_-30.png'))]+names))
    require(set(keys)==set(names),'old history refers to a different run')
    for i,k in enumerate(keys,1):
        now=cv.imread('frames/'+k+'.png')
        a=time.monotonic();out[k]=d.run(now,lambda:previous_field(k,now));clock.append(time.monotonic()-a)
        if any('pair'in v for v in out[k].values()):h[k]=hashlib.sha256(previous_field(k,now).tobytes()).hexdigest()
        if i<=14 or i%10==0 or i==len(keys):
            save(Path('q4_fields.json'),out)
            print('FIELD',i,k,round(time.monotonic()-s,2),'history',len(h),[sum(c==3 for c,v,b in out[k][j]['raw'])for j in d.depths],flush=True)
    stats=dict(timings_s=clock,history_hash=h,total_seconds=time.monotonic()-s)
    save(Path('q4_run.json'),stats)
    if args.neighbours:
        extra={}
        for r in read('patch_new/schedule.json'):
            prefix='patch_new/%02d_'%r['index']
            old,cur=[cv.imread(prefix+which+'.png')for which in ('old','now')]
            require(hashlib.sha256(old.tobytes()+cur.tobytes()).hexdigest()==r['hash'],'changed neighbour input')
            extra[r['key']]=d.run(cur,old)
        save(Path('q4_neighbours.json'),extra)
        print('NEIGHBOURS',len(extra),flush=True)
if __name__=='__main__':run()
