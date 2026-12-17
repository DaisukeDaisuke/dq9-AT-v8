"""Compare direct MKV decoding against saved full-field results. Optional resident-device timing; no tracking or expected IDs are input."""
from detect import *
from argparse import ArgumentParser
def run():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--stop',choices=['9','10a','10','12'],default='12')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--bf16',action='store_true')
    p.add_argument('--reps',type=int,default=1)
    p.add_argument('--out',type=Path,default=Path('smoke_result.json'))
    args=p.parse_args();assert args.reps>0
    mkv=Path(os.environ['MKVS'])/'4697_4910.mkv'
    frames=list(decode(mkv,[1043,233,105,111,608,1013]))
    v=Detector(device=args.device,bf16=args.bf16,stop=args.stop)
    def sync():
        if args.device=='cuda':torch.cuda.synchronize()
    v.predict(frames[0][1]);sync()
    records=[]
    for _ in range(args.reps):
        for k,x in frames:
            sync();t=time.perf_counter()
            y=v.predict(x);sync();dt=(time.perf_counter()-t)*1000
            records.append(dict(key=k,pred=y,ms=dt))
            print(k,round(dt,3),flush=True)
    tag='attention10'if args.stop=='10a'else 'prefix'+args.stop
    old=json.loads(Path(tag+'_footprint.json').read_text())
    def boxes(rows):return [(c,b)for c,conf,b in rows]
    diff=[r['key']for r in records if boxes(r['pred'])!=boxes(old[r['key']]['pred'])]
    ms=[r['ms']for r in records]
    out=dict(stop=args.stop,device=torch.cuda.get_device_name(0)if args.device=='cuda'else args.device,
        precision='bf16'if args.bf16 else 'float32',torch_threads=torch.get_num_threads(),torch=torch.__version__,
        model_ready_input_in_ram=True,frames=len(frames),warmup=1,repetitions=args.reps,records=records,
        median_ms=float(np.median(ms)),range_ms=[min(ms),max(ms)],different_ids_or_boxes=diff)
    args.out.write_text(json.dumps(out,indent=1))
    print('resident median ms',out['median_ms'],'differences vs stored',diff)
if __name__=='__main__':run()
