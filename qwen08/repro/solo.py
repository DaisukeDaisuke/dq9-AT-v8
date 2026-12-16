"""Resident single-image test after one discarded warm-up (skip competing runs)."""
from chat import *
if __name__=='__main__':
    ask(get('dev')[1][0],'box',1)
    with (out/'single_timing.json').open('w')as f:
        vals=[]
        for k,i in [('dev',1),('events',29)]:
            img=get(k)[1][i]
            for scale in (1,5):
                x=ask(img,'box',scale)
                vals.append(dict(k=k,i=i,scale=scale,**x))
                print(k,i,scale,x['ms'],x['pred'],flush=True)
        json.dump(vals,f,indent=1)

    with (out/'box_5_events_metal.jsonl').open('w')as f:
        for i in (35,43,44):
            x=ask(get('events')[1][i],'box',5)
            f.write(json.dumps(dict(index=i,**x),ensure_ascii=False)+'\n');f.flush()
            print(i,x['ms'],x['pred'],flush=True)

