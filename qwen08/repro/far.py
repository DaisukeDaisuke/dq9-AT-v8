"""Blind full-screen requests at the far-flight event; no position or species input."""
from chat import *
if __name__=='__main__':
    k='events'
    meta,imgs=get(k)
    rows=[]
    with (out/'box_5_events_far.jsonl').open('w')as f:
        for idx in range(25,31):
            x=ask(imgs[idx],'box',5)
            f.write(json.dumps(dict(index=idx,**x),ensure_ascii=False)+'\n');f.flush()
            rows.append(x)
            print(idx,x['pred'],x['valid'],x['ms'],flush=True)
    print(stats([x['ms']for x in rows]))

