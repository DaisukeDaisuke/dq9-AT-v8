"""Controlled full-screen zero-shot: constrain syntax, not location. Coordinates normalized 0..1000."""
from chat import *
url=url.replace("18689","18690")
grammar = r'''root ::= "[" (pair ("," pair)?)? "]"
pair ::= "[" num "," num "]"
num ::= "1000" | "0" | [1-9] [0-9]? [0-9]?
'''
def query(im):
    t=time.perf_counter()
    raw=base64.b64encode(cv2.imencode('.png',im)[1]).decode('ascii')
    parts=[dict(type='image_url',image_url={'url':'data:image/png;base64,'+raw}),dict(type='text',text='Point at the feet of all visible enemy monsters. Exclude humans, party members, icons and scenery. Output [[x,y],...] in 0-1000 coordinates. No enemies: [].')]
    obj=dict(model='dq',messages=[dict(role='user',content=parts)],temperature=0,max_tokens=32,seed=87,stream=False,cache_prompt=False,chat_template_kwargs={'enable_thinking':False},grammar=grammar)
    req=Request(url,data=json.dumps(obj).encode(),headers={'Content-Type':'application/json'})
    try:
        with opener.open(req,timeout=90)as resp:x=json.load(resp)
    except urllib.error.HTTPError as e:
        print(e.read().decode()); raise
    ch=x['choices'][0]
    text=ch['message'].get('content','')
    p,v=decode(text,'point')
    return dict(text=text,valid=v,pred=p,stop=ch['finish_reason'],usage=x['usage'],timings=x.get('timings',{}),ms=round((time.perf_counter()-t)*1e3,2))
if __name__=='__main__':
    for k in sys.argv[1:]:
        windows,imgs=get(k)
        imgs=imgs[:30]
        target=out/f'compact_{k}.jsonl'
        rows=[]
        with target.open('w')as f:
            for idx,im in enumerate(imgs):
                x=query(im)
                f.write(json.dumps(dict(index=idx,**x),ensure_ascii=False)+'\n');f.flush()
                rows.append(x)
                if idx<8 or idx%20==0:print(k,idx,x['text'][:140],x['ms'],x['usage']['prompt_tokens'],flush=True)
        print(k,Counter((x['valid'],x['stop'])for x in rows),stats([x['ms']for x in rows]),flush=True)
        print('Run summarize.py out for grade',flush=True)

