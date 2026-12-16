from common import *
import base64,urllib.request,sys,re
from urllib.request import build_opener,ProxyHandler,Request
opener=build_opener(ProxyHandler({}))
url='http://127.0.0.1:18689/v1/chat/completions'
prompt={
'box':'Detect all enemy monsters in this Dragon Quest IX field screenshot. Ignore the human player and their human party, shadows, icons and scenery. Output a JSON list of bounding boxes in normalized coordinates from 0 to 1000, format: [{"bbox_2d":[x1,y1,x2,y2],"label":"monster"}]. If there are none, output []. No other text.',
'point':'Where are the enemy creatures in this video game? Do not include the player or the human party in the middle. Point at the feet of each monster. Use normalized coordinates (x,y) from 0 to 1000. Return only a JSON list of [x,y] pairs. If none, return [].',
'cn':'图中是勇者斗恶龙9的游戏画面。找出所有怪物，忽略主角和队友，不要把人类、树木、建筑和图标当成怪物。返回怪物的边界框，坐标按0到1000归一化，只输出JSON数组，如[{"bbox_2d":[x1,y1,x2,y2],"label":"怪物"}]。没有怪物就返回[]。'
}
def decode(text,mode):
    raw=re.sub(r'^\x60\x60\x60(?:json)?|\x60\x60\x60$','',text.strip()).strip()
    try:
        x=json.loads(raw)
        res=[]
        if not isinstance(x,list):raise ValueError
        for a in x:
            z=a.get('bbox_2d') if isinstance(a,dict) else a
            if not (len(z) in (2,4) and all(isinstance(n,(float,int)) and 0<=n<=1000 for n in z)): raise ValueError
            if len(z)==2:u,v=z
            else:u=(z[0]+z[2])/2;v=z[3]
            res.append([round(u*.256,3),round(v*.192,3)])
        return res,True
    except (ValueError,TypeError,IndexError):return [],False
def ask(im,mode,scale=1):
    t=time.perf_counter()
    if scale!=1:im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    raw=base64.b64encode(cv2.imencode('.png',im)[1]).decode('ascii')
    parts=[dict(type='image_url',image_url={'url':'data:image/png;base64,'+raw}),dict(type='text',text=prompt[mode])]
    obj=dict(model='dq',messages=[dict(role='user',content=parts)],temperature=0,max_tokens=96,seed=87,stream=False,cache_prompt=False,chat_template_kwargs={'enable_thinking':False})
    req=Request(url,data=json.dumps(obj).encode(),headers={'Content-Type':'application/json'})
    try:
        with opener.open(req,timeout=90)as resp:x=json.load(resp)
    except urllib.error.HTTPError as e:
        print(e.read().decode()); raise
    ch=x['choices'][0]
    text=ch['message'].get('content','')
    p,v=decode(text,mode)
    return dict(text=text,valid=v,pred=p,stop=ch['finish_reason'],usage=x['usage'],timings=x.get('timings',{}),ms=round((time.perf_counter()-t)*1e3,2))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        mode,scale,k,n=arg.split(':')
        windows,imgs=get(k)
        n=int(n)or len(imgs)
        target=out/f'{mode}_{scale}_{k}_{n}.jsonl'
        rows=[]
        with target.open('w')as f:
            for idx,im in enumerate(imgs[:n]):
                x=ask(im,mode,int(scale))
                f.write(json.dumps(dict(index=idx,**x),ensure_ascii=False)+'\n');f.flush()
                rows.append(x)
                if idx<12 or idx%20==0:print(arg,idx,x['text'][:140],x['ms'],x['usage']['prompt_tokens'],flush=True)
        print(arg,Counter((x['valid'],x['stop'])for x in rows),stats([x['ms']for x in rows]),flush=True)
        if n==len(imgs):print(report(k,[x['pred']for x in rows]),flush=True)

