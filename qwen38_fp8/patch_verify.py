"""Fast private replay from numerical detections only. No Qwen checkpoints or image files required."""
from evaluate import *
from compare_max import compare
def check():
    log=read('patch_local_result.json')
    rr=unique(full+sample)
    assert len(rr)==220 and not log['baseline_replay_differences']
    assert log['control']['original_unchanged'] and log['control']['changed']==['blocks.9.mlp.linear_fc2.weight']
    before=read('gate10.json')['native_and_icon']['predictions']
    after=read('patch_confirmed.json')
    for tag,data in [('original',before),('metrics',after)]:
        m=log[tag]['confirmed']
        a=m['all']
        assert summary(rr,data,'typed_point')==a['center']
        assert json.loads(json.dumps(summary(rr,data,'typed')))==a['iou']
        assert compare(full,data)==m['paired209']
        z=compare(rr,data,metal=True)
        assert [z[k]for k in ['tp','fp','fn']]==a['metal']
        print(tag, 'center',*[a['center'][k]for k in ('tp','fp','fn')],'iou',*[a['iou'][k]for k in ('tp','fp','fn')],'metal',a['metal'])
    for w in rr:
        k=wire(w)
        for mode in ('typed_point','typed'):
            def score(d):
                g=truth(w);p=d[k]['pred'];t=len(match(g,p,mode))
                return [t,len(p)-t,len(g)-t]
            if score(before)!=score(after):print('changed',mode,k,score(before),score(after))
    near=read('patch_neighbours.json');boxes=read('patch_new_truth.json')
    assert len(near['records'])==len(boxes)==22
    for key in ('base','copy'):
        for mode in ('typed','typed_point'):
            val=np.zeros(3,dtype=int)
            for r in near['records'].values():
                b=boxes[r['id']]
                if b is None:continue
                g=[[3,b]]if b else []
                p=[q for q in r[key]if q[0]==3]
                t=len(match(g,p,mode))
                val+=[t,len(p)-t,len(g)-t]
            assert val.tolist()==near['scores']['all_'+key+'_'+mode]
            print('neighbours',key,mode,val.tolist())
if __name__=='__main__':check()
