"""Post-hoc readout and intervention for two visually checked rock mistakes, one per rendering condition.
Optional --occlusion checks a separate obstruction case, first confirmed extra only.
Input times are never used by the detector. No additional model edits. Uses the branch chosen before the rock test."""
import argparse,torch,cv2 as cv,json,numpy as np
from pathlib import Path
import transfer4 as probe
from detect4 import Detector
from match4 import read
def choose_cell(net,frame,prediction):
    feat=net.v(frame)[20]
    p,q=net.match(20,feat);b=prediction[2]
    x,y=np.meshgrid(np.arange(32)*8+4,np.arange(24)*8+4)
    win=net.ix[20].geom[q['ix'],0]==3
    valid=win&(x>=b[0])&(x<=b[2])&(y>=b[1])&(y<=b[3])
    assert valid.any()
    row,col=np.unravel_index(np.argmax(np.where(valid,q['m'],-np.inf)),valid.shape)
    return (int(x[row,col]),int(y[row,col]))
@torch.inference_mode()
def run():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path);p.add_argument('--occlusion',action='store_true')
    a=p.parse_args()
    net=Detector((10,20),verify=False,cache=a.cache,expected=Path('fingerprint20.json'))
    same_branch=read('transfer4.json')['diagnostic']['branch'];assert same_branch['type_code']==1
    before=probe.strength(net)
    fields=read('q4_fields.json');out={}
    keys=('7121_7419_2693',)if a.occlusion else ('4697_4910_111','7121_7419_125')
    for key in keys:
        now=cv.imread('frames/'+key+'.png');old=cv.imread('history/'+key+'_-30.png')
        pred=next(q for q in fields[key]['20']['confirmed']if q[0]==3)
        probe.XY=choose_cell(net,now,pred)
        values=dict(xy=probe.XY)
        for name,images in [('current',[now]),('pair',[old,now])]:
            f,events=probe.collect(net,images)
            values[name]={j:probe.projection(net,j,y,events)for j,y in f.items()}
            for j,x in values[name].items():
                r=x['singleton']
                print(key,name,probe.XY,j,x['positive_class'],round(x['margin'],4),x['component_cells'],x['hit'],round(r['net_late'],4),flush=True)
        project=net.v.m.blocks[same_branch['layer']-1].attn.proj
        handle=project.register_forward_hook(lambda mod,args,y:torch.zeros_like(y))
        try:y=net.v(now)[20]
        finally:handle.remove()
        values['ablation']=probe.readout(net,20,y)[0]
        values['branch_layer']=same_branch['layer']
        print('ablated',key,round(values['ablation']['margin'],4),values['ablation']['hit'],flush=True)
        out[key]=values
    assert probe.strength(net)==before
    Path('transfer_occlusion.json'if a.occlusion else'transfer_rocks.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run()
