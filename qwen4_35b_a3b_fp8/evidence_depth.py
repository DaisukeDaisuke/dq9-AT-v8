"""Private review PDF. Inputs are evaluation annotations and user-owned footage.
The local renders, crops, masks, annotations and CSV are never staged publicly.
The published source contains no frame bytes, no annotation values or access links.
"""
import argparse,csv,json,os
from pathlib import Path
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont

def read(p):return json.loads(Path(p).read_bytes())
def context(rows):
    # Seek forward/back in the source only to show the observer. These are not model inputs.
    import numpy as np
    import cv2 as cv
    from match4 import decode
    dst=Path('depth_context')
    dst.mkdir(mode=0o700,exist_ok=True)
    for k,r in {r['key']:r for r in rows}.items():
        src=[dst/(k+'_%+d.png'%j)for j in (-3,3)]
        now=Path('frames')/(k+'.png')
        if all(x.exists()for x in src):continue
        clip=Path(os.environ['MKVS'])/(r['clip']+'.mkv')
        t=r['tick']
        (_,a),(_,b),(_,c)=decode(clip,[t-3,t,t+3])
        assert np.array_equal(cv.imread(str(now)),b),('current frame differs',k)
        for f,x in zip(src,(a,c)):
            assert cv.imwrite(str(f),x)
    return dst

def ref_crops():
    bank={};pick={}
    for k,v in read('ref.json').items():
        for r in v:
            sid=r['sid'];a,b,c,d=r['box']
            # Choose a non-clipped reference pose by visible area only, independently of query features.
            if a<2 or b<2 or c>254 or d>190:continue
            area=(c-a)*(d-b)
            if sid not in pick or area>pick[sid][0]:pick[sid]=(area,k,r['box'])
    for sid,(_,k,b) in pick.items():
        u=max(0,int(b[0])-2);t=max(0,int(b[1])-2);v=min(256,int(b[2])+3);w=min(192,int(b[3])+3)
        with Image.open('refs/'+k+'.png') as im:
            bank[sid]=ImageReader(im.crop((u,t,v,w)).convert('RGB'))
    return bank

def names_from(path):
    if not path:return {}
    with Path(path).open(encoding='utf-8-sig',newline='')as f:
        return {int(r['ID'],16):r['Japanese'] for r in csv.DictReader(f)}

PAPER=(1120,1120)
def describe(which,rr):
    d=[f'第{tag.split("/")[1]}層' for tag,w in rr.items() if tag.startswith(which+'/') and w['confirmed']]
    f=[f'第{tag.split("/")[1]}層' for tag,w in rr.items() if tag.startswith(which+'/') and not w['confirmed']]
    return '一致: '+('、'.join(d)or 'なし')+'  /  見逃し候補: '+('、'.join(f)or 'なし')

def stage(k,v):
    if v['confirmed']:return None
    if not v['raw']:return 0
    if not v['icon']:return 1
    return 2

def export(rows,dst,path,names):
    pdfmetrics.registerFont(UnicodeCIDFont('HeiseiKakuGo-W5'))
    c=Canvas(str(path),pagesize=PAPER,pageCompression=1)
    c.setTitle('DQ9 : tentative monster misses by model and depth / private')
    c.setSubject('Manual review pending, original excerpts kept private')
    book=ref_crops()
    navy='#182D42';moss='#176657';grey='#587082';red='#DF364B';white='#FAFCFD'
    def txt(x,y,s,size=12,col=navy,font='HeiseiKakuGo-W5'):
        c.setFillColor(HexColor(col));c.setFont(font,size);c.drawString(x,y,s)
    def rect(x,y,w,h,box,ink=red,width=1.7):
        a,b,d,e=box;x0=x+a*w/256;y0=y+h-e*h/192
        for col,floatw in (('#101920',width+1.3),(ink,width)):
            c.setStrokeColor(HexColor(col));c.setLineWidth(floatw)
            c.rect(x0,y0,(d-a)*w/256,(e-b)*h/192,fill=0,stroke=1)
    def panel(path,x,y,w=250,h=187.5):
        c.drawImage(str(path),x,y,width=w,height=h)
    metal=sum(v['sid']==3 for v in rows)
    groups=[(k,subset) for k,subset in [('メタルスライムの見逃し候補',rows[:metal]),('付録：その他の敵の見逃し候補',rows[metal:])] if subset]
    total=sum((len(s)+2)//3 for k,s in groups)
    page=0
    for title,subset in groups:
        for off in range(0,len(subset),3):
            page+=1
            c.setFillColor(HexColor(white));c.rect(0,0,*PAPER,fill=1,stroke=0)
            txt(32,1090,'DQ9  /  VISUAL LAYER REVIEW  /  PRIVATE',12,moss,'Helvetica-Bold')
            txt(1018,1090,f'{page} / {total}',13,moss,'Helvetica-Bold')
            txt(32,1055,title,23)
            c.bookmarkPage('page_'+str(page))
            if off==0:c.addOutlineEntry(title,'page_'+str(page),0)
            txt(32,1029,'枠は確認前。「種の確認済」以外は種も仮。ケース番号で「敵ではない」「別の種」「枠の位置違い」を直せます。')
            txt(32,1009,'今の絵（無印）と赤枠を見比べてください。前後コマとROMの見本は目視用。未来の画像は推論に入力していません。')
            for a,r in enumerate(subset[off:off+3]):
                top=982-a*313
                species=names.get(r['sid'],'敵ID '+str(r['sid']))
                role='近傍の補足：220に含めない' if r.get('adjacent') else ('候補層を決めた側の録画' if r['window'] else '候補層を決めてから採点した録画')
                b=r['box']
                txt(32,top,f"#{r['case']:02d}  /  {r['clip']}.mkv   {r['tick']/15:.3f} 秒 (tick {r['tick']})",17)
                status=' / 種の確認済・枠は仮' if r.get('owner_species') else ''
                txt(32,top-22,f"{species}（ID {r['sid']}）  枠 [{', '.join(str(q)for q in b)}]  /  {role}{status}",12)
                xa=(32,298,564,830);y=top-230
                for x,title0 in zip(xa,('0.200秒前','当該フレーム / 無印','同じ当該フレーム / 仮の枠','0.200秒後')):
                    txt(x,y+191,title0,11,grey)
                raw=Path('frames')/(r['key']+'.png')
                for x,f in zip(xa,(dst/(r['key']+'_-3.png'),raw,raw,dst/(r['key']+'_+3.png'))):panel(f,x,y)
                rect(xa[2],y,250,187.5,b)
                if r.get('original_box') and r['original_box']!=b:rect(xa[2],y,250,187.5,r['original_box'],'#FFBC41',1.4)
                rr=r['runs']
                txt(32,y-16,'Qwen4     '+describe('4',rr),12)
                txt(32,y-33,'Qwen3.8  '+describe('3.8',rr),12)
                z=[[k for k,v in rr.items()if stage(k,v)==j and not k.endswith('+支持')]for j in range(3)]
                stuck='  /  '.join(k+': '+('、'.join(v))for k,v in zip(('単画像から不一致','！競合後に不一致','過去確認後に不一致'),z) if v)
                txt(32,y-50,r.get('note',stuck),10,grey)
                if r['sid'] in book:
                    box=book[r['sid']]
                    c.drawImage(box,1017,y-55,width=57,height=50,preserveAspectRatio=True,anchor='c')
                    txt(878,y-32,'同種のROM見本 →',11,moss)
                note='種の根拠：既存の全画面目視ラベルとROM絵の照合。予測は正解の根拠に使わない。本人確認は未済。'
                if r.get('owner_species'):note='種の根拠：先行PDFを本人が目視でメタルスライムと確認。枠の厳密な座標は未確認。'
                if r.get('original_box') not in (None,b):note='橙枠は初回ラベル、赤枠は位置の再確認案。両方とも未確定。'
                txt(32,y-67,note,10)
            txt(32,19,'採点条件：種一致＋予測枠中心が仮の正解枠内＋1対1対応。AはAttention直後。赤枠は予測ではありません。',10,grey)
            c.showPage()
    c.save()
    print('PDF',page,'pages',len(rows),'cases',metal,'metal',flush=True)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--misses',default='depth_miss_review.json',type=Path)
    a.add_argument('--names',type=Path,help='optional private monster-name CSV; not used for detection')
    a.add_argument('--owner-notes',type=Path,help='private key -> owner-confirmed species ID; no geometry is confirmed')
    a.add_argument('--out',default='DQ9-Qwen-層比較-見逃し確認用.pdf',type=Path)
    p=a.parse_args()
    rows=read(p.misses)
    owner=read(p.owner_notes)if p.owner_notes else {}
    for r in rows:r['owner_species']=owner.get(r['key'])==r['sid']
    assert rows and [v['case']for v in rows]==list(range(1,len(rows)+1))
    export(rows,context(rows),p.out,names_from(p.names))
if __name__=='__main__':main()

