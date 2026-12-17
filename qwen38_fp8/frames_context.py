"""Private temporal evidence sheets from decoded fields only. Never commit PDFs, images or video excerpts."""
from frames10 import *
from history import rows
def render():
    cases5=cases();assert [d['key']for d in cases5]==rows()[:5]
    pdfmetrics.registerFont(UnicodeCIDFont('HeiseiKakuGo-W5'))
    W,H=1410,1284;out='DQ9-Qwen38-10-context5.pdf'
    c=Canvas(out,pagesize=(W,H));c.setTitle('DQ9 / 5 events / MKV temporal context')
    def tx(x,y,s,sz=15,fg='#11293a',font='HeiseiKakuGo-W5'):
        c.setFont(font,sz);c.setFillColor(HexColor(fg));c.drawString(x,y,s)
    def rect(x,y,w,h,fg):
        c.setFillColor(HexColor(fg));c.rect(x,y,w,h,stroke=0,fill=1)
    for page in (0,1):
        rect(0,0,W,H,'#F4F7FA')
        tx(37,H-35,'DQ9   /   QWEN 3.8   /   VISION 10     +     MKV',13,'#136e74','Helvetica-Bold')
        tx(W-85,H-35,f'0{page+1} / 02',13,'#136e74','Helvetica-Bold')
        title=['誤判定の前後に何が映っていたか','時系列テストで実際に渡した4枚'][page]
        note=['右3列の後続映像は原因の照合専用。時系列の判定には使っていません。橙色の枠は誤判定の範囲を示します。','2 fps 相当。各行の左から過去3枚と現在の1枚。モデル入力には枠・番号・時刻を加えていません。'][page]
        tx(37,H-76,title,29);tx(37,H-106,note,17)
        labels=[['−0.5秒','判定時刻','＋0.2秒','＋0.4秒','＋0.8秒'],['−1.5秒','−1.0秒','−0.5秒','判定時刻']][page]
        left=37 if not page else 173
        for j,l in enumerate(labels):tx(left+j*270,H-138,l,17,'#126567'if l!='判定時刻'else '#995609')
        for i,r in enumerate(cases5,1):
            y=942-(i-1)*226;k=r['key']
            h=lambda dt:f'history/{k}_{dt}.png'
            paths=([h(-30)]+[f'context10/{i}_{a}.png'for a in (0,3,6,12)]if not page else [h(dt)for dt in (-90,-60,-30)]+['frames/'+k+'.png'])
            for j,p in enumerate(paths):
                x=left+270*j
                current=labels[j]=='判定時刻'
                if current:rect(x-3,y-3,262,198,'#FCBA51')
                c.drawImage(p,x,y,256,192)
                if current and not page:
                    for fg,linewidth in [('#101f38',3),('#ffbc47',1.5)]:
                        c.setStrokeColor(HexColor(fg));c.setLineWidth(linewidth)
                        c.rect(x+r['left']-2,y+192-r['bottom']-2,r['right']-r['left']+4,r['bottom']-r['top']+4,stroke=1,fill=0)
            tx(left,y-21,f"{i:02d}    {r['clip']}.mkv    /    {r['pts_s']:.3f} s    /    ({r['x']:g}, {r['y']:g})",13,'#1f5769','Helvetica-Bold')
        c.showPage()
    c.save();print(out)
if __name__=='__main__':render()
