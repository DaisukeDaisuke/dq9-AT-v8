"""Private evidence sheet for incorrect metal detections. Never stage the rendered PDF, frames or annotations."""
from evaluate import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
def incorrect(w,d,mode):
    p=d[mode];g=truth(w);used={i for j,i in match(g,p,'typed_point')}
    return [q for i,q in enumerate(p)if i not in used and q[0]==3]
def rows():
    all4=read('q4_fields.json');assert len(all4)==226
    data=[]
    for w in sorted(unique(full+sample),key=lambda q:(q['clip'],q['tick'])):
        k=wire(w)
        r=dict(key=k,tick=w['tick'],clip=w['clip'])
        keep=False
        for j in ('10','20'):
            d=all4[k][j]
            a=incorrect(w,d,'raw');b=incorrect(w,d,'confirmed')
            keep|=bool(a or b)
            r[j]={'before':a,'after':b}
        if keep:data.append(r)
    return data
def export():
    allrows=rows()
    Path('private_false4.json').write_text(json.dumps(allrows,indent=1))
    pdfmetrics.registerFont(UnicodeCIDFont('HeiseiKakuGo-W5'))
    pdf=Canvas('DQ9-Qwen4-FP8-metal-evidence.pdf',pagesize=(930,1010))
    pdf.setTitle('DQ9 / Qwen4 / Metal false detections / Private')
    def txt(x,y,s,size=14,col='#17324B',font='HeiseiKakuGo-W5'):
        pdf.setFillColor(HexColor(col));pdf.setFont(font,size);pdf.drawString(x,y,s)
    totals={j:[sum(len(r[j][key])for r in allrows)for key in ('before','after')]for j in ('10','20')}
    for start in range(0,len(allrows),4):
        pdf.setFillColor(HexColor('#F5F8FA'));pdf.rect(0,0,930,1010,fill=1,stroke=0)
        txt(30,975,'DQ9   /   QWEN 4   /   FIELD EVIDENCE',13,'#256576','Helvetica-Bold')
        txt(846,975,f'{start//4+1} / {(len(allrows)+3)//4}',13,'#256576','Helvetica-Bold')
        txt(30,938,'メタルスライムの誤報が出た画面',24)
        txt(30,910,'固定220時点。橙は「！」競合または過去の確認で消えた枠。赤は確認後にも残った枠。数字は誤報件数。',13)
        for x,j in [(30,'10'),(319,'20')]:
            txt(x,876,f'第{j}層　単画像 {totals[j][0]} → 確認後 {totals[j][1]}',16)
        txt(619,876,'元映像・時刻・確認後の中心',15)
        for i,r in enumerate(allrows[start:start+4]):
            y=652-i*205
            for x,j in [(30,'10'),(319,'20')]:
                w=254;h=190.5
                pdf.drawImage('frames/'+r['key']+'.png',x,y,w,h)
                a=r[j]['before'];b=r[j]['after']
                for c,s,box in a+[q for q in b if q not in a]:
                    t,u,v,z=box;left=x+t*w/256;bottom=y+h-z*h/192
                    ww=(v-t)*w/256;hh=(z-u)*h/192
                    color='#ED3636'if any(box==q[2]for q in b)else '#FFBC41'
                    for ink,thick in [('#152637',3.4),(color,1.8)]:
                        pdf.setStrokeColor(HexColor(ink));pdf.setLineWidth(thick);pdf.rect(left,bottom,ww,hh,fill=0,stroke=1)
            txt(619,y+160,f"{start+i+1:02d}   /   {r['clip']}.mkv",16,'#17324B','Helvetica-Bold')
            txt(619,y+133,f"{r['tick']/15:.3f} s   /   tick {r['tick']}",13,'#485C70','Helvetica')
            for n,j in enumerate(('10','20')):
                a=r[j]['before'];b=r[j]['after']
                xy='   '.join('(%g, %g)'%((l+rgt)/2,(t+btm)/2)for c,s,(l,t,rgt,btm)in b)
                p=y+94-n*44
                txt(619,p,f'{j}層　{len(a)} → {len(b)}',14,'#B41C28'if b else '#17324B')
                if b:txt(620,p-18,xy,11,'#B41C28','Helvetica')
        txt(30,14,'個人用資料。左上が原点。入力画像は256 × 192。マークは予測枠で、敵の正解位置を示すものではない。',11)
        pdf.showPage()
    pdf.save()
    print(len(allrows),totals)
if __name__=='__main__':export()
