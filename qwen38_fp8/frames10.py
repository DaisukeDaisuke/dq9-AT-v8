"""Private-only frame export. Source images are lossless decoded fields and 1920x1080 MKV frames. Never publish outputs."""
from evaluate import *
import cv2 as cv,zipfile,hashlib,csv
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.lib.colors import HexColor
cv.setNumThreads(1)
def cases():
    d=read('prefix10_footprint.json');rows=[]
    for w in unique(full+sample):
        k=wire(w);g=truth(w);p=d[k]['pred'];m=match(g,p,'typed_point')
        for i,(c,score,box)in enumerate(p):
            if c!=3 or any(j==i for _,j in m):continue
            l,t,r,b=box
            rows.append(dict(key=k,clip=w['clip'],tick=w['tick'],pts_s=w['tick']/15,
              x=(l+r)/2,y=(t+b)/2,left=l,top=t,right=r,bottom=b,peak=score))
    return sorted(rows,key=lambda z:(z['clip'],z['tick']))
def report(rows,path):
    pdfmetrics.registerFont(UnicodeCIDFont('HeiseiKakuGo-W5'))
    c=Canvas(str(path),pagesize=(900,1030))
    c.setTitle('DQ9 / block 10 / 5 false detections')
    def tx(x,y,s,sz=14,fg='#152E41',font='HeiseiKakuGo-W5'):
        c.setFont(font,sz);c.setFillColor(HexColor(fg));c.drawString(x,y,s)
    def rect(x,y,w,h,fg):
        c.setFillColor(HexColor(fg));c.rect(x,y,w,h,stroke=0,fill=1)
    rect(0,0,900,1030,'#F3F7F8')
    tx(35,985,'DQ9   /   QWEN 3.8   /   VISION 10',12,'#1A6874','Helvetica-Bold')
    tx(34,945,'メタルスライムと誤判定した5画面',26)
    tx(35,918,'左は入力した下画面。右の橙色の印が誤判定位置です。座標は 256 × 192 の左上が原点。',13)
    tx(35,885,'入力画面',13);tx(282,885,'誤判定位置',13);tx(545,885,'MKV名・ファイル内時刻・予測中心',13)
    for i,r in enumerate(rows):
        y=706-i*166;w,h=208,156;x0=34;x=280
        fn='frames/'+r['key']+'.png'
        c.drawImage(fn,x0,y,w,h);c.drawImage(fn,x,y,w,h)
        l=x+(r['left']-2)*w/256;b=y+h-(r['bottom']+2)*h/192
        ww=(r['right']-r['left']+4)*w/256;hh=(r['bottom']-r['top']+4)*h/192
        for col,stroke in [('#071D36',3.3),('#FFBD4E',1.75)]:
            c.setStrokeColor(HexColor(col));c.setLineWidth(stroke);c.rect(l,b,ww,hh,stroke=1,fill=0)
        tx(545,y+124,'0'+str(i+1),13,'#1A6874','Helvetica-Bold')
        tx(545,y+97,r['clip']+'.mkv',18,'#10283F','Helvetica-Bold')
        tx(545,y+69,'%.3f s    /    tick %d'%(r['pts_s'],r['tick']),14,'#10283F','Helvetica')
        tx(545,y+44,'(x, y) = (%g, %g)'%(r['x'],r['y']),14,'#10283F','Helvetica')
        tx(545,y+20,'peak margin = %.4f'%r['peak'],12,'#456277','Helvetica')
    tx(35,17,'個人用資料。枠は見やすさのため外側に2px広げています。元の矩形・時刻はCSV、無印のフレームはZIPに収録。',11)
    c.save()
def export():
    items=cases();assert len(items)==5
    out=Path('private_false10');out.mkdir(exist_ok=True)
    src=Path(os.environ['MKVS'])
    for i,q in enumerate(items,1):
        clip=q['clip'];tick=q['tick'];z=cv.VideoCapture(str(src/(clip+'.mkv')))
        assert z.isOpened() and z.set(cv.CAP_PROP_POS_MSEC,(tick-6)*1000/15)
        while z.grab():
            pts=z.get(cv.CAP_PROP_POS_MSEC)/1000
            if pts+.00075<tick/15:continue
            assert abs(pts-tick/15)<.00075
            ok,im=z.retrieve();assert ok and im.shape==(1080,1920,3)
            crop=cv.resize(im[:720],(512,192),interpolation=cv.INTER_AREA)[:,256:].copy()
            f=Path('frames')/(q['key']+'.png')
            assert np.array_equal(crop,cv.imread(str(f)))
            base=f'{i:02d}_'+q['key']
            assert cv.imwrite(str(out/(base+'_1920x1080.png')),im)
            (out/(base+'_256x192.png')).write_bytes(f.read_bytes())
            q['mkv_decoded_pts_s']=pts
            break
        else:raise EOFError()
        z.release()
        print(q,flush=True)
    with (out/'frames.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    report(items,out/'DQ9-Qwen38-10-metal-false5.pdf')
    private=Path('DQ9-Qwen38-10-metal-false5.zip')
    names=[q for q in sorted(out.iterdir())if q.suffix in ('.pdf','.csv','.png')]
    assert len(names)==12
    with zipfile.ZipFile(private,'w',zipfile.ZIP_DEFLATED,compresslevel=4)as z:
        for q in names:z.write(q,q.name)
        z.writestr('MANIFEST.sha256',''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n'for f in names))
    with zipfile.ZipFile(private)as z:assert z.testzip()is None
if __name__=='__main__':export()
