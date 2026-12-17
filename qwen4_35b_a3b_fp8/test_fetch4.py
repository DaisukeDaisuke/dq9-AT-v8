"""Offline guard tests, plus optional real header and 10-layer payload verification against a 20-layer local copy.
No network calls in these tests. The actual HTTP 206 transfers are recorded in fingerprint20.json."""
import hashlib,json,os,struct,sys,unittest
from pathlib import Path
from unittest.mock import patch
import fetch_qwen4 as f
class Fake:
    def __init__(self,status=206,range_ok=True,body=b'abc'):
        self.status=status;self.bytes_read=0;self.data=body
        self.headers={'Content-Range':f'bytes 4-6/{f.PARTS[11][0]}'if range_ok else 'bytes 0-2/4'}
    def geturl(self):return 'https://huggingface.co/'
    def __enter__(self):return self
    def __exit__(self,*a):return False
    def read(self,n):self.bytes_read+=len(self.data[:n]);return self.data[:n]
class Tests(unittest.TestCase):
    def request(self,obj):
        with patch.object(f.url,'urlopen',return_value=obj)as handler:
            x=f.request(f.name(11),11,4,6)
            assert handler.call_args.args[0].headers['Range']=='bytes=4-6'
            return x
    def test_206(self):self.assertEqual(self.request(Fake()),b'abc')
    def test_no_full_shard(self):
        a=Fake(200)
        with self.assertRaises(ValueError):self.request(a)
        self.assertEqual(a.bytes_read,0)
    def test_wrong_range(self):
        a=Fake(range_ok=False)
        with self.assertRaises(ValueError):self.request(a)
        self.assertEqual(a.bytes_read,0)
    def test_short_or_too_long(self):
        for data in (b'xy',b'wxyz'):
            with self.assertRaises(ValueError):self.request(Fake(body=data))
    def test_not_metadata(self):
        with self.assertRaises(ValueError):f.request(f.name(11))
    def test_full_range_rejected(self):
        with self.assertRaises(ValueError):f.request(f.name(11),11,0,f.PARTS[11][0]-1)
    def test_reference(self):
        fp=json.loads(Path('fingerprint20.json').read_bytes())
        rows=fp['tensors']
        self.assertEqual(f.describe(rows,10)['ranges'],f.REFERENCE10)
        self.assertEqual(f.describe(rows,20)['bytes'],618429824)
        self.assertEqual(set(k for k in rows if '.merger.'in k),set())
        self.assertEqual(len(rows),243)
        self.assertEqual(sum(b-a+1 for j,a,b,h in fp['requests']),618429824)
        self.assertEqual(sum(b-a+1 for j,a,b in fp['additional_11_20']),304790080)
    @unittest.skipUnless(os.getenv('Q4STORE'),'set Q4STORE to check the downloaded 20-block file')
    def test_reconstruct10(self):
        fp=json.loads(Path('fingerprint20.json').read_bytes())
        rows=fp['tensors'];selected=f.chosen(rows,0,10)
        sig=hashlib.sha256();head=f.build_header(selected)
        sig.update(head)
        with (Path(os.environ['Q4STORE'])/'visual-20.safetensors').open('rb')as file:
            size=struct.unpack('<Q',file.read(8))[0];source=json.loads(file.read(size))
            for k,v in selected.items():
                a,b=source[k]['data_offsets']
                file.seek(size+8+a)
                x=file.read(b-a)
                self.assertEqual(hashlib.sha256(x).hexdigest(),v['sha256'])
                sig.update(x)
        print('local prefix10 file digest',sig.hexdigest(),'bytes',len(head)+f.describe(rows,10)['bytes'])
if __name__=='__main__':unittest.main()
