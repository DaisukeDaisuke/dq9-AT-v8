"""Zero-copy reader of individual NPY members in private uncompressed np.savez caches.
Distinct processes can share file-backed pages. The user-owned cache is never edited.
"""
import math,struct,zipfile
import numpy as np

def readonly_member(path,name):
    member=name+'.npy'
    with zipfile.ZipFile(path)as z:
        i=z.getinfo(member)
        assert i.compress_type==zipfile.ZIP_STORED and i.compress_size==i.file_size>0
        assert not i.flag_bits&1
        off=i.header_offset
        with open(path,'rb')as f:
            f.seek(off)
            h=f.read(30)
            assert h[:4]==b'PK\x03\x04'
            n,e=struct.unpack_from('<HH',h,26)
            assert f.read(n).decode('utf-8')==member
            f.seek(e,1);a=f.tell()
            v=np.lib.format.read_magic(f)
            if v==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
            elif v==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
            else:raise ValueError('unexpected numpy member format')
            offset=f.tell()
            assert not dtype.hasobject and not fortran
            assert i.file_size==math.prod(shape)*dtype.itemsize+(offset-a)
    # Copy-on-write prevents persistent changes even if a caller accidentally writes.
    return np.memmap(path,mode='c',dtype=dtype,shape=shape,offset=offset)

