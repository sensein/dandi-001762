"""Decode any window of a huge-tile .jp2 from byte ranges: PLT index -> sparse codestream -> OpenJPEG area decode.
Packets outside the window become 1-byte empty packets, so the global wavelet geometry stays intact and inside the
window the result is that of the full file."""
import sys,os,struct,mmap,subprocess,tempfile,ctypes
import numpy as np
sys.path.insert(0,os.path.dirname(__file__)); from j2kinfo import info
TMP=os.environ.get('JTMP','/dev/shm')
def plt_lengths(buf,sot,sod):
    out=[]; q=sot+12
    while buf[q:q+2]!=b'\xff\x93':
        m,l=struct.unpack('>HH',buf[q:q+4])
        if m==0xFF58: out.append(np.frombuffer(buf[q+5:q+2+l],np.uint8))
        q+=2+l
    a=np.concatenate(out); end=np.flatnonzero(a<128); st=np.r_[0,end[:-1]+1]; n=end-st+1; v=np.zeros(len(end),np.int64)
    for k in range(int(n.max())):
        s=n>k; v[s]=(v[s]<<7)|(a[st[s]+k]&127)
    return v
class JP2:
    def __init__(s,path):
        s.i=info(path); s.f=open(path,'rb'); s.m=mmap.mmap(s.f.fileno(),0,access=mmap.ACCESS_READ); i=s.i
        s.W,s.H,s.L,s.tw,s.th=i['W'],i['H'],i['L'],*i['tile']; s.nx=-(-s.W//s.tw); s.ny=-(-s.H//s.th)
        assert i['prog']==2 and i['layers']==1 and all(p==(128,128) for p in i['prec'])
        a=i['cs'][0]; h=bytearray(s.m[a:i['first_sot']]); o=2; keep=bytearray(h[:2])
        while o<len(h):
            m,l=struct.unpack('>HH',h[o:o+4])
            if m in(0xFF51,0xFF52,0xFF5C): keep+=h[o:o+2+l]
            o+=2+l
        s.hdr=keep; s.idx={}
    def tile_index(s,t):
        if t not in s.idx:
            L=[];O=[]
            for tp in s.i['tp']:
                if tp[0]==t:
                    v=plt_lengths(s.m,tp[3],tp[5]); L.append(v); O.append(tp[5]+np.r_[0,np.cumsum(v)[:-1]])
                    assert tp[5]+v.sum()==tp[3]+tp[4],(tp,v.sum())
            s.idx[t]=(np.concatenate(L),np.concatenate(O))
        return s.idx[t]
    def tilebox(s,t):
        x,y=t%s.nx,t//s.nx; return x*s.tw,y*s.th,min(s.W,(x+1)*s.tw),min(s.H,(y+1)*s.th)
    def grid(s,box,r):
        d=s.L-r; c=lambda v:-(-v>>d); x0,y0,x1,y1=map(c,box); return x0>>7,y0>>7,-(-x1>>7),-(-y1>>7)
    def sparse(s,t,win,red=0):
        """window (full-res pixels, absolute) of tile t -> codestream bytes, bytes read, ranges"""
        box=s.tilebox(t); L,O=s.tile_index(t); parts=[]; p=0; nr=0; rd=0
        for r in range(s.L+1):
            gx0,gy0,gx1,gy1=s.grid(box,r); nx,ny=gx1-gx0,gy1-gy0; n=nx*ny*3
            if r<=s.L-red:
                d=s.L-r; mg=8   # samples of synthesis support at this resolution
                wx0,wy0,wx1,wy1=win[0]>>d,win[1]>>d,-(-win[2]>>d),-(-win[3]>>d)
                ax0=max(gx0,(wx0-mg)>>7)-gx0; ax1=min(gx1,-(-(wx1+mg)>>7))-gx0; ay0=max(gy0,(wy0-mg)>>7)-gy0; ay1=min(gy1,-(-(wy1+mg)>>7))-gy0
                pos=0
                for y in range(ay0,ay1):
                    a,b=(y*nx+ax0)*3,(y*nx+ax1)*3; parts.append(bytes(a-pos)); o=int(O[p+a]); e=int(O[p+b-1]+L[p+b-1])
                    if e-o==int(L[p+a:p+b].sum()): parts.append(s.m[o:e]); nr+=1; rd+=e-o
                    else:
                        for k in range(a,b): parts.append(s.m[int(O[p+k]):int(O[p+k]+L[p+k])]); nr+=1; rd+=int(L[p+k])
                    pos=b
                parts.append(bytes(n-pos))
            p+=n
        assert p==len(L),(p,len(L))
        body=b''.join(parts); h=bytearray(s.hdr)
        struct.pack_into('>IIIIIIII',h,8,box[2],box[3],box[0],box[1],box[2]-box[0],box[3]-box[1],box[0],box[1])
        return bytes(h)+b'\xff\x90'+struct.pack('>HHIBB',10,0,14+len(body),0,1)+b'\xff\x93'+body+b'\xff\xd9',rd,nr
    def read(s,x0,y0,w,h,red=0,threads=1,stat=None):
        """uint8 RGB window; x0,y0,w,h in pixels of level `red`"""
        out=np.zeros((h,w,3),np.uint8); f=1<<red
        X0,Y0,X1,Y1=x0*f,y0*f,min(s.W,(x0+w)*f),min(s.H,(y0+h)*f)
        for ty in range(Y0//s.th,(Y1-1)//s.th+1):
            for tx in range(X0//s.tw,(X1-1)//s.tw+1):
                t=ty*s.nx+tx; b=s.tilebox(t); w_=(max(X0,b[0]),max(Y0,b[1]),min(X1,b[2]),min(Y1,b[3]))
                if w_[2]<=w_[0] or w_[3]<=w_[1]: continue
                cs,rd,nr=s.sparse(t,w_,red); a=opj_area(cs,w_,red,threads)
                if stat is not None: stat.append((len(cs),rd,nr))
                ox=-(-w_[0]>>red)-x0; oy=-(-w_[1]>>red)-y0; a=a[:h-oy,:w-ox]; out[oy:oy+a.shape[0],ox:ox+a.shape[1]]=a
        return out
def opj_area(cs,win,red=0,threads=1):
    d=tempfile.mkdtemp(dir=TMP); i,o=d+'/a.j2k',d+'/a.ppm'; open(i,'wb').write(cs)
    c=['opj_decompress','-i',i,'-o',o,'-d',','.join(map(str,win)),'-threads',str(threads)]+(['-r',str(red)] if red else [])
    p=subprocess.run(c,capture_output=True,text=True)
    if not os.path.exists(o): raise RuntimeError(p.stdout[-500:]+p.stderr[-500:])
    b=open(o,'rb').read(); os.remove(i);os.remove(o);os.rmdir(d)
    t=b[:200].split(b'\n'); k=0;v=[];n=0
    for l in t:
        n+=len(l)+1
        if not l.startswith(b'#'): v+=l.split()
        if len(v)>=4: break
    W,H=int(v[1]),int(v[2]); return np.frombuffer(b,np.uint8,offset=n).reshape(H,W,3)
