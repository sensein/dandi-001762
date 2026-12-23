"""Main header, TLM and tile-part structure of a .jp2 (reads only headers)."""
import struct,sys,glob,os,json
def boxes(f,off,end):
    while off<end:
        f.seek(off); l,t=struct.unpack('>I4s',f.read(8)); h=8
        if l==1: l=struct.unpack('>Q',f.read(8))[0]; h=16
        if l==0: l=end-off
        yield t.decode('latin1'),off+h,off+l
        off+=l
def info(p):
    f=open(p,'rb'); n=os.path.getsize(p); r=dict(path=p,size=n,boxes=[]); cs=None
    for t,a,b in boxes(f,0,n):
        r['boxes'].append((t,b-a))
        if t=='jp2c': cs=(a,b)
        elif t in('jp2h','res '):
            r['jp2h']=[(tt,bb-aa,(f.seek(aa),f.read(min(bb-aa,40)))[1].hex()) for tt,aa,bb in boxes(f,a,b)]
        elif t in('xml ','uuid'): f.seek(a); r.setdefault('meta',[]).append(f.read(min(b-a,400)).decode('latin1'))
    a,b=cs; r['cs']=cs; o=a+2; mk=[]
    while True:
        f.seek(o); m,=struct.unpack('>H',f.read(2))
        if m==0xFF90: break
        l,=struct.unpack('>H',f.read(2)); d=f.read(l-2); mk.append((hex(m),l))
        if m==0xFF51:
            _,X,Y,x0,y0,TX,TY,tx,ty,C=struct.unpack('>HIIIIIIIIH',d[:36]); r.update(W=X-x0,H=Y-y0,off=(x0,y0),tile=(TX,TY),C=C,ssiz=list(d[36:]))
        if m==0xFF52:
            r.update(scod=d[0],prog=d[1],layers=d[2]*256+d[3],mct=d[4],L=d[5],cb=(4<<d[6],4<<d[7]),cbsty=d[8],wt=d[9],prec=[(1<<(q&15),1<<(q>>4)) for q in d[10:]])
        if m==0xFF5C: r['qstyle']=d[0]&31; r['guard']=d[0]>>5; r['q']=[struct.unpack('>H',d[i:i+2])[0] for i in range(1,len(d)-1,2)] if d[0]&31 else list(d[1:])
        if m==0xFF64: r['com']=d[2:].decode('latin1')[:300]
        if m==0xFF55:
            r.setdefault('tlm',[]); st=(d[1]>>4)&3; sp=4 if d[1]&64 else 2; k=st+sp; r['tlm']+= [int.from_bytes(d[i+st:i+k],'big') for i in range(2,len(d),k)]
        o+=2+l
    r['mk']=mk; r['first_sot']=o
    tp=[]
    while o<b-2 and len(tp)<100000:
        f.seek(o); s=f.read(12)
        if s[:2]!=b'\xff\x90': break
        t,P,i,nt=struct.unpack('>HIBB',s[4:12]); q=o+12; mm=[]
        while True:
            f.seek(q); m=f.read(4)
            if m[:2]==b'\xff\x93': break
            mm.append(m[:2].hex()); q+=2+struct.unpack('>H',m[2:])[0]
        tp.append((t,i,nt,o,P,q+2,mm)); o+=P if P else b-o
    r['tp']=tp; return r
if __name__=='__main__':
    for p in sys.argv[1:]:
        r=info(p); mp=r['W']*r['H']/1e6
        print(os.path.basename(p),r['size'],f"{r['W']}x{r['H']} bpp={r['size']*8/mp/1e6:.3f} tile={r['tile']} C={r['C']} L={r['L']} pr={r['prog']} lay={r['layers']} mct={r['mct']} cb={r['cb']} sty={r['cbsty']} wt={r['wt']} q={r['qstyle']} ntp={len(r['tp'])} scod={r['scod']}",sorted({x for t in r['tp'] for x in t[6]}),r.get('com','')[:40].replace('\n',' '))
