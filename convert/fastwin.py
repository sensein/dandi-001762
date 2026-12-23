"""Window decoder for huge-tile .jp2 that touches only the needed precincts and never sets up the tile.
Each resolution r is decoded on its own: its precinct packets are wrapped, unchanged, in a one-level codestream that covers
just those precincts (LL packets empty), with 6 extra bits of precision; the inverse 9/7 of the coarser picture is added."""
import time,struct; import numpy as np, imagecodecs as ic; from jp2window import JP2
XB=6; A,B_,G,D_,K=-1.586134342059924,-0.052980118572961,0.882911075530934,0.443506852043971,1.230174104914001
def up(a,lo,s0,s1,axis,T0,T1):
    """one synthesis step with zero details: a holds LL samples lo.., output samples s0..s1 (coordinates of the finer level)"""
    a=np.moveaxis(a,axis,-1); N=a.shape[-1]; idx=np.arange(-4,N+4)+lo; p=2*idx   # mirror at the real tile edges (whole-sample symmetry)
    p=np.where(p<T0,2*T0-p,p); p=np.where(p>T1-1,2*(T1-1)-p,p); a=a[...,np.clip(p//2-lo,0,N-1)]; lo-=4; o=2*lo; n=2*a.shape[-1]; y=np.zeros(a.shape[:-1]+(n,),np.float32); y[...,0::2]=a*K
    e=y[...,0::2]; d=y[...,1::2]
    def odd(c): d[...,:-1]-=c*(e[...,:-1]+e[...,1:]); d[...,-1]-=2*c*e[...,-1]
    def eve(c): e[...,1:]-=c*(d[...,1:]+d[...,:-1]); e[...,0]-=2*c*d[...,0]
    eve(D_);odd(G);eve(B_);odd(A); return np.moveaxis(y[...,s0-o:s1-o],-1,axis)
class Fast(JP2):
    def __init__(s,p):
        super().__init__(p); i=s.i; o=2
        while o<len(s.hdr):
            m,l=struct.unpack('>HH',s.hdr[o:o+4])
            if m==0xFF52: s.cod=bytes(s.hdr[o+4:o+2+l])
            o+=2+l
    def mini(s,t,r,box,g,stat):
        L,O=s.tile_index(t); tb=s.tilebox(t); p=0
        for k in range(r): a=s.grid(tb,k); p+=(a[2]-a[0])*(a[3]-a[1])*3
        g0=s.grid(tb,r); nx=g0[2]-g0[0]; parts=[]
        for y in range(g[1],g[3]):
            a=p+((y-g0[1])*nx+g[0]-g0[0])*3; b=a+(g[2]-g[0])*3; o,e=int(O[a]),int(O[b-1]+L[b-1])
            if e-o!=int(L[a:b].sum()): parts+= [s.m[int(O[k]):int(O[k]+L[k])] for k in range(a,b)]; stat[1]+=b-a
            else: parts.append(s.m[o:e]); stat[1]+=1
            stat[0]+=int(L[a:b].sum())
        body=b''.join(parts); x0,y0,x1,y1=box; q=s.i['q']
        if r: # one decomposition; LL part: precincts of the half-size picture, all empty
            h=lambda v:-(-v>>1); n=(-(-h(x1)>>7)-(h(x0)>>7))*(-(-h(y1)>>7)-(h(y0)>>7))*3; body=bytes(n)+body; qq=[q[1+3*(r-1)]]+q[1+3*(r-1):4+3*(r-1)]
        else: qq=[q[0]]
        nl=1 if r else 0; c=s.cod; cod=c[:5]+bytes([nl])+c[6:10]+b'\x77'*(nl+1); ss=bytes([0x80|(8+XB),1,1])*3
        siz=struct.pack('>HIIIIIIIIH',0,x1,y1,x0,y0,x1-x0,y1-y0,x0,y0,3)+ss; qcd=bytes([((s.i['guard']-1)<<5)|2])+b''.join(struct.pack('>H',v+2048) for v in qq)
        mk=lambda m,d:struct.pack('>HH',m,len(d)+2)+d
        return b'\xff\x4f'+mk(0xFF51,siz)+mk(0xFF52,cod)+mk(0xFF5C,qcd)+b'\xff\x90'+struct.pack('>HHIBB',10,0,14+len(body),0,1)+b'\xff\x93'+body+b'\xff\xd9'
    def plan(s,t,w,R):
        """windows per resolution, finest first; w in pixels of resolution R"""
        tb=s.tilebox(t); out=[]
        for r in range(R,-1,-1):
            d=s.L-r; c=lambda v:-(-v>>d); T=tuple(map(c,tb)); m=8; g=(max(T[0],w[0]-m)>>7,max(T[1],w[1]-m)>>7,-(-min(T[2],w[2]+m)>>7),-(-min(T[3],w[3]+m)>>7))
            box=(max(T[0],g[0]*128),max(T[1],g[1]*128),min(T[2],g[2]*128),min(T[3],g[3]*128)); out.append((r,w,box,g))
            if r: f=lambda v:-(-v>>(d+1)); U=tuple(map(f,tb)); w=(max(U[0],(w[0]>>1)-3),max(U[1],(w[1]>>1)-3),min(U[2],(w[2]>>1)+4),min(U[3],(w[3]>>1)+4))
        return out
    def win(s,t,w,R,cache=None,stat=None,keep=None):
        stat=stat if stat is not None else [0,0]; P=s.plan(t,w,R); cur=None; tdec=0
        for r,v,box,g in reversed(P):
            cs=s.mini(t,r,box,g,stat); t0=time.perf_counter(); a=ic.jpeg2k_decode(cs); tdec+=time.perf_counter()-t0
            if keep is not None: keep.append(cs)
            a=a[v[1]-box[1]:v[3]-box[1],v[0]-box[0]:v[2]-box[0]].astype(np.float32)
            if cur is not None:
                pv=prev; T=[-(-q>>(s.L-r)) for q in s.tilebox(t)]; cur=up(up(cur,pv[0],v[0],v[2],1,T[0],T[2]),pv[1],v[1],v[3],0,T[1],T[3]); a=a+cur
            cur=a; prev=v
        s.tdec=tdec; return np.clip(np.rint(cur/2**XB+128),0,255).astype(np.uint8)
