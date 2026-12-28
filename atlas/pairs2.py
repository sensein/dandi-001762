"""Likeness of sections near in number, on finer in-plane grids. python pairs2.py KIND KIND GRID [part/parts]; KIND = DF BF N. 2-D affine: 0.5 mm grid first (as in order.py), then refined on 0.25 and 0.1 mm. Local window 4.5 mm (as before) and 2.25 mm. Same settings for every pair."""
import torch,numpy as np,pandas as pd,sys,time,torch.nn.functional as F
import pose as Q, poseg as G
A,B,ST=sys.argv[1],sys.argv[2],float(sys.argv[3]); D='cuda'; RANGE=14
d=pd.read_csv('../out/pieces.tsv',sep='\t')
def kind(k):
    q=d[d.series==('N' if k=='N' else 'F')].copy()
    if k=='BF': q=q[q.section!=23]; q['image']=q.image.str.replace('nDF','nBF')
    return q.reset_index(drop=True)
def setgrid(st): Q.ST=st; Q.U=np.arange(-34,34+1e-6,st); Q.V=np.arange(-28,28+1e-6,st)
def ap(x,k):   # mean over a k window, border counted as inside only
    o=F.avg_pool2d(F.avg_pool2d(x,(k,1),1,(k//2,0),count_include_pad=False),(1,k),1,(0,k//2),count_include_pad=False); return o
def sim(a,b,w=None,mm=4.5):
    k=int(mm/Q.ST/2)*2+1
    def ncc(a,b): a=a-a.mean((2,3),keepdim=True); b=b-b.mean((2,3),keepdim=True); return (a*b).sum((1,2,3))/torch.sqrt((a*a).sum((1,2,3))*(b*b).sum((1,2,3))+1e-6)
    ma,mb=ap(a,k),ap(b,k); va=ap(a*a,k)-ma**2; vb=ap(b*b,k)-mb**2; c=(ap(a*b,k)-ma*mb)/torch.sqrt((va+2e-3)*(vb+2e-3)); ww=((a>.12)|(b>.12)).to(a.dtype)
    return .5*ncc(a,b)+.5*(c*ww).sum((1,2,3))/ww.sum((1,2,3)).clamp(min=1)
Q.sim=sim
def load(q): return torch.tensor(np.stack([Q.piece(a,b)[0] for a,b in zip(q.image,q.piece)]),dtype=torch.float32)[:,None]
qa,qb=kind(A),kind(B); I=[];J=[]
for i,x in enumerate(qa.itertuples()):
    for j,y in enumerate(qb.itertuples()):
        if x.piece==y.piece and abs(x.section-y.section)<=RANGE and not(A==B and i==j) and not({A,B}=={'DF','BF'}) and .4<y.area_mm2/x.area_mm2<2.5: I.append(i);J.append(j)
if len(sys.argv)>4: p,n=map(int,sys.argv[4].split('/')); I,J=I[p::n],J[p::n]
I,J=np.array(I),np.array(J); t=time.time(); sc=torch.tensor([.1,2,2,.08,.08,.05],device=D)
grids=[g for g in (.5,.25,.1) if g>=ST-1e-6]; x=torch.zeros(len(I),6,device=D); out=pd.DataFrame(dict(s1=qa.section.values[I],s2=qb.section.values[J],piece=qa.piece.values[I],a1=qa.area_mm2.values[I],a2=qb.area_mm2.values[J]))
for g in grids:
    setgrid(g); fa,fb=load(qa),load(qb); bs={.5:1024,.25:256,.1:40}[g]; its=((2.,40),(1.,40),(0,25)) if g==.5 else ((1.,20),(0,20)); S=[];S2=[];X=[]
    for a in range(0,len(I),bs):
        e=slice(a,a+bs); f,m=fa[I[e]].to(D),fb[J[e]].to(D); s,y,w=G.fit(f,m,x[e]/sc if g!=.5 else x[e],its=its)
        with torch.no_grad(): S.append(s.cpu()); S2.append(sim(f,w,mm=2.25).cpu()); X.append(y)
    x=torch.cat(X); out[f's{g}']=torch.cat(S).numpy(); out[f't{g}']=torch.cat(S2).numpy(); print(g,len(I),round(float(torch.cat(S).mean()),4),round(time.time()-t),flush=True)
tag=f'_{p}' if len(sys.argv)>4 else ''; out.to_csv(f'../out/pose/p2_{A}_{B}{tag}.tsv',sep='\t',index=False)
