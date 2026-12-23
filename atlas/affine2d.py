"""Affine of every placed piece at its final depth (GPU), scales drawn toward the median of its series and kind."""
import numpy as np,pandas as pd,torch,os,poseg as G,pose as Q
from levels import region
Q.ST=.25; Q.U=np.arange(-34,34+1e-6,.25); Q.V=np.arange(-28,28+1e-6,.25); os.makedirs('../out/pose/aff',exist_ok=True)
P=pd.read_csv('../out/pose/place.tsv',sep='\t'); P=P[P.placed]; S=G.Search(lambda d:(d.image+d.piece).isin(P.image+P.piece)); d=S.d.merge(P[['image','piece','w','pitch','yaw']],on=['image','piece'],how='left')
mv=[]; ob={}
for i,q in enumerate(d.itertuples()): mv.append(G.oblique_t(S.vol[(q.series,S.reg[i])],S.aff,q.pitch,q.yaw,np.array([q.w]))[0])
mv=torch.stack(mv)[:,None]; U,V=torch.tensor(Q.U,device='cuda',dtype=torch.float32),torch.tensor(Q.V,device='cuda',dtype=torch.float32); best=None
kind=(d.series+'_'+np.array(S.reg)).values
m=(mv[:,0]>.12).float(); a=m.sum((1,2)); cu=(m.sum(1)@U)/a.clamp(min=1); cv=(m.sum(2)@V)/a.clamp(min=1)
def go(x0,lim,bs=32):
    o=[G.fit(S.f[i:i+bs],mv[i:i+bs],x0[i:i+bs],its=((4.,50),(2.,50),(0,40)),lim=lim) for i in range(0,len(d),bs)]; return torch.cat([p[0] for p in o]),torch.cat([p[1] for p in o])
sc=torch.tensor([.1,2,2,.08,.08,.05],device='cuda')
for r in(-.2,0,.2):      # three starting rotations
    x0=torch.zeros(len(d),6,device='cuda'); x0[:,0]=r/.1; x0[:,1]=cu/2; x0[:,2]=cv/2; x0[:,3]=x0[:,4]=(.5*torch.log(a*Q.ST**2/S.ar)).clamp(-.15,.15)/.08; s,x=go(x0,.2)
    if best is None: best=[s,x]
    else: k=s>best[0]; best[0]=torch.where(k,s,best[0]); best[1]=torch.where(k[:,None],x,best[1])
s,x=best; X=x.cpu().numpy(); med={k:np.median(X[kind==k][:,3:5],0) for k in set(kind)}; out=0
for i,q in enumerate(d.itertuples()):
    c=med[kind[i]]; dv=X[i,3:5]-c; 
    if np.abs(dv).max()>.12 and (kind[i][-1] not in 'HBC'): out+=1; print('scale pulled back',q.image,q.piece,np.exp(X[i,3:5]).round(2),'median',np.exp(c).round(2)); X[i,3:5]=c+np.clip(dv,-.12,.12)
    r,tu,tv,lu,lv,sh=X[i]; co,si=np.cos(r),np.sin(r); A=np.array([[co*np.exp(lu),(co*sh-si)*np.exp(lv),tu],[si*np.exp(lu),(si*sh+co)*np.exp(lv),tv]]); np.save(f'../out/pose/aff/{q.image}_{q.piece}.npy',A)
d['score']=s.cpu().numpy(); d[['rot','tu','tv','lu','lv','sh']]=X; d.to_csv('../out/pose/affine.tsv',sep='\t',index=False); print(len(d),'pieces, pulled',out,'mean score',float(s.mean())); print({k:np.exp(v).round(3) for k,v in med.items()})
