"""Neighbor alignment: each piece moves (rotation, shift, small scale and shear) toward the mean of the nearest sections of both stains, a few rounds. Template not used; the mean motion of a neighborhood is removed so that nothing drifts."""
import numpy as np,pandas as pd,torch,cv2,poseg as G,pose as Q
from scipy import ndimage as ndi
S=.3; Q.ST=S; Q.U=np.arange(-34,34+1e-6,S); Q.V=np.arange(-29,29+1e-6,S); D='cuda'; P=Q.P
d=pd.read_csv('../out/v2/pieces.tsv',sep='\t'); n=len(d); side={'W':0,'L':1,'R':2,'H':3}; sd=d.piece.map(side).values
src=[]; A=[]
for r in d.itertuples():
    z=np.load(f'../out/pieces/{r.image}_{r.piece}.npz'); g=cv2.GaussianBlur(z['g'].astype(np.float32)/255,(0,0),2); cy,cx=ndi.center_of_mass(z['m']); src.append((g,cx,cy)); A.append(np.load(f'../out/v2/aff_{r.image}_{r.piece}.npy'))
A=np.array(A); UU,VV=np.meshgrid(Q.U,Q.V)
def render(i,A):
    g,cx,cy=src[i]; I=np.linalg.inv(A[:,:2]); x=I[0,0]*(UU-A[0,2])+I[0,1]*(VV-A[1,2]); y=I[1,0]*(UU-A[0,2])+I[1,1]*(VV-A[1,2]); return cv2.remap(g,(cx+x/P).astype(np.float32),(cy-y/P).astype(np.float32),1,borderValue=0)
A0=A.copy(); w=d.l.values; hist=[]
for it in range(6):
    im=np.stack([render(i,A[i]) for i in range(n)]); tgt=np.zeros_like(im); half=np.zeros((2,)+UU.shape,np.float32); half[0]=UU<0; half[1]=UU>=0
    for i in range(n):
        if sd[i]==3: ok=(sd==3)
        elif sd[i]==0: ok=(sd!=3)
        else: ok=(sd==sd[i])|(sd==0)
        dl=np.abs(w-w[i]); ok&=(dl>1e-6)&(dl<1.7); k=np.exp(-dl**2/2/.6**2)*ok; k[(w>w[i])&ok]/=max(k[(w>w[i])&ok].sum(),1e-6); k[(w<w[i])&ok]/=max(k[(w<w[i])&ok].sum(),1e-6)
        # a W neighbor counts for one side only when the piece is a hemisphere; L and R neighbors add up for a W piece
        t=np.zeros_like(UU,np.float32); 
        if sd[i]==0:
            lv={}; 
            for j in np.flatnonzero(k>0): lv.setdefault(w[j],[]).append(j)
            tot=0
            for a,js in lv.items(): m=np.maximum.reduce([im[j] for j in js]); kk=np.exp(-(a-w[i])**2/2/.6**2)/(1+0); t+=kk*m; tot+=kk
            t/=max(tot,1e-6)
        else:
            for j in np.flatnonzero(k>0): t+=k[j]*(im[j]*(half[sd[i]-1] if (sd[j]==0 and sd[i] in(1,2)) else 1))
            t/=max(k.sum(),1e-6)
        tgt[i]=t
    f=torch.tensor(im[:,None],device=D); m=torch.tensor(tgt[:,None].astype(np.float32),device=D); X=[];C=[]
    for a in range(0,n,48): s,x,_=G.fit(f[a:a+48],m[a:a+48],torch.zeros(len(f[a:a+48]),6,device=D),its=((1.5,30),(.7,30)),lim=.03); X.append(x.cpu().numpy()); C.append(s.cpu().numpy())
    X=np.concatenate(X); C=np.concatenate(C); hist.append(C.mean())
    X[:,3:]*=.5; X*=.7
    # no drift: subtract the local mean motion (over +-6 levels, same kind)
    for k in range(4):
        q=np.flatnonzero(sd==k); K=np.exp(-(w[q][:,None]-w[q])**2/2/5**2); X[q]-=(K@X[q])/K.sum(1,keepdims=True)
    for i in range(n):
        r,tu,tv,lu,lv,sh=X[i]; c,s=np.cos(r),np.sin(r); M=np.array([[c*np.exp(lu),(c*sh-s)*np.exp(lv)],[s*np.exp(lu),(s*sh+c)*np.exp(lv)]]); A[i]=np.c_[M@A[i][:,:2],M@A[i][:,2]+[tu,tv]]
    print(it,'similarity to neighbors',round(float(C.mean()),4),'by kind',[round(float(C[sd==k].mean()),3) for k in range(4)],flush=True)
for r,a in zip(d.itertuples(),A): np.save(f'../out/v2/affc_{r.image}_{r.piece}.npy',a)
mv=np.linalg.norm(A[:,:,2]-A0[:,:,2],axis=1); print('shift against the start, mm: median',np.median(mv).round(2),'90%',np.percentile(mv,90).round(2),'max',mv.max().round(2),d.image[mv.argmax()])
