"""Tracer 29 exists only in bright field, so the dark-field steps skip it. Depth from tracer 28 and 30; affine by likeness to their mean in the frame of the block. The order test does not cover it. Run after coherent.py, before res2d.py (or res2d.py for this piece alone, as here)."""
import cv2,numpy as np,pandas as pd,sys,os
from scipy import ndimage as ndi, optimize as so
src=open('pieces.py').read().split('fs=[f for f in')[0]; exec(src)       # norm, feat, split
b='mr243FS_c19_s29n'; m=cv2.imread(M+b+'.png',0)>0; im=cv2.imread(R+b+'.png'); l=ndi.label(m)[0]; n=np.bincount(l.ravel()); n[0]=0; m=n[l]>.02*n.sum(); g=feat(b,im,m); np.savez_compressed(O+b+'_W.npz',g=(g*255).astype(np.uint8)[:,::-1],m=m[:,::-1]); area=round(m.sum()*P*P,1)
f='../out/v2/pieces.tsv'; d=pd.read_csv(f,sep='\t'); d=d[d.image!=b]; a,c=[d[(d.series=='F')&(d.section==k)&(d.piece=='W')].iloc[0] for k in(28,30)]; r=a.copy()
for k in ('w','l','w_sd','w_se'): r[k]=(a[k]+c[k])/2
r['image']=b; r['section']=r['L']=29; r['area_mm2']=area; r['used']=False
for k in('loo','w_free','score','resid'): r[k]=np.nan
d=pd.concat([d,r.to_frame().T]).sort_values(['series','section','image','piece']); d.to_csv(f,sep='\t',index=False); print(a.w,r.w,c.w,'area',a.area_mm2,area,c.area_mm2)
import labels2 as L2, res2d as R2
np.save(L2.O+f'affc_{b}_W.npy',np.load(L2.O+f'affc_{a.image}_W.npy')); k=b+'_W'; q=[R2.sec(f'{x.image}_W') for x in(a,c)]; T=cv2.GaussianBlur((q[0][0]+q[1][0]).astype(np.float32)/2,(0,0),2)
A0=np.load(L2.O+f'affc_{k}.npy')
def cost(p):
    A=np.c_[A0[:,:2]@np.array([[1+p[0]*.05,p[1]*.05],[p[2]*.05,1+p[3]*.05]]),A0[:,2]+p[4:]*.5]; np.save(L2.O+f'affc_{k}.npy',A); s=cv2.GaussianBlur(R2.sec(k)[0],(0,0),2); w=(s>.02)|(T>.02); return -np.corrcoef(s[w],T[w])[0,1]
c0=cost(np.zeros(6)); o=so.minimize(cost,np.zeros(6),method='Powell',options=dict(maxiter=12,xtol=1e-2,ftol=1e-4)); print('likeness to the neighbors before',round(-c0,3),'after',round(-cost(o.x),3),'; tracer 28 to 30:',round(float(np.corrcoef(q[0][0].ravel(),q[1][0].ravel())[0,1]),3))
