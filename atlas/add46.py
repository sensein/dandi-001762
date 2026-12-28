"""Right half of Nissl 46: the lower part is missing, so the usual fit fails (4 mm off) and earlier steps dropped it. Depth of its left half; affine by likeness to the right halves of Nissl 45 and 47 inside its own tissue only. No res2d step: a bend would pull tissue over the missing part. add46.py lincD 3 .8 (GPU: res2d is imported)"""
import cv2,os,numpy as np,pandas as pd
os.makedirs("../out/fig",exist_ok=True)
from scipy import optimize as so
import labels2 as L2, res2d as R2
f='../out/v2/pieces.tsv'; d=pd.read_csv(f,sep='\t'); b='mr243Nissl_c09_s46a'; d=d[d.image!=b]; r=d[d.image=='mr243Nissl_c09_s46b'].iloc[0].copy(); a,c=[d[(d.series=='N')&(d.section==k)&(d.piece=='R')].iloc[0] for k in(45,47)]
r['image'],r['piece'],r['used'],r['kind']=b,'R',False,'N_R'; r['area_mm2']=258.2; r['w_sd']=max(float(r.w_sd),1.)
for k in('loo','w_free','score','resid'): r[k]=np.nan
d=pd.concat([d,r.to_frame().T]).sort_values(['series','section','image','piece']); d.to_csv(f,sep='\t',index=False); L2._P=pd.read_csv(f,sep='\t')
q=[R2.sec(f'{x.image}_R') for x in(a,c)]; T=cv2.GaussianBlur((q[0][0]+q[1][0]).astype(np.float32)/2,(0,0),2); k=b+'_R'; f_=L2.O+f'affc_{k}.npy'; A1=np.load(L2.O+f'affc_{a.image}_R.npy'); m0=np.load(f'../out/pieces/{k}.npz')['m'].sum()
def A(p,s): A_=A1.copy(); c_,s_=np.cos(p[0]*.1),np.sin(p[0]*.1); A_[:,:2]=np.array([[c_,-s_],[s_,c_]])@A1[:,:2]*np.exp(np.clip(p[3],-1.5,1.5)*.05); A_[:,2]=A1[:,2]+np.array(p[1:3])*2+s; return A_
def cost(p,s):
    np.save(f_,A(p,s)); g,m=R2.sec(k); g=cv2.GaussianBlur(g,(0,0),2)
    if m.sum()*(L2.H/L2.P if False else 1)<100: return 1.
    return -np.corrcoef(g[m],T[m])[0,1]+1.5*float((m&(T<.05)).mean())       # tissue should lie on tissue; template tissue without a match costs nothing
best=None
for s in [(x,y) for x in(-3,0,3) for y in(0,4,8)]:
    for r0 in(-1.5,0,1.5):
        o=so.minimize(cost,[r0,0,0,0],args=(np.array(s,float),),method='Powell',options=dict(maxiter=6,xtol=2e-2,ftol=1e-3)); best=(o.fun,o.x,s) if best is None or o.fun<best[0] else best
np.save(f_,A(best[1],np.array(best[2],float))); g,m=R2.sec(k); print('cost',round(best[0],3),best[1].round(2),best[2],'likeness of 45 to 47',round(float(np.corrcoef(q[0][0].ravel(),q[1][0].ravel())[0,1]),3))
o=np.stack([T,g,q[0][1]*.3],-1).clip(0,1)*255; o=o[::-1]; o=np.ascontiguousarray(cv2.resize(o.astype(np.uint8),None,fx=2,fy=2)); n=int(10/L2.H*2); cv2.rectangle(o,(10,o.shape[0]-14),(10+n,o.shape[0]-9),(255,255,255),-1); cv2.putText(o,'10 mm; blue 45+47, green 46a',(10,o.shape[0]-20),0,.6,(255,255,255),1); cv2.imwrite('../out/fig/n46_fit.png',o)
