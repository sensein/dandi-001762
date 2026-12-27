"""Nissl 40 after the new cut: the existing in-plane affine as start, small moves only, same cost as refit.py; kept only if the likeness rises."""
import numpy as np,cv2,shutil,os
from scipy import optimize as so
import labels2 as L2,res2d as R2
P=L2._P; b='mr243Nissl_c09_s40n'
for r in P[P.image==b].itertuples():
    k=f'{b}_{r.piece}'; f=L2.O+f'affc_{k}.npy'; bk=f'../out/pieces_box40/affc_{k}.npy'
    if not os.path.exists(bk): shutil.copy(f,bk)
    for t in('C','D'):
        q=L2.O+f'res_linc{t}_{k}.npz'
        if os.path.exists(q) and not os.path.exists(f'../out/pieces_box40/res_linc{t}_{k}.npz'): shutil.copy(q,'../out/pieces_box40/')
    A0=np.load(bk); T=cv2.GaussianBlur(R2.tpl(k,r.series,r.piece),(0,0),2)
    def A(p): q=A0.copy(); t=p[0]*.1; q[:,:2]=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@A0[:,:2]@np.diag(np.exp(np.clip(p[3:5],-2,2)*.04)); q[:,2]=A0[:,2]+np.array(p[1:3]); return q
    def cost(p): np.save(f,A(p)); g,m=R2.sec(k); g=cv2.GaussianBlur(g,(0,0),2); w=m|(T>.12); return -np.corrcoef(g[w],T[w])[0,1]
    c0=cost(np.zeros(5)); z=so.minimize(cost,np.zeros(5),method='Powell',options=dict(maxiter=5,xtol=2e-2,ftol=1e-3)); np.save(f,A(z.x) if z.fun<c0 else A0); print(k,'likeness',round(-c0,3),'->',round(-z.fun,3),'move',np.round(z.x,2),flush=True)
