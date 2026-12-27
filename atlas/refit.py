"""New in-plane affine for the pieces in ../out/changed.tsv marked 'fit', against the template at their new depth, starting from the affine of the other order. refit.py lincC 1.5 .4 (res2d.py follows for each image; not for nissl 46a, whose lower part is missing)"""
import numpy as np,pandas as pd,cv2,shutil,os
from scipy import optimize as so
import labels2 as L2,res2d as R2
c=pd.read_csv('../out/changed.tsv',sep='\t'); P=L2._P
for r in c[c['do']=='fit'].itertuples():
    k=f'{r.image}_{r.piece}'; s=P[(P.image==r.image)&(P.piece==r.piece)].iloc[0].series; T=cv2.GaussianBlur(R2.tpl(k,s,r.piece),(0,0),2); f=L2.O+f'affc_{k}.npy'; A0=np.load('../out/v2_images/affc_'+k+'.npy'); part='46a' in k
    f2=L2.O+f'res_lincC_{k}.npz'
    def A(p,o): q=A0.copy(); t=p[0]*.1; q[:,:2]=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@A0[:,:2]@np.diag(np.exp(np.clip(p[3:5],-2,2)*.04)); q[:,2]=A0[:,2]+np.array(p[1:3])+o; return q
    def cost(p,o):
        np.save(f,A(p,o)); g,m=R2.sec(k); g=cv2.GaussianBlur(g,(0,0),2); w=m if part else (m|(T>.12)); return 1. if w.sum()<100 or m.sum()<100 else -np.corrcoef(g[w],T[w])[0,1]
    b0=cost(np.zeros(5),np.zeros(2)); best=None
    for o in [np.array((x,y),float) for x in(-2,0,2) for y in(-2,0,2)]:
        z=so.minimize(cost,np.zeros(5),args=(o,),method='Powell',options=dict(maxiter=5,xtol=2e-2,ftol=1e-3)); best=(z.fun,z.x,o) if best is None or z.fun<best[0] else best
    np.save(f,A(best[1],best[2])); print(k,f'depth {r.before:.2f} -> {r.after:.2f}','likeness start',round(-b0,3),'after',round(-best[0],3),flush=True)
