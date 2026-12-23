"""Second version of the mapping: section pixel -> in-plane affine -> small 2-D residual -> 3-D warp -> template point."""
import numpy as np,nibabel as nib,os
from scipy import ndimage as ndi
import labels as L1, pose as Q, vol3d as V3
O='../out/v2/'; H=.15; u=np.arange(-36,36,H); v=np.arange(-32,32,H); _W={}; _Z={}; _D={}
import pandas as pd
_P=pd.read_csv(O+'pieces.tsv',sep='\t') if os.path.exists(O+'pieces.tsv') else None
def depth(key): 
    if key not in _D: r=_P[_P.image+'_'+_P.piece==key].iloc[0]; _D[key]=(float(r.w),float(r.w_sd))
    return _D[key]
def warp(tag):
    if tag not in _W: z=np.load(O+f'warp_{tag}.npz'); _W[tag]=(z['D'],z['ang'])
    return _W[tag]
def center(key):
    if key not in _Z: z=np.load(f'../out/pieces/{key}.npz')['m']; cy,cx=ndi.center_of_mass(z); _Z[key]=(cx,cy)
    return _Z[key]
def plane(key,X,Y,aff='affc'):
    cx,cy=center(key); P=Q.P; A=np.load(O+f'{aff}_{key}.npy'); s=np.stack([X-(cx+.5)*P,(cy+.5)*P-Y]); return np.einsum('ij,j...->i...',A[:,:2],s)+A[:,2].reshape((2,)+(1,)*X.ndim)
def lift(tag,U,V,w,dp=0,dy=0):
    """block (u,v,w) -> template RAS through the 3-D warp"""
    D,ang=warp(tag); i=np.stack([np.full(U.shape,(w-V3.W[0])/V3.S),(V-V3.V[0])/V3.S,(U-V3.U[0])/V3.S]); q=np.stack([np.full(U.shape,float(w)),V,U])
    if dp or dy: q[0]+=np.tan(np.radians(dp))*V+np.tan(np.radians(dy))*U; i[0]=(q[0]-V3.W[0])/V3.S       # tilt error as a change of depth over the section
    d=np.stack([ndi.map_coordinates(D[k],i,order=1,mode='nearest') for k in range(3)]); w2,v2,u2=q+d; R=Q.rot(*ang); return (Q.C0[:,None]+R@np.stack([u2.ravel(),-w2.ravel(),v2.ravel()])).reshape((3,)+U.shape)
def points(key,X,Y,tag='linc',dw=0,dp=0,dy=0,resid=True):
    U,V=plane(key,X,Y); f=O+f'res_{tag}_{key}.npz'
    if resid and os.path.exists(f): z=np.load(f); i=[(V-v[0])/H,(U-u[0])/H]; U,V=U+ndi.map_coordinates(z['du'],i,order=1,mode='nearest'),V+ndi.map_coordinates(z['dv'],i,order=1,mode='nearest')
    return lift(tag,U,V,depth(key)[0]+dw,dp,dy)
def atlas(name):
    if name.startswith('mac'):
        if name not in L1._C: a=Q.L(O+name+'.nii.gz'); L1._C[name]=(np.rint(np.asanyarray(a.dataobj)).astype(np.int32),a.affine)
        return L1._C[name]
    return L1.atlas(name)
def vote(name,pt,sig=.2): atlas(name); return L1.vote(name,pt,sig)
