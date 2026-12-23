"""Shared sampling: section pixel -> template point; and labels with smooth borders (Gaussian-weighted vote of the 0.25 mm atlas voxels, i.e. an implicit signed distance)."""
import numpy as np,pandas as pd,cv2,nibabel as nib
import pose as Q
from scipy import ndimage as ndi
O='../out/reg/'; H=.15; u=np.arange(-36,36,H); v=np.arange(-30,30,H); _C={}
def atlas(name):
    if name not in _C: a=Q.L(f'../out/template/{name}.nii.gz'); _C[name]=(np.rint(np.asanyarray(a.dataobj)).astype(np.int32),a.affine)
    return _C[name]
def points(key,X,Y,dw=0,dp=0,dy=0):
    """X,Y: mm in the mirrored slide frame (from left, from top). -> template RAS (3,...)"""
    z=np.load(O+key+'.npz'); P=Q.P; cx,cy=z['c']; s=np.stack([X-(cx+.5)*P,(cy+.5)*P-Y]); A=z['A']; t=np.einsum('ij,j...->i...',A[:2,:2],s)+A[:2,2].reshape((2,)+(1,)*(s.ndim-1))
    i=[(t[1]-v[0])/H,(t[0]-u[0])/H]; du=ndi.map_coordinates(z['du'],i,order=1,mode='nearest'); dv=ndi.map_coordinates(z['dv'],i,order=1,mode='nearest'); U,V=t[0]+du,t[1]+dv
    R=Q.rot(z['ang'][0]+dp,z['ang'][1]+dy); w=float(z['w'])+dw; return (Q.C0[:,None]+R@np.stack([U.ravel(),np.full(U.size,-w),V.ravel()])).reshape((3,)+U.shape)
def vote(name,pt,sig=.2,keep=None):
    """argmax over labels of the smoothed one-hot atlas at the points"""
    a,aff=atlas(name); i=(pt-aff[:3,3].reshape((3,)+(1,)*(pt.ndim-1)))/np.diag(aff)[:3].reshape((3,)+(1,)*(pt.ndim-1)); lo=np.maximum(np.floor(i.reshape(3,-1).min(1)).astype(int)-4,0); hi=np.minimum(np.ceil(i.reshape(3,-1).max(1)).astype(int)+5,a.shape)
    if (hi<=lo).any(): return np.zeros(pt.shape[1:],np.int32)
    b=a[tuple(slice(p,q) for p,q in zip(lo,hi))]; j=i-lo.reshape((3,)+(1,)*(pt.ndim-1)); n=ndi.map_coordinates(b,j,order=0,cval=0); L=[l for l in np.unique(n) if l or True]; best=np.full(pt.shape[1:],-1.,np.float32); out=np.zeros(pt.shape[1:],np.int32)
    for l in L:
        o=ndi.gaussian_filter((b==l).astype(np.float32),sig/.25,truncate=3); p=ndi.map_coordinates(o,j,order=1,cval=1. if l==0 else 0.); k=p>best; best[k]=p[k]; out[k]=l
    return out
