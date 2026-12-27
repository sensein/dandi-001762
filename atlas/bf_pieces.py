"""Bright-field contrast of the tracer sections in the dark-field frame, with the dark-field piece outlines (same tissue). Gray matter high. -> ../out/pieces/<DF image without DF>BF_<piece>.npz"""
import cv2,numpy as np,glob,os,re,ants
from joblib import Parallel,delayed
from scipy import ndimage as ndi
P=.05616; R='../reduced/r128/'; O='../out/pieces/'
im=lambda a:ants.from_numpy(a.astype(np.float32),spacing=(P,P))
def norm(v,m): lo,hi=np.percentile(v[m],[3,97]); return np.clip((v-lo)/(hi-lo),0,1)
def feat(a,m):   # same steps as the bright-field branch of pieces.py
    lab=cv2.cvtColor(cv2.GaussianBlur(a,(0,0),1.2)/255,cv2.COLOR_BGR2LAB); v=-lab[...,0]+.5*lab[...,2]
    s=8/P/4; mm=m.astype(np.float32); sm=lambda x:cv2.resize(cv2.GaussianBlur(cv2.resize(x,None,fx=.25,fy=.25,interpolation=3),(0,0),s),x.shape[::-1])
    v=v-sm(v*mm)/(sm(mm)+1e-3)*.7; return np.where(m,.25+.75*norm(v,m),0).astype(np.float32)
def run(n):
    b=f'mr243FS_c19_s{n:02d}nDF'; d=cv2.imread(R+b+'.png'); D=im(d[...,0]); out=np.zeros(d.shape,np.float32); w=np.zeros(d.shape[:2],bool)
    for p in ('n',) if n!=13 else ('a','b'):
        a=cv2.imread(R+f'mr243FS_c19_s{n:02d}{p}.png'); t=[f'../out/bf2df/s{n:02d}{p}_from-BF_to-DF.mat']; k=ants.apply_transforms(D,im(np.ones(a.shape[:2])),t).numpy()>.5
        q=np.stack([ants.apply_transforms(D,im(a[...,c]),t).numpy() for c in range(3)],-1); k&=~w; out[k]=q[k]; w|=k
    r=[]
    for f in sorted(glob.glob(O+b+'_*.npz')):
        z=np.load(f); m=z['m'][:,::-1]
        g=feat(np.where(w[...,None],out,235).astype(np.float32),m&w); f2=f.replace('nDF_','nBF_'); np.savez_compressed(f2,g=(g*255).astype(np.uint8)[:,::-1],m=(m&w)[:,::-1]); a=z['g'].astype(float)[m[:,::-1]&w[:,::-1]]; r.append((n,f[-5],round(float((m&w).sum()/m.sum()),3),round(float(np.corrcoef(a,(g[:,::-1]*255)[m[:,::-1]&w[:,::-1]])[0,1]),2)))
    return r
ns=sorted({int(re.search(r'_s(\d+)nDF',f)[1]) for f in glob.glob(O+'*nDF_*.npz')}-{23})
for x in sum(Parallel(8)(delayed(run)(n) for n in ns),[]): print(*x)
