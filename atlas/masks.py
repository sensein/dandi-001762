"""Tissue masks on the 28 um images -> 56 um. Background = grey (bright field) or black (dark field) glass around the tissue; pure white/black fill of the scan is outside."""
import cv2,numpy as np,glob,os,re,sys
from joblib import Parallel,delayed
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
R='../reduced/r128/'; O='../reduced/mask/'; os.makedirs(O,exist_ok=True)
def one(f):
    b=os.path.basename(f)[:-4]; im=cv2.imread(f); df='DF' in b; a=cv2.GaussianBlur(im,(0,0),1).astype(np.float32)
    if df:
        g=a.max(2); fill=im.max(2)<3; v=g[~fill]; 
        t=threshold_otsu(np.log(v[v<np.percentile(v,70)]+1)) ; m=np.log(g+1)>t; info=(np.exp(t)-1,)
    else:
        fill=(im.min(2)>250); fill=ndi.binary_opening(fill,iterations=1)
        lab=cv2.cvtColor((a/255).astype(np.float32),cv2.COLOR_BGR2LAB)
        ring=ndi.binary_dilation(fill,iterations=5)&~ndi.binary_dilation(fill,iterations=1)
        if ring.sum()<200: ring=np.zeros_like(fill); ring[:4]=ring[-4:]=1; ring[:,:4]=ring[:,-4:]=1; ring&=~fill
        bg=np.median(lab[ring],0); d=np.sqrt(((lab-bg)**2*[.5,1,1]).sum(2)); d[ndi.binary_dilation(fill,iterations=1)]=0
        q=d[ring]; q=q[q<np.percentile(q,70)]; md=np.median(q); mad=np.median(np.abs(q-md))*1.48+1e-3; t=md+np.clip(6*mad,1.1,2.2)
        g=im.astype(np.float32).mean(2); sd=np.sqrt(np.maximum(cv2.blur(g*g,(5,5))-cv2.blur(g,(5,5))**2,0)); sd[ndi.binary_dilation(fill,iterations=4)]=0
        m=(d>t)|((d>md+.6)&(sd>1.2)); info=(t,mad)
    m=ndi.binary_opening(m,iterations=1); m=ndi.binary_closing(np.pad(m,4),iterations=1)[4:-4,4:-4]
    h=ndi.label(~m)[0]; n=np.bincount(h.ravel()); m|=(n<60)[h]&(h>0)
    l,k=ndi.label(m); n=np.bincount(l.ravel()); n[0]=0; m=(n>max(300,.004*n.max()))[l]&m
    pale=0
    if not df:
        pale=np.median(d[m])-md; 
        if 'Nissl' in b and pale<7: m=ndi.binary_fill_holes(ndi.binary_closing(np.pad(m,6),iterations=2)[6:-6,6:-6]); info=(-pale,)
    cv2.imwrite(O+b+'.png',m.astype(np.uint8)*255); return b,m.sum()*.05616**2,info
if __name__=='__main__':
    r=Parallel(8)(delayed(one)(f) for f in sorted([f for f in glob.glob(R+'*.png') if 'DF' not in f]))
    with open('../reduced/mask.tsv','w') as h:
        h.write('image\tarea_mm2\tthreshold\n'); [h.write(f'{b}\t{a:.1f}\t{i[0]:.2f}\n') for b,a,i in r]
