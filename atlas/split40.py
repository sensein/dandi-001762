"""Nissl 40: brainstem against the left and right half. The cut follows the visible gap (glass) between them, not a rectangle.
Glass is found in the image; what is joined to the middle of the brainstem without crossing glass is brainstem, the rest goes to the half it is joined to. Glass pixels inside the mask go to the nearest piece."""
import numpy as np,cv2
from scipy import ndimage as ndi
from skimage.segmentation import watershed
def split40(im,m,h,r):
    """im: image (BGR, 56 um), m: mask, h: old box piece, r: rest of the tissue. -> H, R, L"""
    a=cv2.GaussianBlur(im.astype(np.float32),(0,0),1.); H,W=m.shape; xx=np.mgrid[:H,:W][1]
    L_=cv2.cvtColor(a/255,cv2.COLOR_BGR2LAB); v=L_[...,0]; v=cv2.GaussianBlur(v,(0,0),1.)
    core=np.zeros_like(h); cy,cx=[int(q) for q in ndi.center_of_mass(h)]
    y0=int(cy); core[y0-40:y0+90,cx-55:cx+45]=True; core&=h
    mk=np.zeros(m.shape,np.int32); mk[core]=1; mk[r&(xx<W/2)&ndi.binary_erosion(r,iterations=3)]=2; mk[r&(xx>=W/2)&ndi.binary_erosion(r,iterations=3)]=3
    l,_=ndi.label(m); n=np.bincount(l.ravel()); n[0]=0; dom=n[l]>.1*m.sum(); mk[~dom]=0      # the black scrap at the edge of the slide is not brain
    s=watershed(v,mk,mask=dom)          # bright (glass) = ridge
    return s==1,s==2,s==3,v
if __name__=='__main__':
    src=open('pieces.py').read().split('fs=[f for f')[0]; ns={}; exec(src,ns); b='mr243Nissl_c09_s40n'; im=cv2.imread(ns['R']+b+'.png'); m=cv2.imread(ns['M']+b+'.png',0)>0
    p=ns['split'](b,40,m); a=im.copy()
    for k,c in (('H',(0,0,255)),('R',(0,150,0)),('L',(255,0,0))): cs,_=cv2.findContours(p[k].astype(np.uint8),0,2); cv2.drawContours(a,cs,-1,c,1); print(k,round(p[k].sum()*.05616**2,1))
    cv2.line(a,(10,a.shape[0]-10),(99,a.shape[0]-10),(0,0,0),3); cv2.putText(a,'5 mm',(10,a.shape[0]-16),2,.5,(0,0,0),1); 
    import sys,os,shutil
    os.makedirs('../out/fig',exist_ok=True)
    cv2.imwrite('../out/fig/split40.png',a)
    if 'write' in sys.argv:
        os.makedirs('../out/pieces_box40',exist_ok=True); g=ns['feat'](b,im,m)
        for k in p:
            f=f'../out/pieces/{b}_{k}.npz'
            if not os.path.exists(f'../out/pieces_box40/{b}_{k}.npz'): shutil.copy(f,'../out/pieces_box40/')
            np.savez_compressed(f,g=(np.where(p[k],g,0)*255).astype(np.uint8)[:,::-1],m=p[k][:,::-1])
