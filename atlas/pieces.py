"""Pieces of each section (whole, L, R, hindbrain) and a contrast image G: gray matter high, white matter low, glass 0. Slides are mirrored: x is flipped, so +x = subject right.
Frame of a piece file: mm from the slide's left/top edge AFTER the flip; pixel centers at (i+.5)*P. Working fields: DF for the tracer series, Nissl."""
import cv2,numpy as np,glob,re,os,pandas as pd
from scipy import ndimage as ndi
P=.05616; R='../reduced/r128/'; M='../reduced/mask/'; O='../out/pieces/'; os.makedirs(O,exist_ok=True)
rows=[]
def norm(v,m):
    lo,hi=np.percentile(v[m],[3,97]); return np.clip((v-lo)/(hi-lo),0,1)
def feat(b,im,m):
    a=im.astype(np.float32)
    if 'DF' in b:   # white matter bright; tracer is orange: use blue channel
        v=-np.log(cv2.GaussianBlur(a[...,0],(0,0),1.2)+3)
        # tracer label (yellow to orange: red above blue) is not anatomy: fill from the tissue around it
        b1,r1=cv2.GaussianBlur(a[...,0],(0,0),1),cv2.GaussianBlur(a[...,2],(0,0),1); tr=ndi.binary_dilation((r1>1.05*b1+3)&m,iterations=2); ok=(m&~tr).astype(np.float32); num=0;den=1e-6
        for sg in(4,12,40): f=cv2.GaussianBlur(ok,(0,0),sg)+1e-6; w_=10.**(-sg/4); num=num+w_*cv2.GaussianBlur(v*ok,(0,0),sg); den=den+w_*f
        v=np.where(tr&(cv2.GaussianBlur(tr.astype(np.float32),(0,0),6)>.15),num/den,v)
    elif 'Nissl' in b:
        lab=cv2.cvtColor(cv2.GaussianBlur(a,(0,0),1.2)/255,cv2.COLOR_BGR2LAB); v=-lab[...,2]+.6*lab[...,1]-.5*lab[...,0]
    else:
        lab=cv2.cvtColor(cv2.GaussianBlur(a,(0,0),1.2)/255,cv2.COLOR_BGR2LAB); v=-lab[...,0]+.5*lab[...,2]
    # slow stain gradient removed inside the mask
    s=8/P/4; mm=m.astype(np.float32); sm=lambda x:cv2.resize(cv2.GaussianBlur(cv2.resize(x,None,fx=.25,fy=.25,interpolation=3),(0,0),s),x.shape[::-1])
    v=v-sm(v*mm)/(sm(mm)+1e-3)*.7
    g=norm(v,m); return np.where(m,.25+.75*g,0).astype(np.float32)
def split(b,n,m):
    l,k=ndi.label(m); ar=ndi.sum(m,l,range(1,k+1)); H,W=m.shape; tot=m.sum()
    nis='Nissl' in b; hb=range(58,75) if nis else [40,41]+list(range(56,73))
    if n in hb: return {'H':m}
    if n>=73: return {}
    if b.endswith('46a') : return {'R':m}      # image left = subject right
    if b.endswith('46b') : return {'L':m}
    if nis and n==4: return {'L':m}
    cen=ndi.center_of_mass(m,l,range(1,k+1)); big=ar.max()/tot
    if nis and n==40:
        yy,xx=np.mgrid[:H,:W]; h=m&(xx>.36*W)&(xx<.645*W)&(yy>.52*H); q=ndi.label(h)[0]; h=q==(np.argmax(np.bincount(q.ravel())[1:])+1)
        r=m&~h; r=ndi.label(r)[0]; n_=np.bincount(r.ravel()); r=(r>0)&(n_[r]>4000); 
        from split40 import split40; H_,R_,L_,_=split40(cv2.imread(globals()['R']+b+'.png'),m,h,r); return {'R':R_,'L':L_,'H':H_}      # cut along the gap, not a box
    if big>.72: return {'W':m}
    col=m.sum(0).astype(float); c=slice(int(.35*W),int(.65*W)); mid=c.start+int(np.median(np.flatnonzero(col[c]==col[c].min()))); 
    A=np.zeros_like(m); 
    for i,(a,(cy,cx)) in enumerate(zip(ar,cen)):
        if cx<mid: A|=l==i+1
    return {'R':A,'L':m&~A}
fs=[f for f in sorted(glob.glob(R+'*.png')) if ('DF' in f or 'Nissl' in f)]
for f in fs:
    b=os.path.basename(f)[:-4]; n=int(re.search(r'_s(\d+)',b)[1]); mp=M+b+'.png'
    im=cv2.imread(f)
    if not os.path.exists(mp):
        if '_s23nDF' in b:   # no bright-field partner: threshold on its own
            g=cv2.GaussianBlur(im.max(2).astype(np.float32),(0,0),1); q=ndi.binary_fill_holes(ndi.binary_closing(im.max(2)>2,iterations=3)); m=ndi.binary_erosion(q,iterations=11); m=ndi.binary_opening(ndi.binary_closing(m,iterations=2),iterations=2); l=ndi.label(m)[0]; m=l==np.argmax(np.bincount(l.ravel())[1:])+1; h=ndi.label(~m)[0]; m|=np.bincount(h.ravel())[h]<900; cv2.imwrite(mp,m.astype(np.uint8)*255)
        else: continue
    m=cv2.imread(mp,0)>0; g=feat(b,im,m); ps=split(b,n,m); 
    for k,pm in ps.items():
        np.savez_compressed(O+b+'_'+k+'.npz',g=(np.where(pm,g,0)*255).astype(np.uint8)[:,::-1],m=pm[:,::-1]); rows.append((b,'N' if 'Nissl' in b else 'F',n,k,round(pm.sum()*P*P,1)))
d=pd.DataFrame(rows,columns='image series section piece area_mm2'.split()); d.to_csv('../out/pieces.tsv',sep='\t',index=False); print(d.groupby(['series','piece']).section.apply(lambda s:list(s)).to_string())
