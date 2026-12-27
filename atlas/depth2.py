"""Likeness of every piece along the depth of the template: 0.25 mm steps, template's own in-plane grid (0.25 mm), a grid of tilts, one contrast per run. No section number enters except the center of the 24 mm search range (median free depth of the neighborhood; one center for all sections of a flagged group).
Hindbrain pieces run against the whole hindbrain (H), brainstem only (B) and cerebellum only (C). python depth2.py KIND CONTRAST ; KIND = DF BF N ; CONTRAST = mixF mixN T2w invFA photo NMT"""
import torch,numpy as np,pandas as pd,sys,time,nibabel as nib
import pose as Q, poseg as G
from groups import G as GR
K,C=sys.argv[1:3]; D='cuda'; T='../templates/linc/dandi/template_res-'; L=Q.L; get=lambda f:np.asanyarray(L(f).dataobj).astype(np.float32)
im=L(T+'250um_desc-MSME_T2w.nii.gz'); aff=im.affine; m=get(T+'250um_desc-brain_mask.nii.gz')>0; r=get(T+'250um_desc-regions_dseg.nii.gz').round().astype(int); cb=get('../out/template/cerebellum.nii.gz')>0
def n(v,q=None): q=m if q is None else q; lo,hi=np.percentile(v[q],[3,97]); return np.clip((v-lo)/(hi-lo),0,1)
t2=get(T+'250um_desc-MSME_T2w.nii.gz'); ref=None
if C in('mixF','mixN','T2w','invFA'):
    a={'T2w':lambda:n(t2),'invFA':lambda:1-n(get(T+'250um_desc-DTI_FA.nii.gz')),'mixF':lambda:.5*n(t2)+.5*(1-n(get(T+'250um_desc-DTI_FA.nii.gz'))),'mixN':lambda:.5*n(t2)+.5*n(get(T+'250um_desc-SANDI_frac1.nii.gz'))}[C](); q=m
elif C=='photo':
    p=L(T+'150um_desc-blockfacergb_photo.nii.gz'); from scipy import ndimage as ndi; g=np.asanyarray(p.dataobj).astype(np.float32); g=g.reshape(g.shape[:3]+(-1,)).mean(-1); ok=(g>.05).astype(np.float32); s=.25/.15/2.5
    g=ndi.gaussian_filter(g*ok,s); w=ndi.gaussian_filter(ok,s); ix=np.stack(np.meshgrid(*[(np.arange(k)*.25+aff[i,3]-p.affine[i,3])/.15 for i,k in enumerate(t2.shape)],indexing='ij')); W_=ndi.map_coordinates(w,ix,order=1); v=ndi.map_coordinates(g,ix,order=1)/np.maximum(W_,1e-3); q=m&(W_>.5); a=1-n(v,q)
else: v=get('../out/template/NMT_T1w.nii.gz'); q=m&(get('../out/template/NMT_mask.nii.gz')>0); a=1-n(v,q)
print(K,C,'gray-high check, correlation with T2w:',round(float(np.corrcoef(a[q],n(t2)[q])[0,1]),3),'voxels',int(q.sum()))
vol=np.where(q,.25+.75*n(a,q),0).astype(np.float32); vols={k:torch.tensor(np.where(z,vol,0),device=D) for k,z in dict(W=m,L=r==1,R=r==2,H=(r==3)|cb,B=(r==3)&~cb,C=cb).items()}
d=pd.read_csv('../out/pieces.tsv',sep='\t'); d=d[d.series==('N' if K=='N' else 'F')]
if K=='BF': d=d[d.section!=23]; d['image']=d.image.str.replace('nDF','nBF')
z=np.load('../out/pose/free.npz'); f=pd.read_csv('../out/pose/free.npz.tsv',sep='\t'); S0=np.nan_to_num(z['S'],nan=-1); f['depth']=z['W'][S0[S0.max(2).mean(1).argmax()].argmax(1)]; f=f[f.series==('N' if K=='N' else 'F')]; f['h']=f.piece=='H'
def center(s,h):
    g=[x for _,k,x,_ in GR if k==('N' if K=='N' else 'F') and s in x and (min(x)>=58)==h]; q=f[(f.h==h)&(f.section.isin(g[0]) if g else (f.section-s).abs()<=5)]; return float(q.depth.median())
d=pd.concat([d.assign(reg=d.piece),d[d.piece=='H'].assign(reg='B'),d[d.piece=='H'].assign(reg='C')]).reset_index(drop=True); d['center']=[center(s,p=='H') for s,p in zip(d.section,d.piece)]
W=np.arange(-40,44+1e-6,.25); TL=[(p,y) for p in(10,15,20,25,30) for y in(-4,0,4)]; sc=torch.tensor([.1,2,2,.08,.08,.05],device=D); ar=torch.tensor(d.area_mm2.values,device=D,dtype=torch.float32)
def grid(st): Q.ST=st; Q.U=np.arange(-34,34+1e-6,st); Q.V=np.arange(-28,28+1e-6,st)
sim0=Q.sim
def sim(a,b,w=None):   # local window 4.5 mm on both grids
    import torch.nn.functional as F; k=int(4.5/Q.ST/2)*2+1; ap=lambda x:F.avg_pool2d(F.avg_pool2d(x,(k,1),1,(k//2,0),count_include_pad=False),(1,k),1,(0,k//2),count_include_pad=False)
    a0=a-a.mean((2,3),keepdim=True); b0=b-b.mean((2,3),keepdim=True); g=(a0*b0).sum((1,2,3))/torch.sqrt((a0*a0).sum((1,2,3))*(b0*b0).sum((1,2,3))+1e-6)
    ma,mb=ap(a),ap(b); va=ap(a*a)-ma**2; vb=ap(b*b)-mb**2; c=(ap(a*b)-ma*mb)/torch.sqrt((va+2e-3)*(vb+2e-3)); w=((a>.12)|(b>.12)).to(a.dtype); return .5*g+.5*(c*w).sum((1,2,3))/w.sum((1,2,3)).clamp(min=1)
Q.sim=sim; fx={}
for g in(.5,.25): grid(g); fx[g]=torch.tensor(np.stack([Q.piece(a,b)[0] for a,b in zip(d.image,d.piece)]),dtype=torch.float32,device=D)[:,None]
S=np.full((len(TL),len(d),len(W)),np.nan,np.float32); X=np.zeros(S.shape+(6,),np.float32); t=time.time()
for a_,(p,y) in enumerate(TL):
    grid(.5); U,V=torch.tensor(Q.U,device=D,dtype=torch.float32),torch.tensor(Q.V,device=D,dtype=torch.float32); ks=list(dict.fromkeys(d.reg)); o5={k:G.oblique_t(vols[k],aff,p,y,W) for k in ks}; grid(.25); o2={k:G.oblique_t(vols[k],aff,p,y,W) for k in ks}; I,J,Z=[],[],[]
    for i,k in enumerate(d.reg):
        mm=(o5[k]>.12).float(); a=mm.sum((1,2)); A=a*.25; ok=(A>.35*ar[i])&(A<2.8*ar[i])&torch.tensor(np.abs(W-d.center[i])<=12,device=D); j=ok.nonzero()[:,0]
        if not len(j): continue
        q_=torch.zeros(len(j),6,device=D); q_[:,1]=(mm.sum(1)@U)[j]/a[j]/2; q_[:,2]=(mm.sum(2)@V)[j]/a[j]/2; q_[:,3]=q_[:,4]=(.5*torch.log(A[j]/ar[i])).clamp(-.15,.15)/.08; I+=[i]*len(j); J+=j.tolist(); Z.append(q_)
    I,J,Z=np.array(I),np.array(J),torch.cat(Z); kk=d.reg.values
    for b in range(0,len(I),512):
        e=slice(b,b+512); mv=lambda o:torch.stack([o[kk[i]][j] for i,j in zip(I[e],J[e])])[:,None]
        grid(.5); _,x,_=G.fit(fx[.5][I[e]],mv(o5),Z[e]); grid(.25); s,x,_=G.fit(fx[.25][I[e]],mv(o2),x/sc,its=((1.,10),(0,10))); S[a_,I[e],J[e]]=s.cpu().numpy(); X[a_,I[e],J[e]]=x.cpu().numpy()
    print(p,y,len(I),round(float(np.nanmean(np.nanmax(S[a_][~np.isnan(S[a_]).all(1)],1))),4),round(time.time()-t),flush=True)
np.savez_compressed(f'../out/pose/d2_{K}_{C}.npz',S=S,X=X,tilt=np.array(TL),W=W); d.to_csv(f'../out/pose/d2_{K}_{C}.tsv',sep='\t',index=False)
