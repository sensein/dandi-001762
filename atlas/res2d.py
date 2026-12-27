"""Small 2-D correction of each section on top of the 3-D warp (GPU). res2d.py tag fluid_mm elastic_mm; writes res_<tag>_<key>.npz and out/v2/qc_<tag>.tsv"""
import sys,numpy as np,pandas as pd,cv2,torch,torch.nn.functional as F
from scipy import ndimage as ndi
import labels2 as L2, pose as Q, warp3d as W3
D='cuda'; tag=sys.argv[1]; fl,el=float(sys.argv[2]),float(sys.argv[3]); O=L2.O; H=L2.H; u,v=L2.u,L2.v; UU,VV=np.meshgrid(u,v); P=Q.P
if tag.startswith('linc'):
    g,r,af=Q.volumes(); cb=np.asanyarray(Q.L('../out/template/cerebellum.nii.gz').dataobj)>0; R={'L':r==1,'R':r==2,'H':(r==3)|cb,'W':r>=0}; VOL={k:g[k] for k in 'FN'}
else:
    im=Q.L(O+'mac_G.nii.gz'); a=np.asanyarray(im.dataobj).astype(np.float32); af=im.affine; VOL={'F':a,'N':a}; s=np.rint(np.asanyarray(Q.L(O+'mac_SARM_6.nii.gz').dataobj)).astype(int); cb=np.asanyarray(Q.L(O+'mac_cb.nii.gz').dataobj)>0; sh=np.asanyarray(Q.L(O+'mac_sarmhomba.nii.gz').dataobj)>0
    x=af[0,3]+np.arange(a.shape[0])*af[0,0]; z=af[2,3]+np.arange(a.shape[2])*af[2,2]; hb=cb|(s>=162); hb=ndi.binary_dilation(hb,iterations=3)&~(np.asanyarray(Q.L(O+'mac_CHARM_6.nii.gz').dataobj)>0); hb|=(sh&(np.arange(a.shape[2])*af[2,2]+af[2,3]<4)[None,None])|((z<-1)[None,None]&(np.abs(x)<9)[:,None,None]&((af[1,3]+np.arange(a.shape[1])*af[1,1])<8)[None,:,None]); R={'L':(x[:,None,None]<0.3)&~hb,'R':(x[:,None,None]>-.3)&~hb,'H':hb,'W':np.ones(a.shape,bool)}
G2=torch.stack(torch.meshgrid(torch.arange(len(v),device=D).float(),torch.arange(len(u),device=D).float(),indexing='ij'),0)[None]
def sm(x,s):
    if s<.2: return x
    r=int(3*s+.5); k=torch.exp(-torch.arange(-r,r+1,device=D).float()**2/2/s**2); k/=k.sum(); C=x.shape[1]; x=F.conv2d(F.pad(x,(0,0,r,r),mode='replicate'),k.view(1,1,-1,1).expand(C,1,-1,1),groups=C); return F.conv2d(F.pad(x,(r,r,0,0),mode='replicate'),k.view(1,1,1,-1).expand(C,1,1,-1),groups=C)
def samp(x,p,pad='zeros'): n=torch.tensor(x.shape[2:],device=D).float().view(1,2,1,1)-1; return F.grid_sample(x,(2*p/n-1)[:,[1,0]].permute(0,2,3,1),padding_mode=pad,align_corners=True)
def lncc(a,b,m,r):
    k=2*r+1; av=lambda x:F.avg_pool2d(F.pad(x,(r,)*4),k,1); w=av(m)+1e-4; ma,mb=av(a*m)/w,av(b*m)/w; va=av(a*a*m)/w-ma**2; vb=av(b*b*m)/w-mb**2; c=av(a*b*m)/w-ma*mb; return c*c.abs()/((va+1e-3)*(vb+1e-3))
def reg(a,b,m):
    d=torch.zeros(1,2,len(v),len(u),device=D); oa,ob=sm((a>.12).float(),2.),sm((b>.12).float(),2.)
    for s,n in((3.,60),(1.5,60),(.7,50)):
        A,B=sm(a,s),sm(b,s)
        for i in range(n):
            d=d.detach().requires_grad_(True); p=G2+d; w=samp(B,p); L=(lncc(A,w,m,7)*m).sum()/m.sum()-.6*((oa-samp(ob,p))**2*m).sum()/m.sum(); g_,=torch.autograd.grad(-L,d); U=-sm(g_,fl/H); U=U/(U.norm(dim=1).max()+1e-12)*(.7 if i<n*.6 else .3); d=d.detach(); d=sm(samp(d,G2+U,'border')+U,el/H)
    return d.detach()
def sec(key):
    cx,cy=L2.center(key); z=np.load(f'../out/pieces/{key}.npz'); g=cv2.GaussianBlur(z['g'].astype(np.float32)/255,(0,0),1.); A=np.load(O+f'affc_{key}.npy'); I=np.linalg.inv(A[:,:2]); x=I[0,0]*(UU-A[0,2])+I[0,1]*(VV-A[1,2]); y=I[1,0]*(UU-A[0,2])+I[1,1]*(VV-A[1,2]); mp=((cx+x/P).astype(np.float32),(cy-y/P).astype(np.float32)); return cv2.remap(g,*mp,1,borderValue=0),cv2.remap(z['m'].astype(np.float32),*mp,1,borderValue=0)>.5
def tpl(key,se,pc): pt=L2.lift(tag,UU,VV,L2.depth(key)[0]); i=(pt-af[:3,3][:,None,None])/np.diag(af)[:3][:,None,None]; return ndi.map_coordinates(np.where(R[pc],VOL[se],0).astype(np.float32),i,order=1,cval=0)
if __name__=='__main__':
    q=pd.read_csv(O+'pieces.tsv',sep='\t'); out=[]; only=sys.argv[4] if len(sys.argv)>4 else None; q=q[q.image==only] if only else q      # optional: one image, added to the table
    for r in q.itertuples():
        key=f'{r.image}_{r.piece}'; a,m=sec(key); b=tpl(key,r.series,r.piece); fm=ndi.binary_dilation(ndi.binary_closing(np.pad(m,20),iterations=6)[20:-20,20:-20],iterations=5); T=lambda x:torch.tensor(x.astype(np.float32),device=D)[None,None]; d=reg(T(a),T(b),T(fm)); w=samp(T(b),G2+d)[0,0].cpu().numpy(); d=(d[0].cpu().numpy()*H); J=(1+np.gradient(d[0],H,axis=0))*(1+np.gradient(d[1],H,axis=1))-np.gradient(d[0],H,axis=1)*np.gradient(d[1],H,axis=0)
        np.savez_compressed(O+f'res_{tag}_{key}.npz',dv=d[0],du=d[1],TW=(w.clip(0,1)*255).astype(np.uint8)); o=w>.12; n=np.hypot(*d)[m]; gm=lambda x:x>.62; mm=m&o; out.append(dict(image=r.image,piece=r.piece,level=r.L,outline_dice_before=2*(m&(b>.12)).sum()/(m.sum()+(b>.12).sum()),outline_dice=2*(m&o).sum()/(m.sum()+o.sum()),gray_dice=2*(gm(a)&gm(w)&mm).sum()/((gm(a)&mm).sum()+(gm(w)&mm).sum()),jac_min=J[m].min(),shift_median=np.median(n),shift_95=np.percentile(n,95)))
    t=pd.DataFrame(out); t=pd.concat([(lambda e:e[e.image!=only])(pd.read_csv(O+f'qc_{tag}.tsv',sep='\t')),t]) if only else t; t.round(3).to_csv(O+f'qc_{tag}.tsv',sep='\t',index=False); print(tag,fl,el); print(t.groupby(pd.cut(t.level,[0,14,26,39,47,60]))[['outline_dice_before','outline_dice','gray_dice','jac_min','shift_median','shift_95']].agg('median').round(3).to_string(),'folds',int((t.jac_min<=0).sum()))
