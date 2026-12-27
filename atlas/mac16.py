"""Mac25 Rhesus average MRI (T1w, 160 um, own anatomy) in the linear frame of the LINC template, at its own 0.16 mm; gray high; with hindbrain, brainstem and cerebellum masks carried over. -> ../out/v2/mac16.npz"""
import ants,numpy as np,pandas as pd,nibabel as nib,os
from scipy import ndimage as ndi
B='../templates/bican/'; T='../templates/linc/dandi/'; O='../out/v2/'; N='../templates/nmt/v2.1/NMT_v2.1_sym/NMT_v2.1_sym/NMT_v2.1_sym'; os.makedirs(O,exist_ok=True); rd=ants.image_read; d3=lambda x:ants.slice_image(x,3,0) if x.dimension==4 else x
f,m=rd(N+'.nii.gz'),rd(B+'templates/hmba-adult-rhesusmacaque-mri-template/2025/template_160.nii.gz'); W=[O+'mac_to_nmt_1Warp.nii.gz',O+'mac_to_nmt_0GenericAffine.mat']; I=[O+'mac_to_nmt_0GenericAffine.mat',O+'mac_to_nmt_1InverseWarp.nii.gz']
if not os.path.exists(W[0]): h=lambda x:ants.resample_image(x,(.4,)*3,False,0); ants.registration(h(f),h(m),'antsRegistrationSyN[s]',random_seed=1,outprefix=O+'mac_to_nmt_')
back=lambda im,more=[]:ants.apply_transforms(m,im,I+more,whichtoinvert=[True,False]+[False]*len(more),interpolator='nearestNeighbor').numpy()
bm=back(d3(rd(N+'_brainmask.nii.gz')))>0; tis=back(d3(rd(N+'_segmentation.nii.gz'))).round(); cb=back(d3(rd(os.path.dirname(N)+'/supplemental_masks/NMT_v2.1_sym_cerebellum_mask.nii.gz')))>0
rg=back(rd(T+'template_res-250um_desc-regions_dseg.nii.gz'),[T+'template_from-template_to-NMT2sym_xfm.nii.gz']).round(); s=rd(B+'annotation-sets/afni-adult-macaque-sarmhomba-annotation/2021/annotations_compressed_160.nii.gz').numpy()>0; bm|=ndi.binary_dilation(s,iterations=3)
t=m.numpy(); q={c:float(np.median(t[(tis==c)&bm])) for c in(1,2,3,4)}; print('T1 medians CSF, GM, subcortical, WM',q); g=np.interp(t,[q[1]*1.05,(q[1]+q[2])/2,q[2],q[4]],[0,.6,1,.3]).astype(np.float32); g[~bm]=0
lin=nib.as_closest_canonical(nib.load(T+'template_res-250um_desc-brain_mask.nii.gz')); i=np.argwhere(np.asanyarray(lin.dataobj)>0)[::997]; p=i@np.diag(np.diag(lin.affine)[:3])+lin.affine[:3,3]; lps=pd.DataFrame(p*[-1,-1,1],columns=list('xyz')); w=ants.apply_transforms_to_points(3,lps,[T+'template_from-NMT2sym_to-template_xfm.nii.gz'])[['x','y','z']].values
L=np.linalg.lstsq(np.c_[lps.values,np.ones(len(lps))],w,rcond=None)[0].T; t2=ants.create_ants_transform('AffineTransform',dimension=3,matrix=L[:,:3],translation=L[:,3]); ants.write_transform(t2,O+'linc_to_nmt_linear.mat')
D=(425,575,440); ref=ants.make_image(D,0.,spacing=(.16,)*3,origin=(-34,-46,-26),direction=np.eye(3)); out=lambda a,n:ants.apply_transforms(ref,m.new_image_like(a.astype(np.float32)),[O+'linc_to_nmt_linear.mat',W[1]],interpolator=n).numpy()
G=out(g,'linear'); r=out(rg,'nearestNeighbor').round().astype(np.uint8); c=out(cb,'nearestNeighbor')>.5
# LPS -> RAS: flip x and y
G,r,c=[a[::-1,::-1] for a in(G,r,c)]; aff=np.diag([.16,.16,.16,1.]); aff[:3,3]=[34-.16*(D[0]-1),46-.16*(D[1]-1),-26]
x,y,z=[aff[k,3]+np.arange(D[k])*.16 for k in range(3)]; low=(G>0)&(z<-1)[None,None]&(np.abs(x)<9)[:,None,None]&(y<8)[None,:,None]&(r==0); print('brainstem below the LINC template, mm3',round(low.sum()*.16**3)); r=np.where(low,3,r)
print('lowest brainstem z',z[(r==3).any((0,1))].min(),'left mean x',x[np.nonzero(r==1)[0]].mean(),'sides 1 left'); np.savez_compressed(O+'mac16.npz',G=(G.clip(0,1)*255).astype(np.uint8),r=r,cb=c,aff=aff)
import cv2; k=int((0-aff[0,3])/.16)+12; cv2.imwrite('../out/look/mac16.png',np.vstack([np.rot90(G[k]*255),np.rot90(r[k]*60+c[k]*50.)])); j=int((-5-aff[1,3])/.16); cv2.imwrite('../out/look/mac16c.png',np.rot90(G[:,j]*255))
