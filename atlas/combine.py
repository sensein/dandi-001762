"""One finest label volume in template space: CHARM level 6, SARM level 6 (+1000), cerebral white matter 2001; outer cortical rim filled up to 1.25 mm so that labels reach the pia."""
import ants,numpy as np
from scipy import ndimage as ndi
O='../out/template/'; T='../templates/linc/dandi/'; rd=lambda f:ants.image_read(f); r=rd(O+'CHARM_6.nii.gz'); c=np.rint(r.numpy()).astype(int); s=np.rint(rd(O+'SARM_6.nii.gz').numpy()).astype(int); t=np.rint(rd(O+'NMT_tissue.nii.gz').numpy()).astype(int); m=rd(T+'template_res-250um_desc-brain_mask.nii.gz').numpy()>0
v=ants.image_read('../templates/nmt/NMT_v2.0_sym/NMT_v2.0_sym/supplemental_masks/NMT_v2.0_sym_ventricles.nii.gz'); v=ants.slice_image(v,3,0) if v.dimension==4 else v; v=ants.apply_transforms(r,v,[T+'template_from-NMT2sym_to-template_xfm.nii.gz'],interpolator='genericLabel').numpy()>0
cb=rd(O+'cerebellum.nii.gz').numpy()>0
o=np.where(s>0,s+1000,c); d,i=ndi.distance_transform_edt(o==0,sampling=.25,return_indices=True); near=o[tuple(i)]; fill=(o==0)&(d<=1.25)&(t!=4)&~v; print('filled voxels',fill.sum(),'of',(o>0).sum()); o[fill]=near[fill]; o[(o==0)&(t==4)&m&~cb]=2001
a=r.new_image_like(o.astype(np.float32)); ants.image_write(a,O+'COMB.nii.gz')
g=np.asanyarray(rd(T+'template_res-250um_desc-regions_dseg.nii.gz').numpy()).round().astype(int)
hb=np.isin(s,[k for k in range(162,400)])          # SARM mesencephalon, metencephalon, myelencephalon (cerebellum included)
for name,keep in(("COMBcer",~((g==3)|cb|(s>=204))),('COMBhind',(g==3)|cb)):
    o=np.where(keep,np.where(s>0,s+1000,c),0); d,i=ndi.distance_transform_edt(o==0,sampling=.25,return_indices=True); near=o[tuple(i)]; fill=(o==0)&(d<=1.25)&~((t==4)&keep)&~v; o[fill]=near[fill]
    if name=='COMBcer': o[(o==0)&(t==4)&m&~cb]=2001
    ants.image_write(r.new_image_like(o.astype(np.float32)),O+name+'.nii.gz'); print(name,(o>0).sum())
