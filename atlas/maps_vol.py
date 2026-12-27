"""Label volumes for the new maps: each atlas alone. Gaps between the labels and the edge of the tissue (up to 1.25 mm) take the nearest label and are marked as extended. -> ../out/template/v21/<SET>_<all|cer|hind>.nii.gz, *_ext"""
import nibabel as nib,numpy as np
from scipy import ndimage as ndi
import pose as Q
O='../out/template/v21/'; rd=lambda f:np.rint(np.asanyarray(Q.L(f).dataobj)).astype(np.int32); im=Q.L(O+'ARM_6.nii.gz'); m=rd(Q.T+'brain_mask.nii.gz')>0; g=rd(Q.T+'regions_dseg.nii.gz'); t=rd(O+'tissue.nii.gz'); cb=rd(O+'cerebellum.nii.gz')>0; v=rd(O+'ventricles.nii.gz')>0; s=rd(O+'SARM_6.nii.gz'); hs=rd(O+'SARM_1.nii.gz'); print('SARM level 1',np.unique(hs)); WM=9998
hind=(g==3)|cb; keep=dict(all=np.ones(g.shape,bool),cer=~(hind|((hs>=1211)&(hs>0))),hind=hind)
for n in('ARM_6','D99'):
    a=rd(O+n+'.nii.gz')
    for k,w in keep.items():
        o=np.where(w,a,0); d,i=ndi.distance_transform_edt(o==0,sampling=.25,return_indices=True); f=(o==0)&(d<=1.25)&(t!=4)&~v&(w if k!='cer' else True); r=o.copy(); r[f]=o[tuple(i)][f]; wm=(r==0)&(t==4)&m&w&~cb; r[wm]=WM
        nib.save(nib.Nifti1Image(r.astype(np.int16),im.affine),O+f'{n[:3]}_{k}.nii.gz'); nib.save(nib.Nifti1Image(f.astype(np.uint8),im.affine),O+f'{n[:3]}_{k}_ext.nii.gz'); print(n,k,'labels',len(np.unique(o))-1,'own voxels',int((o>0).sum()),'extended',int(f.sum()),'white matter',int(wm.sum()),'brain without label',int((m&w&(r==0)&~v).sum()))
