"""BICAN Mac25Rhesus made ready: brain mask, gray/white contrast, linear placement in the frame of the LINC template. Saves also the template-to-template warp (the indirect way)."""
import ants,numpy as np,nibabel as nib,shutil
from scipy import ndimage as ndi
B='../templates/bican/'; T='../templates/linc/dandi/'; O='../out/v2/'; N='../templates/nmt/NMT_v2.0_sym/NMT_v2.0_sym/'; rd=ants.image_read
f=rd(N+'NMT_v2.0_sym.nii.gz'); m=rd(B+'templates/hmba-adult-rhesusmacaque-mri-template/2025/template_160.nii.gz'); A={'homba':rd(B+'annotation-sets/hmba-adult-rhesusmacaque-homba-annotation/2025/annotations_compressed_160.nii.gz'),'sarmhomba':rd(B+'annotation-sets/afni-adult-macaque-sarmhomba-annotation/2021/annotations_compressed_160.nii.gz')}
import os
r=dict(fwdtransforms=[O+'mac_to_nmt_1Warp.nii.gz',O+'mac_to_nmt_0GenericAffine.mat'],invtransforms=[O+'mac_to_nmt_0GenericAffine.mat',O+'mac_to_nmt_1InverseWarp.nii.gz'])
if not os.path.exists(r['fwdtransforms'][0]):
    h=lambda x:ants.resample_image(x,(.4,)*3,False,0); r=ants.registration(h(f),h(m),'antsRegistrationSyN[s]',random_seed=1,outprefix=O+'mac_to_nmt_')
bm=ants.apply_transforms(m,rd(N+'NMT_v2.0_sym_brainmask.nii.gz') if rd(N+'NMT_v2.0_sym_brainmask.nii.gz').dimension==3 else ants.slice_image(rd(N+'NMT_v2.0_sym_brainmask.nii.gz'),3,0),r['invtransforms'],whichtoinvert=[True,False],interpolator='nearestNeighbor').numpy()>0
s=A['sarmhomba'].numpy()>0; k=bm|ndi.binary_dilation(s,iterations=3); t=m.numpy(); tis=np.rint(ants.apply_transforms(m,(lambda x:ants.slice_image(x,3,0) if x.dimension==4 else x)(rd(N+'NMT_v2.0_sym_segmentation.nii.gz')),r['invtransforms'],whichtoinvert=[True,False],interpolator='genericLabel').numpy())
q={c:float(np.median(t[(tis==c)&k])) for c in(1,2,3,4)}; print('T1 medians CSF, GM, subcortical, WM',q)
g=np.interp(t,[q[1]*1.05,(q[1]+q[2])/2,q[2],q[4]],[0,.6,1,.3]); g[~k]=0; G=m.new_image_like(g.astype(np.float32))
# linear part only -> NMT frame -> the LINC frame is the same stereotaxic frame; grid extended below the LINC template
aff=[x for x in r['fwdtransforms'] if x.endswith('.mat')]; D=(272,368,256); ref=ants.make_image(D,0.,spacing=(.25,)*3,origin=(-34,-46,-22),direction=np.eye(3))
# LINC and NMT differ slightly: one more affine between them from the published warp, fitted on the brain
X=T+'template_from-template_to-NMT2sym_xfm.nii.gz'; lin=nib.as_closest_canonical(nib.load(T+'template_res-250um_desc-brain_mask.nii.gz')); i=np.argwhere(np.asanyarray(lin.dataobj)>0)[::997]; p=i@np.diag(np.diag(lin.affine)[:3])+lin.affine[:3,3]
import pandas as pd
lps=pd.DataFrame(p*[-1,-1,1],columns=list('xyz')); w=ants.apply_transforms_to_points(3,lps,[T+'template_from-NMT2sym_to-template_xfm.nii.gz'])[['x','y','z']].values     # points LINC -> NMT use the image transform of the other direction
L=np.linalg.lstsq(np.c_[lps.values,np.ones(len(lps))],w,rcond=None)[0].T; print('LINC to NMT, linear',L.round(3).tolist(),'residual mm',np.abs(np.c_[lps.values,np.ones(len(lps))]@L.T-w).mean().round(3)); t2=ants.create_ants_transform('AffineTransform',dimension=3,matrix=L[:,:3],translation=L[:,3]); ants.write_transform(t2,O+'linc_to_nmt_linear.mat')
for n,im,itp in(('mac_G',G,'linear'),('mac_T1',m,'linear'),('mac_homba',A['homba'],'genericLabel'),('mac_sarmhomba',A['sarmhomba'],'genericLabel')): ants.image_write(ants.apply_transforms(ref,im,[O+'linc_to_nmt_linear.mat']+aff,interpolator=itp),O+n+'.nii.gz')
print(r['fwdtransforms'],r['invtransforms'])
