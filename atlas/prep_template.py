"""NMT v2 atlases -> LINC template space (0.25 mm) with LINC's published transform; checks and pictures."""
import ants,numpy as np,glob,os
T='../templates/linc/dandi/'; N='../templates/nmt/NMT_v2.0_sym/NMT_v2.0_sym/'; O='../out/template/'; os.makedirs(O,exist_ok=True)
ref=ants.image_read(T+'template_res-250um_desc-MSME_T2w.nii.gz'); X=T+'template_from-NMT2sym_to-template_xfm.nii.gz'
print(ref)
def w(f,o,interp):
    im=ants.image_read(f); 
    if im.dimension==4: im=ants.slice_image(im,3,0)
    r=ants.apply_transforms(ref,im,[X],interpolator=interp); ants.image_write(r,O+o); return r.numpy()
t1=w(N+'NMT_v2.0_sym_SS.nii.gz','NMT_T1w.nii.gz','linear')
seg=w(N+'NMT_v2.0_sym_segmentation.nii.gz','NMT_tissue.nii.gz','genericLabel')
bm=w(N+'NMT_v2.0_sym_brainmask.nii.gz','NMT_mask.nii.gz','genericLabel')>0
m=ants.image_read(T+'template_res-250um_desc-brain_mask.nii.gz').numpy()>0
print('mask dice',2*(bm&m).sum()/(bm.sum()+m.sum())); print('tissue',np.unique(seg,return_counts=True))
for a in('CHARM','SARM'):
    for l in range(1,7):
        v=w(N+f'supplemental_{a}/{a}_{l}_in_NMT_v2.0_sym.nii.gz',f'{a}_{l}.nii.gz','genericLabel'); print(a,l,len(np.unique(v))-1,(v>0).sum())
w(N+'supplemental_masks/NMT_v2.0_sym_cerebellum_mask.nii.gz','cerebellum.nii.gz','genericLabel')      # used by combine.py, poseg.py, res2d.py; was missing here
