"""CHARM, SARM and tissue classes carried from NMT v2 into the BICAN frame (own template-to-template warp)."""
import ants
O='../out/v2/'; N='../templates/nmt/NMT_v2.0_sym/NMT_v2.0_sym/'; ref=ants.image_read(O+'mac_G.nii.gz'); X=[O+'linc_to_nmt_linear.mat',O+'mac_to_nmt_1InverseWarp.nii.gz']
def go(f,o):
    a=ants.image_read(f); a=ants.slice_image(a,3,0) if a.dimension==4 else a; ants.image_write(ants.apply_transforms(ref,a,X,interpolator='nearestNeighbor',whichtoinvert=[False,False]),O+o)
for l in(6,): go(N+f'supplemental_CHARM/CHARM_{l}_in_NMT_v2.0_sym.nii.gz',f'mac_CHARM_{l}.nii.gz')
for l in(2,5,6): go(N+f'supplemental_SARM/SARM_{l}_in_NMT_v2.0_sym.nii.gz',f'mac_SARM_{l}.nii.gz')
go(N+'NMT_v2.0_sym_segmentation.nii.gz','mac_tissue.nii.gz'); go(N+'supplemental_masks/NMT_v2.0_sym_ventricles.nii.gz','mac_vent.nii.gz'); go(N+'supplemental_masks/NMT_v2.0_sym_cerebellum_mask.nii.gz','mac_cb.nii.gz')
