"""Atlases of NMT 2.1 (CHARM, SARM, ARM = both) and D99 v2 -> LINC template (0.25 mm). NMT by the published LINC transform (the NMT image of 2.1 is identical to 2.0); D99 by our own registration of its template to NMT 2.1. Right-side values (+500) are folded back: side is separate data."""
import ants,numpy as np,os,sys,pandas as pd
N='../templates/nmt/v2.1/NMT_v2.1_sym/NMT_v2.1_sym/'; T='../templates/linc/dandi/'; O='../out/template/v21/'; DD='../templates/d99v2/D99_v2.0_dist/'; os.makedirs(O,exist_ok=True); rd=ants.image_read
def d3(im): return ants.slice_image(im,3,0) if im.dimension==4 else im
ref=rd(T+'template_res-250um_desc-MSME_T2w.nii.gz'); X=T+'template_from-NMT2sym_to-template_xfm.nii.gz'
def fold(a): a=np.rint(a).astype(int); return np.where((a%1000)>=500,a-500,a)
def put(im,f,out): ants.image_write(ants.apply_transforms(ref,im,f,interpolator='genericLabel'),O+out)
if 'nmt' in sys.argv:
    v={}
    for at in('CHARM','SARM','ARM'):
        for l in range(1,7):
            im=d3(rd(N+f'supplemental_{at}/{at}_{l}_in_NMT_v2.1_sym.nii.gz')); a=fold(im.numpy()); v[at,l]=a; put(im.new_image_like(a.astype(np.float32)),[X],f'{at}_{l}.nii.gz'); print(at,l,len(np.unique(a))-1)
    c=np.where(v['SARM',6]>0,v['SARM',6],v['CHARM',6]); print('ARM level 6 equals CHARM + SARM except',int((c!=v['ARM',6]).sum()),'voxels; both have a label in',int(((v['SARM',6]>0)&(v['CHARM',6]>0)).sum()))
    for n,o in(('NMT_v2.1_sym_segmentation','tissue'),('supplemental_masks/NMT_v2.1_sym_cerebellum_mask','cerebellum'),('supplemental_masks/NMT_v2.1_sym_ventricles','ventricles')): put(d3(rd(N+n+'.nii.gz')),[X],o+'.nii.gz')
if 'd99' in sys.argv:
    f=d3(rd(N+'NMT_v2.1_sym_SS.nii.gz')); m=rd(DD+'D99_template.nii.gz'); a=rd(DD+'D99_atlas_v2.0.nii.gz'); h=lambda x:ants.resample_image(x,(.35,)*3,False,0)
    r=ants.registration(h(f),h(m),'antsRegistrationSyN[s]',random_seed=1,outprefix=O+'d99_to_nmt_'); w=r['fwdtransforms']; put(a,[X]+w,'D99.nii.gz'); ants.image_write(ants.apply_transforms(ref,m,[X]+w),O+'D99_template_in_LINC.nii.gz')
    k=pd.read_csv(DD+'D99_v2.0_labels_semicolon.txt',sep=';',header=None); q=np.rint(rd(O+'D99.nii.gz').numpy()).astype(int); print('D99 labels in LINC',len(np.unique(q))-1,'of',len(k)); s=np.rint(rd(O+'SARM_6.nii.gz').numpy()).astype(int); sk=pd.read_csv('../templates/nmt/v2.1/NMT_v2.1_sym/tables_SARM/SARM_key_6.txt',sep='\t').set_index('Index').Full_Name
    for v_ in k[0].head(40):
        z=q==v_
        if z.any(): b=np.bincount(s[z],minlength=1900); b[0]=0; j=int(b.argmax()); print(v_,k.set_index(0)[2][v_],int(z.sum()),'| best SARM',sk.get(j),'dice',round(2*(z&(s==j)).sum()/(z.sum()+(s==j).sum()),2))
