"""HOMBA basal ganglia (Mac25Rhesus, whole head) -> NMT v2 with head -> LINC template (published step). Own registration; compared with SARM. Names come from the SARM key of NMT 2.1 (before: from regions.tsv, which a later step writes)."""
import ants,numpy as np
B='../templates/bican/'; T='../templates/linc/dandi/'; O='../out/template/'; N='../templates/nmt/v2.1/NMT_v2.1_sym/NMT_v2.1_sym/'
f=ants.image_read(N+'NMT_v2.1_sym.nii.gz'); m=ants.image_read(B+'templates/hmba-adult-rhesusmacaque-mri-template/2025/template_160.nii.gz'); a=ants.image_read(B+'annotation-sets/hmba-adult-rhesusmacaque-homba-annotation/2025/annotations_compressed_160.nii.gz')
f2,m2=ants.resample_image(f,(.5,)*3,False,0),ants.resample_image(m,(.5,)*3,False,0); r=ants.registration(f2,m2,'antsRegistrationSyN[s]',random_seed=1,outprefix='/dev/shm/hb_')
ref=ants.image_read(T+'template_res-250um_desc-MSME_T2w.nii.gz'); X=[T+'template_from-NMT2sym_to-template_xfm.nii.gz']+r['fwdtransforms']; l=ants.apply_transforms(ref,a,X,interpolator='genericLabel'); ants.image_write(l,O+'v21/HOMBA_BG.nii.gz'); ants.image_write(ants.apply_transforms(ref,m,X),O+'v21/Mac25_in_template.nii.gz')
l=l.numpy().round().astype(int); s=np.rint(ants.image_read(O+'v21/SARM_5.nii.gz').numpy()).astype(int); import pandas as pd; h=pd.read_csv(B+'terminologies/hmba-mammalian-homba-terminology/2025/terminology.csv').set_index('annotation_value')['name']; q=pd.read_csv('../templates/nmt/v2.1/NMT_v2.1_sym/tables_SARM/SARM_key_5.txt',sep='\t').set_index('Index')['Full_Name'].str.replace('SL_','')
for k in np.unique(l)[1:]:
    v=l==k; c=np.bincount(s[v]); c[0]=0; j=int(c.argmax()); print(k,h.get(k),v.sum(),'| best SARM',q.get(j),'dice',round(2*(v&(s==j)).sum()/(v.sum()+(s==j).sum()),2))
