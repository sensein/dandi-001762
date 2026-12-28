"""HOMBA basal ganglia on the LINC template.

Way: Mac25Rhesus (whole head) -> NMT v2 with head (own registration) -> LINC template (published transform).
At the end it compares each region with the most similar one of SARM.

homba3d.py        with NMT v2.1, for the label store (step 10)  -> ../out/template/v21/
homba3d.py 2.0    with NMT v2.0, for the older maps (step 3)    -> ../out/template/
"""
import sys

import ants
import numpy as np
import pandas as pd

version = sys.argv[1] if len(sys.argv) > 1 else '2.1'
BICAN = '../templates/bican/'
LINC = '../templates/linc/dandi/'
if version == '2.1':
    package = '../templates/nmt/v2.1/NMT_v2.1_sym/'
    out = '../out/template/v21/'
else:
    package = '../templates/nmt/NMT_v2.0_sym/'
    out = '../out/template/'
nmt_file = f'{package}NMT_v{version}_sym/NMT_v{version}_sym.nii.gz'
macaque25_file = BICAN + 'templates/hmba-adult-rhesusmacaque-mri-template/2025/template_160.nii.gz'
homba_file = BICAN + 'annotation-sets/hmba-adult-rhesusmacaque-homba-annotation/2025/annotations_compressed_160.nii.gz'

nmt = ants.image_read(nmt_file)
macaque25 = ants.image_read(macaque25_file)
homba = ants.image_read(homba_file)
nmt_half = ants.resample_image(nmt, (.5,) * 3, False, 0)
macaque25_half = ants.resample_image(macaque25, (.5,) * 3, False, 0)
fit = ants.registration(nmt_half, macaque25_half, 'antsRegistrationSyN[s]', random_seed=1, outprefix='/dev/shm/hb_')

linc = ants.image_read(LINC + 'template_res-250um_desc-MSME_T2w.nii.gz')
transforms = [LINC + 'template_from-NMT2sym_to-template_xfm.nii.gz'] + fit['fwdtransforms']
homba_in_linc = ants.apply_transforms(linc, homba, transforms, interpolator='genericLabel')
ants.image_write(homba_in_linc, out + 'HOMBA_BG.nii.gz')
ants.image_write(ants.apply_transforms(linc, macaque25, transforms), out + 'Mac25_in_template.nii.gz')

regions = homba_in_linc.numpy().round().astype(int)
sarm = np.rint(ants.image_read(out + 'SARM_5.nii.gz').numpy()).astype(int)
homba_names = pd.read_csv(BICAN + 'terminologies/hmba-mammalian-homba-terminology/2025/terminology.csv')
homba_names = homba_names.set_index('annotation_value')['name']
sarm_names = pd.read_csv(package + 'tables_SARM/SARM_key_5.txt', sep='\t')
sarm_names = sarm_names.set_index('Index')['Full_Name']
for number in np.unique(regions)[1:]:
    here = regions == number
    counts = np.bincount(sarm[here])
    counts[0] = 0
    best = int(counts.argmax())
    overlap = 2 * (here & (sarm == best)).sum() / (here.sum() + (sarm == best).sum())
    print(number, homba_names.get(number), here.sum(), '| best SARM', sarm_names.get(best), 'dice', round(overlap, 2))
