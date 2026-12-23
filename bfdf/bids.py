"""Step 4: the derivative dataset with one transform file per pair, and a table with quality and error of every pair.
python bids.py NAMES.tsv  ->  out/bids/     NAMES.tsv: table of old and new names from ../bids/make_bids.py"""
import csv
import json
import os
import sys

import cv2
import numpy as np

from common import OUT, UM_BF, UM_DF, inv, rel

VERSION = '0.2.0'
SUB = 'sub-MR243/micr'
names = {r['old_name']: r['new_path'].split('/')[-1] for r in csv.DictReader(open(sys.argv[1]), delimiter='\t')}
D = f'{OUT}/bids'
os.makedirs(f'{D}/{SUB}', exist_ok=True)


def rounded(T, n=8):
    return [[round(float(v), n) for v in r] for r in T]


def um(T, a, b):
    return np.c_[T[:, :2] * b / a, T[:, 2] * b]


def yx(T):
    return np.array([[T[1, 1], T[1, 0], T[1, 2]], [T[0, 1], T[0, 0], T[0, 2]]])


def forms(T):
    I = inv(T)
    n = yx(I) * [UM_BF / UM_DF, UM_BF / UM_DF, 1]   # Neuroglancer: linear part in physical units, shift in output pixels
    return dict(AffineMicrometer=rounded(um(T, UM_BF, UM_DF)), InverseAffineMicrometer=rounded(um(I, UM_DF, UM_BF)), AffinePixel=rounded(T), InverseAffinePixel=rounded(I),
                NeuroglancerMatrixDarkFieldSource=rounded([[1, 0, 0, 0], [0, *n[0]], [0, *n[1]]]),
                OMEZarr06Affine=rounded([[1, 0, 0, 0], [0, *yx(um(T, UM_BF, UM_DF))[0]], [0, *yx(um(T, UM_BF, UM_DF))[1]]]))


def border(b, n):
    """straight line a x + b y = c between two parts, in bright-field pixels, and the share of tissue on the wrong side"""
    from scipy.optimize import linprog
    M = cv2.imread(f'{OUT}/parts/{b}.png', 0)
    p = [np.argwhere(M == v)[:, ::-1] * 64. for v in (1, 2)]
    s = [q[np.random.default_rng(0).choice(len(q), min(1500, len(q)), replace=False)] / 1e5 for q in p]
    A = np.vstack([np.c_[s[0], -np.ones(len(s[0])), -np.eye(len(s[0]), len(s[0]) + len(s[1]))], np.c_[-s[1], np.ones(len(s[1])), -np.eye(len(s[1]), len(s[0]) + len(s[1]), k=len(s[0]))]])
    r = linprog(np.r_[0, 0, 0, np.ones(len(s[0]) + len(s[1]))], A, -np.ones(len(A)) * .001, bounds=[(-1, 1)] * 2 + [(None, None)] + [(0, None)] * (len(s[0]) + len(s[1])))
    a, c = r.x[:2], r.x[2] * 1e5
    wrong = (p[0] @ a > c).sum() + (p[1] @ a <= c).sum()
    return dict(a=float(a[0]), b=float(a[1]), c=float(c)), float(wrong / (len(p[0]) + len(p[1])))


R = json.load(open(OUT + '/fit.json'))
QUALITY = {'good': '90 % of the checked places are within 5 pixels.',
           'good by halves': 'The same, but only with the transform of each half (Parts). The transform of the whole slide is rough.',
           'less exact': 'One transform fits the whole slide with a larger error; see p90_px.',
           'left half of the image only': 'Only the left half of the image has a transform.',
           'good outside the scan fault': 'Good, except in the area ScanFault, where the dark-field scan is displaced.'}
table, special = [], []
for r in R:
    b, d, q = names[rel(r['bf'])], names[rel(r['df'])], r['quality']
    f = b.replace('_BF.ome.zarr', '') + '_from-BF_to-DF_mode-image_xfm.json'
    w = r['rows'][0]
    j = dict(Description='Affine transform from the bright-field to the dark-field image of the same tissue. Computed from the images.',
             Quality=q, QualityNote=QUALITY[q],
             Direction='AffineMicrometer and AffinePixel take a point (x, y) of the bright-field image and give the same tissue point in the dark-field image: [xD, yD] = M [xB, yB] + t, with the rows [m11, m12, t1], [m21, m22, t2].',
             PixelCenter='Whole-number pixels are pixel centers; the center of the first pixel is (0, 0). Micrometers are pixel number times pixel size, as in the OME-Zarr images.',
             SourceImage=f'bids:raw:{SUB}/{b}', TargetImage=f'bids:raw:{SUB}/{d}', SourcePixelSizeMicrometer=UM_BF, TargetPixelSizeMicrometer=UM_DF, TransformType=w['kind'])
    show = [w] if q != 'left half of the image only' else []
    if show:
        j.update(**forms(np.array(w['bf_to_df_px'])), ErrorOnUnusedWindows=w['error'], WindowsUsed=w['windows'], WindowsMeasured=r['windows_measured'])
    if len(r['rows']) > 1:
        assert len(r['rows']) == 3
        line, wrong = border(r['bf'], 2)
        assert wrong < .01, (r['bf'], wrong)
        halves = [h for h in r['rows'][1:] if h['good'] or q != 'left half of the image only']
        show += halves
        j['PartsNote'] = 'The two halves of the tissue lie slightly differently in the two scans. For work at full zoom use the transform of the half; a point (x, y) of the bright-field image is in the image-left part if a x + b y <= c in PartsBorder.'
        j['PartsBorderUnits'] = 'x, y and c: full-resolution pixels of the bright-field image; a and b: no unit'
        j['PartsBorder'] = {k: round(v, 6) for k, v in line.items()}
        j['Parts'] = {h['part']: dict(**forms(np.array(h['bf_to_df_px'])), ErrorOnUnusedWindows=h['error'], WindowsUsed=h['windows']) for h in halves}
    if q == 'good by halves':
        j['WholeSlideNote'] = 'The transform for the whole slide is only a rough one here; use Parts.'
    if q == 'left half of the image only':
        e = r['rows'][2]['error']
        j['PartsWithoutTransform'] = {'image-right': f"One transform does not fit the right half of the image: a strip along the midline lies differently from the rest in the two scans. With one transform, 10 % of the places are more than {e['p90_px']:.0f} pixels off, at most {e['max_px']:.0f}."}
    if r['scan_fault']:
        x = r['scan_fault']
        j['ScanFault'] = dict(Description='The dark-field scan has a stitching fault: a block of it is displaced. The transform does not hold in this area. All other tissue is good.',
                              BrightFieldPixelXAbove=x['x_above'], BrightFieldPixelYBelow=x['y_below'], DarkFieldShiftPixel=x['shift_px'])
    json.dump(j, open(f'{D}/{SUB}/{f}', 'w'), indent=1)
    for h in show:
        table.append(dict(filename=f'{SUB}/{f}', part=h['part'], quality=q, median_px=h['error']['median_px'], p90_px=h['error']['p90_px'], max_px=h['error']['max_px'], median_um=h['error']['median_um'], p90_um=h['error']['p90_um'], windows=h['windows']))
    if q not in ('good', 'good by halves'):
        special.append((f, q, show[0]['error']))
with open(f'{D}/transforms.tsv', 'w') as f:
    t = csv.DictWriter(f, table[0], delimiter='\t', lineterminator='\n')
    t.writeheader()
    t.writerows(table)
json.dump(dict(filename=dict(Description='Transform file.'), part=dict(Description='Whole slide, or the left or right half of the image.'), quality=dict(Description='Quality of the pair.', Levels=QUALITY),
               median_px=dict(Description='Half of the places that were not used for the fit are within this distance. Full-resolution dark-field pixels.', Units='pixel'),
               p90_px=dict(Description='90 % of these places are within this distance.', Units='pixel'), max_px=dict(Description='Largest distance.', Units='pixel'),
               median_um=dict(Description='As median_px.', Units='um'), p90_um=dict(Description='As p90_px.', Units='um'), windows=dict(Description='Number of image windows used for the final fit.')), open(f'{D}/transforms.json', 'w'), indent=1)
json.dump(dict(Name='Bright field to dark field transforms', BIDSVersion='1.11.2', DatasetType='derivative', License='CC-BY-4.0',
               GeneratedBy=[dict(Name='bfdf', Version=VERSION, Description='Affine transforms from matched image windows.', CodeURL='https://github.com/sensein/dandi-001762/tree/main/bfdf')],
               SourceDatasets=[dict(URL='../../rawbids/')], DatasetLinks=dict(raw='../../rawbids/')), open(f'{D}/dataset_description.json', 'w'), indent=1)
open(f'{D}/.bidsignore', 'w').write('*_xfm.json\ntransforms.tsv\ntransforms.json\n')   # BIDS has no rule for these files yet
good = [r for r in R if r['quality'].startswith('good')]
halves = [r for r in R if r['quality'] == 'good by halves']
rough = [r['rows'][0]['error']['p90_px'] for r in halves]
med = [np.average([h['error']['median_px'] for h in (r['rows'][1:] if r['quality'] == 'good by halves' else r['rows'][:1])]) for r in good]
lines = '\n'.join(f"| `{f.split('_from-')[0]}` | {q} | {e['median_px']} | {e['p90_px']} |" for f, q, e in special)
fault = next(r['scan_fault'] for r in R if r['scan_fault'])
open(f'{D}/README.md', 'w').write(f"""# Bright field to dark field

The tracer sections were scanned twice, in bright field and in dark field. Each file here holds the transform that brings the two images of the same tissue together. The pixels of the images are not changed.

- {len(R)} transform files, one for each bright-field image that has a dark-field image. Section 13 and the loose pieces of sections 73 and 74 have several bright-field images for one dark-field image.
- Section 24 has two bright-field scans. Section 29 has no dark-field image, and section 23 has no bright-field image.
- **Error:** checked at places that were not used for the fit. `transforms.tsv` lists it for every pair, with a word for the quality. In the typical good pair, half of these places are within {np.median(med):.1f} pixels ({np.median(med) * UM_DF:.1f} um). In {len(good)} of the {len(R)} pairs, 90 % are within 5 pixels (2.2 um). In {len(halves)} of them this holds only with the transform of each half (`good by halves` in `transforms.tsv`); with the transform of the whole slide it is {min(rough):.0f} to {max(rough):.0f} pixels. In section 16 it holds only outside the scan fault.
- **Two halves:** in some sections the two hemispheres lie differently in the two scans, by up to about 35 pixels. Those files also have one transform for each half, in `Parts`.
- **What remains** comes in blocks and strips that look like the seams of the scanner. One transform per slide cannot remove it.
- **The transforms are automatic, and no person has checked them.** Pairs that a person checks later will be named here.

## Pairs with a limit

| Transform | Quality | Half within (pixels) | 90 % within (pixels) |
|---|---|---|---|
{lines}

- **Section 53:** only the left half of the image has a transform. In the right half of the image, a strip along the midline lies differently from the rest in the two scans, so one transform does not fit.
- **Section 16:** the dark-field scan has a fault. The block at the top right is displaced by {np.hypot(*fault['shift_px']):.0f} pixels ({np.hypot(*fault['shift_px']) * UM_DF:.0f} um), and the transform does not hold there. `ScanFault` in the file gives the area.

## Fields

`AffineMicrometer` and `AffinePixel` go from bright field to dark field, `InverseAffine...` go back. `Direction` and `PixelCenter` say exactly how. `NeuroglancerMatrixDarkFieldSource` is the `matrix` of the source transform (axes c, y, x) that shows the dark-field image on the bright-field image, with the bright-field pixel size as `outputDimensions`. It was made for the files of version 0.1.0. Neuroglancer now takes the transform from the metadata of the bright-field image, so do not use this matrix as well. `OMEZarr06Affine` is the matrix (axes c, y, x, micrometers) that is also in the metadata of the bright-field image and, for the axes y and x, of its region maps.

## What is only here

The images hold one transform for the whole slide. Only this folder has the errors and quality words, the transforms of the two halves (`Parts`), the area of the scan fault in section 16, and the transform of section 53, which holds for the left half only. For work at full zoom use `Parts` where it exists.
""")
print(len(R), 'files;', {q: sum(r['quality'] == q for r in R) for q in QUALITY})
