# Bright field to dark field

The tracer sections were scanned twice. These scripts find, for each pair, the affine transform that brings cells, vessels and fibers of the two images onto each other at full resolution. No image is resampled or changed.

## Run

```bash
pip install -r requirements.txt           # Python 3.12; OpenJPEG 2.5.4 on the PATH
export STACK_DIR=/path/to/data            # needs original/ and info/images.tsv
python coarse.py 32                       # 1. whole-slide start at 1/64
python measure.py 32                      # 2. local shifts at full resolution; or: measure.py 32 s12n:s12nDF ...
python fit.py 8                           # 3. transforms, errors, parts -> bfdf/out/fit.json
python bids.py names.tsv                  # 4. derivative dataset -> bfdf/out/bids/
python known_case.py 16                   # test on a known answer
```

The number is the count of worker processes. `names.tsv` comes from `../bids/make_bids.py --names names.tsv`. With 32 cores and 120 GB, step 2 takes about 10 to 100 seconds for a pair; pairs are independent, so several jobs can share the list. Temporary files go to `BFDF_TMP` (default `/dev/shm`).

## Method

1. **Start.** Edge pictures at 1/64, all 8 orientations and small angles, best correlation.
2. **Local shifts.** A grid of 512 x 512 windows on tissue. Dark label on light ground and bright label on dark ground have opposite contrast, so two features are used: the size of the edges, and the fine structure with the bright field turned to negative. A window counts only if both agree within 1.5 pixels and its neighbors agree with it.
3. **Fit.** Four kinds of transform are compared: rotation and shift with the known pixel sizes, rigid, similarity, affine. The simplest one that is as good as the affine is taken. If the tissue lies in separate parts, one affine per part is added where it is clearly better.
4. **Error.** The windows are split into a checkerboard of blocks, and each color is judged by a fit on the other. `good` means that 90 % of these windows are within 5 pixels (2.2 um). This limit was set after the first results were seen, so every pair is published with its error and a word for its quality. Only a half or an area where one transform does not hold gets none.

## Rules for single slides

- The bright-field file named 23 shows section 24, so it is paired with dark field 24.
- Loose pieces (73, 74) are tried on all three dark-field images of loose pieces.
- Three of the five files without metadata (73a, 73e, 73f) are turned by 180 or 90 degrees. All five are tried at all angles.
- The dark-field scan of section 16 has a stitching fault: the block at the top right is displaced by 116 pixels. `FAULT` in `fit.py` keeps it out of the fit.
- In section 53 only the left half of the image has a transform.
- In all pairs, one image axis is about 0.1 % longer than the pixel sizes say. This is why a rigid transform is not enough.

## Files

| File | What it does |
|---|---|
| `common.py` | reading, geometry, fits |
| `coarse.py`, `measure.py`, `fit.py`, `bids.py` | the four steps |
| `known_case.py` | moves a slide by a known transform and finds it again |
