# JPEG 2000 to OME-Zarr with JPEG XL

`slide.py` turns one `.jp2` file into one OME-Zarr 0.5 store and checks the result. `bids/to_v06.py` changes the metadata of the finished study to 0.6.

| Setting | Value |
|---|---|
| Codec | JPEG XL, effort 7, all levels |
| Distance | 0.55 bright field; 0.35 dark field; 0.3 for the 7 files that are lossless in JPEG 2000 |
| Chunks, shards | 512 x 512, 8192 x 8192, three colors together. `bids/repack.py` puts all chunks of a level into one shard for the upload |
| Levels | the wavelet levels of the JPEG 2000 file, down to 512 pixels or less |

## Run

```bash
pip install -r requirements.txt ./codec      # Python 3.12; OpenJPEG 2.5.4 on the PATH
export STACK_DIR=/path/to/data
python tables.py                             # once: info/manifest.tsv and info/images.tsv
python slide.py 0 --settings ../settings/001762.json     # row 0 of info/manifest.tsv; 0 to 252 for all
```

On a Slurm cluster, use an array job over the row numbers with 16 cores and 48 GB each; add the partition of your site. Very large dark-field files may need more memory: OpenJPEG takes about 35 GB for a tile above 1.2 gigapixels.

```bash
sbatch --array=0-252 --cpus-per-task=16 --mem=48G --requeue --wrap 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python slide.py $SLURM_ARRAY_TASK_ID --settings ../settings/001762.json'
```

A job that was stopped can start again: it keeps the finished shards. A store gets its final name only after all checks have run.

**The pixel size is never guessed.** The script stops if a file states another size than the [settings](../settings/README.md), or none at all. For seven files of MR243 without a size, the settings give one, with the reason; these images are marked `pixel_size_assumed`.

## Checks, in `omezarr/checks/<slide>.json`

- Every chunk is decoded again.
- Up to 16 random tissue regions are compared with the `.jp2`: PSNR, SSIMULACRA2, sharpness, color shift. **These are reported, not judged:** there is no limit that stops a slide.
- SHA-256 of every file.

## Files

| File | What it does |
|---|---|
| `tables.py` | reads size, pixel size, compression and scanner facts from the files |
| `slide.py` | conversion and check |
| `settings.py`, `test_settings.py` | reads the settings file; stops if something is missing |
| `j2kinfo.py` | reads the headers |
| `jp2window.py`, `fastwin.py` | read a window without decoding a whole tile |
| `quality.py` | quality measures |
| `codec/` | small package that adds the codec `jpegxl` to zarr-python 3 |

## Can it be repeated?

Three slides were converted again with these files. Two were identical in every byte. In the third, 13 of 886 chunks in five shards differed by at most 2 of 255 gray levels, with the same score in all check regions. The first run was on another computer; the encoder may give slightly different results on other processors.
