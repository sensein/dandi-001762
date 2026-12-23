# dandi-001762

Scripts for [DANDI:001762](https://dandiarchive.org/dandiset/001762): microscope images of Nissl and tracer sections of one rhesus macaque, MR243, as OME-Zarr in a BIDS study.

This repository has no image data.

## Steps, in this order

| Step | Folder | Result |
|---|---|---|
| 1. Read the facts from the JPEG 2000 files | [convert](convert) `tables.py` | `info/manifest.tsv`, `info/images.tsv` |
| 2. Convert each file and check it | [convert](convert) `slide.py` | `omezarr/`, one store and one check file per slide |
| 3. Align bright field with dark field | [bfdf](bfdf) | transforms |
| 4. Place the sections in a template and carry over the atlas regions | [atlas](atlas) | order of the sections, region maps |
| 5. Build the BIDS study | [bids](bids) `make_bids.py` | the folder that is uploaded |
| 6. Write the metadata as OME-Zarr 0.6, with the transforms, and check them | [bids](bids) `to_v06.py`, `check_v06.py` | a second study folder with the same pixel files |
| 7. Put each level into one file, and compare every chunk | [bids](bids) `repack.py` | a third study folder: 2,162 pixel files for the images instead of 29,464 |
| 8. Check it and write the checksum lists | [bids](bids) `check_study.py` | `sha256sums.txt`, `zarr_checksums.tsv` |
| 9. Show what the upload changes, upload it and compare | [bids](bids) `changes.py`, `upload.py`, `replace.py` | the dandiset |

## Folders

All scripts find the data through one environment variable:

```bash
export STACK_DIR=/path/to/data
```

| In `$STACK_DIR` | Content |
|---|---|
| `original/<series>/*.jp2` | the JPEG 2000 files; not public |
| `info/` | tables of step 1 |
| `omezarr/` | converted slides and `checks/` |
| `atlas/out/bids/`, `bfdf/out/bids/` | finished derivative datasets of steps 3 and 4 |

Each folder has a README with the commands and the versions that were used.

## License

Scripts: Apache-2.0. Data: see the dandiset.
