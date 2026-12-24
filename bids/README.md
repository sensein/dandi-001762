# BIDS study for DANDI:001762

`make_bids.py` builds the folder that is uploaded: names, side files, tables, README files. Stores are hard-linked, so **never edit a store inside the study folder**.

## Run

```bash
export STACK_DIR=/path/to/data
python make_bids.py OUT --part bfdf=$STACK_DIR/bfdf/out/bids --part atlas=$STACK_DIR/atlas/out/bids
```

- Leave out a `--part` that is not finished. The README of the study names only the parts that are there.
- `--partial` takes only the slides that are converted. `--stubs` makes all 253 names with empty stores, to check names and tables. **Never upload a study made with `--stubs`.**
- The build stops if a slide is missing, or if its size, pixel size, checksum of the source or JPEG XL setting is not the expected one.

## OME-Zarr 0.6

The stores of `convert/` have OME-Zarr 0.5 metadata. `to_v06.py` makes a second study folder with 0.6 metadata: new `zarr.json` files for the groups, hard links for everything else. No pixel is read or written.

```bash
python to_v06.py OUT OUT06                   # --text FOLDER replaces README files and other texts
python check_study.py OUT06 names.tsv CHECKS06
pip install numpy jsonschema referencing
python check_v06.py OUT OUT06 ngff-spec/schemas --lists CHECKS CHECKS06      # schemas: github.com/ome/ngff-spec, tag 0.6
```

- Every image has the coordinate system `physical`, in micrometers, as before.
- **100 bright-field images also hold the affine transform to their dark-field image.** They open in the position of the dark-field image if the viewer uses the transform. Their region maps hold the same transform.
- Some readers ignore it and show the image as it was scanned: napari-ome-zarr 0.11.0 and `Reader` of ome-zarr 0.21.0. ome-zarr-models 1.9.1 and `OMEZarrMultiscale` of ome-zarr give the transform, but do not apply it.
- Do not edit a file in OUT06 in place. It would change OUT too.

## One file for each level

`repack.py` puts all compressed chunks of a level into one shard, so an image has one pixel file for each level. No pixel is decoded, and every chunk keeps its bytes. The largest file has 1.8 GB; S3 takes up to 5 GB in one upload.

```bash
python repack.py OUT06 PACKED                # --text FOLDER replaces README files and other texts
python repack.py OUT06 PACKED --check        # SHA-256 of every chunk, in both folders
python check_study.py PACKED names.tsv CHECKS_PACKED --packed
```

- A viewer reads the index of a level once, by a range request: 16 bytes for each chunk, 810 KB for level 0 of the largest image.
- The region maps have one shard for each level already.
- PACKED has hard links to OUT06, so do not edit a file there.

## Check before an upload

```bash
pip install 'dandi[zarr]==0.86.0' bids-validator-deno==3.1.1 ../convert/codec
bids-validator-deno OUT
bids-validator-deno OUT/rawbids      # by itself: the check of the study does not look inside rawbids
python statements.py OUT             # every sentence of the README files has a source in statements.tsv
dandi validate OUT                   # OUT needs a dandiset.yaml
python check_study.py OUT names.tsv CHECKS    # reads every file: images, checksums, private strings
```

Without the package in `convert/codec`, `dandi` can't open the images and refuses them.

## Work in progress

`NOTICE` in `make_bids.py` is the first line of the study README, of `rawbids/README.md` and of the DANDI description. For a published version, set it to `''` and run both scripts again.

## Names

`plan()` in `make_bids.py` holds all rules, with one line for each exception. `make_bids.py --names names.tsv` writes the table of old and new names.

## Derivative datasets of `bfdf/` and `atlas/`

Each is a folder with `dataset_description.json` (`Name`, `BIDSVersion` 1.11.2, `DatasetType` derivative, `License`, `GeneratedBy` with `Version` and `CodeURL`, `SourceDatasets` with `../../rawbids/`), a `README.md`, and files under `sub-MR243/micr/`. The build adds the authors and the funding.

Names repeat the sample, stain, run and chunk of the image. Tracer files that belong to one of the two modes say so with `acq-BF` or `acq-DF`:

```
sub-MR243_sample-c19s13_stain-FS_chunk-02_from-BF_to-DF_mode-image_xfm.json
sub-MR243_sample-c19s13_acq-BF_stain-FS_chunk-02_seg-CHARMSARM_dseg.ome.zarr
sub-MR243_sample-c09s12_stain-nissl_seg-CHARMSARM_dseg.ome.zarr
```

The build stops if a name has no image. `atlas/out/bids/stack.tsv` (columns `slide`, `depth_mm`, `depth_sd_mm`) gives the positions for `derivatives/stack/`.

## Upload

The dandiset is open: **every file is public as soon as it is there.** `upload.py` does all steps and can be started again after a stop with the same command. Files that are already there and right are skipped.

| Step | What it does |
|---|---|
| `ready` | the repository is public and has the tag of this version, the codec works, contact and token are set, the checksum lists belong to this study |
| `people` | authors and funders on the page, with "Upload in progress; not all files are here yet." |
| `small` | writes `dandiset.yaml` into the study, sends README files, tables and JSON files |
| `first` | sends the image of the README example, opens it from DANDI and compares the pixels |
| `rest` | sends everything else, never with `--sync` |
| `compare` | number, sizes and checksums of all items on DANDI against the lists; goes on if for some items only the checksum is not computed yet |
| `page` | the full text of the page; refused as long as DANDI does not hold everything |

```bash
export STACK_DIR=... CONTACT_EMAIL=... DANDI_TOKEN_FILE=...    # the file holds the token and nothing else
python upload.py OUT CHECKS                  # checks and plan; sends nothing
python upload.py OUT CHECKS --go             # everything; --until first stops after the test image
```

`CHECKS` is a folder with `sha256sums.txt` (every file) and `zarr_checksums.tsv` (path, dandi_zarr_checksum, files, bytes for each OME-Zarr), made by `check_study.py`. Make them again after each build. Use the environment of "Check before an upload", with `pip install fsspec aiohttp`. As a batch job, 8 cores and 16 GB are enough. Remove `dandiset.yaml` from the study only after the upload.

### New version of a dandiset that is already there

`upload.py` sends only what is new or different. Inside an OME-Zarr, `dandi` compares the MD5 of every file and leaves equal files alone. Look first at what would change:

```bash
python changes.py OUT06 changes.tsv --before OUT --page CHECKS/page/dandiset_metadata_proposed.json
```

`OUT` is the study of the last upload. The script sends nothing. It stops with an error if a pixel file would change, if a file would be deleted, or if somebody else changed a file or the page. Run it again right before the upload.

If the shards change too, use `changes.py ... --packed` and `upload.py PACKED CHECKS_PACKED --before OUT06 --go`. `replace.py` then sends each level in this order: new shards, first shard, `zarr.json`. Old shards are deleted at the end. A level is broken only between its first shard and its `zarr.json`. `--one IMAGE` does this for one image and stops. A page that was open before must be loaded again.

**Checksum not computed yet.** DANDI computes size and checksum of an image in a background task after the upload; its files can be read all the time. The task can start an hour later. Until it is done, the scripts compare size and MD5 of every file, say "checksum not computed yet" and go on. A checksum that is there and differs is an error. At the end, run `python remote.py STUDY CHECKS` until it says "Complete.": only then all checksums are there and right. The step `page` waits for this too: start it again then.

**The way back.** Shards: `replace.py OUT06 PACKED CHECKS06 --go`, then `upload.py` with OUT06. Metadata only: keep the old files that `changes.tsv` lists:

```bash
tail -n +2 changes.tsv | cut -f3 | tar -czf metadata_old.tar.gz -C OUT -T -
tar --unlink-first -xzf metadata_old.tar.gz -C OUT06          # makes the old study again; --unlink-first because of the hard links
```

`upload.py` then sends the old metadata of the OME-Zarr. The single files are older than those on DANDI, so `refresh` skips them. Send them with `dandi upload --existing overwrite FILES`.

## DANDI page

```bash
export CONTACT_EMAIL=...                        # address of the contact person
python dandi_metadata.py OUT upload             # writes the proposal and the differences from the page; sends nothing
export DANDI_API_KEY=...
python dandi_metadata.py OUT upload --checks CHECKS --apply     # shows the differences, sends them, reads the page again and compares
```

**Before the upload**, `python dandi_metadata.py --people-only upload [--apply]` works without a study. It changes only the authors and funders, and puts the notice and "Upload in progress" in front of the present description.

**Allineate.** `ALLINEATE_OPENS` in `dandi_metadata.py` says whether https://sensein.group/allineate/ can open these files. Set it to `True` only after this check on the public page, not on a test copy: open one Nissl, one bright-field and one dark-field slide from the DANDI archive, zoom in to full resolution, and compare the colors with the README example in Python.

The full run changes only name, description, contributors, subject, keywords and related resources. The numbers in the description are counted in `OUT`. `--apply` stops if a slide or a part is missing, if DANDI does not hold the whole study, if somebody changed the page in the meantime, or if the contact or the token is not set. The scripts repository is listed only when it is public.
