# Atlas regions on the sections

Places each section in the LINC macaque template and carries atlas regions onto the slides. **No person checked the regions.** What may be published is decided by the rules in [RULE.md](RULE.md).

## Set up

```bash
export STACK_DIR=/path/to/data
export OPENJPEG=/path/to/openjpeg        # folder with bin/opj_decompress
export BIDS_TOOLS=/path/to/this/repository/bids
mkdir -p $STACK_DIR/atlas && cp -r "$PWD" $STACK_DIR/atlas/scripts && cd $STACK_DIR/atlas/scripts   # a copy, not a link: the scripts write to ../out
uv venv ../env && uv pip install -p ../env -r requirements.txt
bash get_templates.sh
mkdir -p ../out/{pose,look,fig,v2,marks,marks2,maps,template/v21,bfdf_public}
```

Run all steps from this folder: they read and write `../out`, `../reduced` and `../templates`. Steps marked GPU need CUDA. `publish.py` needs `bfdf/out/final.pkl` from the step that aligns bright and dark field.

## Steps, in this order

| Step | Command | What it does |
|---|---|---|
| 1 | `reduce.py 10` | slides at 1/64 and 1/128 size |
| 2 | `masks.py`, `bf2df.py`, `pieces.py` | tissue, single pieces, gray and white contrast |
| 3 | `prep_template.py`, `combine.py`, `homba3d.py 2.0` | atlases in the frame of the LINC template |
| 4 | `poseg.py ../out/pose/c1.npz 1.0 15,0 20,0 25,0`, `nf.py` (GPU) | search for the cutting plane; order from Nissl against tracer |
| 5 | `fine.py C H` (GPU), `place.py`, `affine2d.py` (GPU) | position of every section with its uncertainty |
| 6 | `vol3d.py`, `coherent.py` (GPU), `vol3d.py affc volc` | one volume of this brain from its own sections |
| 7 | `warp3d.py linc volc lincD`, copy `warp_lincD.npz` to `warp_lincC.npz`, `res2d.py lincD 3 .8`, `res2d.py lincC 1.5 .4` (GPU) | 3-D warp to the template, small 2-D correction for deep nuclei (D) and cortex (C) |
| 8 | `marks.py`, `v1.py`, `marks2.py`, `marks3.py`, `marks4.py`, `tests.py lincD lincC`, `apply.py` | tests, and where each name may be given |
| 9 | `publish.py JOBS`, `pubtest.py`, `dataset_files.py` | the derivative dataset in `../out/bids` |

`levels.py` holds the order of the sections. It was read off the result of `nf.py`, not computed by a script.

For the comparison with a direct alignment to the BICAN template: `mac25.py`, `maclabels.py`, `warp3d.py mac volc mac`, `res2d.py mac 1.5 .4`, `eval2.py linc mac`. The direct way was worse for the midbrain nuclei, so it is not used.

## Label store (0.3.0)

One OME-Zarr 0.6 file with CHARM and SARM, D99 v2 and HOMBA on every section. It takes the place of the maps of step 9. Every tissue pixel gets the region the atlas has there; how far to trust it is separate data. The sections follow their sample numbers. In ten groups the images suggest another order, and the labels say so.

`label_store_steps.sh OUT COMMIT` runs everything from step 2 on, in the right order. It is the best place to see each command.

| Step | Script | What it does |
|---|---|---|
| 10 | `atlas21.py nmt d99`, `homba3d.py`, `maps_vol.py`, `regions21.py` | the three atlases in the frame of the LINC template, and their names |
| 11 | `add29.py`, `add46.py`, `bf_pieces.py` (GPU) | tracer 29, which has no dark-field image; the right half of Nissl 46, a part of which is missing; pieces of the bright-field images |
| 12 | `order.py`, `order_test.py`, `order_flags.py`, `sections_table.py`, `pairs2.py`, `pairs2_test.py`, `depth2.py`, `depth2_test.py`, `order_groups.py ../out`, `sections_in.py` (GPU) | is the number order right? Evidence for each of the ten groups, and the table of the sections |
| 13 | `redo_groups.sh STORE number all` (GPU) | the ten groups in number order, fitted again. Later the same script does it for single groups |
| 14 | `get_bfdf.py`, `published.py` | transforms, checksums and texts that are on DANDI now |
| 15 | `full_run.sh STORE` | maps, store, table of the sections, checks and pictures |
| 16 | `dataset21.py OUT STORE TIMES.json COMMIT`, `prov_check.py DATASET SCHEMA CONTEXT` | tables, texts and provenance after the draft of BIDS (BEP028) |
| 17 | `upload_plan.py OUT STORE.ome.zarr PLAN.tsv` | what an upload would add, replace and remove. It changes nothing |

- `TIMES.json` holds the start and end of steps, for the provenance: `{"write": {"start": "...", "end": "..."}}`. `{}` is allowed.
- `order` in the tables follows the sample numbers, the Nissl section before the tracer section with the same number.
- The verdicts in `order_groups.py` were set by reading the results, not computed by the script.
- More tests of the order: `pairs2_more.py`, `pairs2_path.py`, `depth3.py` with `mac16.py`, `depth_bf_df.py`, `interleave.py`.
- `split40.py write` and `fit40.py lincC 1.5 .4` changed the pieces of Nissl 40 in a fit that was there already. In a new run `pieces.py` does this.
- The 3-D warp uses the order in `levels.py`, where eight of the ten groups stand at the place that the images suggest. Step 13 comes after it and does not compute the warp again.
- After the fit, no border is moved to follow the image. Places where gray and white matter of the image do not match the atlas get certainty 8.

`grid.py` makes the pictures on which outlines were drawn; `figure.py` makes pictures of the result with title and legend; `states.py` writes Neuroglancer states.

## Templates and licenses

| What | Version | License as stated by the source |
|---|---|---|
| [LINC macaque template](https://dandiarchive.org/dandiset/001372/draft) | draft, fetched 2026-12-22 | CC BY 4.0 |
| [NMT v2.0 symmetric](https://afni.nimh.nih.gov/NMT) with CHARM and SARM | 2.0 | CC0 1.0 by TemplateFlow; AFNI states none |
| [NMT v2.1 symmetric](https://afni.nimh.nih.gov/NMT) with CHARM and SARM | 2.1 | AFNI states none |
| [D99](https://afni.nimh.nih.gov/pub/dist/atlases/macaque/D99_Saleem/) | 2.0 | AFNI states none; it asks to cite Saleem et al. 2021 (doi:10.1016/j.neuroimage.2021.118759) and not to modify the labels. Names and numbers are unchanged |
| Mac25Rhesus template and HOMBA basal ganglia, Allen Institute | 2025 | CC BY 4.0 in the files; the BALSA page lists the WU-Minn HCP terms |
| [HOMBA ontology](https://github.com/brain-bican/harmonized_ontology_of_mammalian_brain_anatomy_ontology) | v2026-04-28 | not specified in the file |

No template, atlas or label file is in this repository.
