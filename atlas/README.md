# Atlas regions on the sections

Places each section in the LINC macaque template and carries atlas regions onto the slides. **No person checked the regions.** What may be published is decided by the rules in [RULE.md](RULE.md).

## Set up

```bash
export STACK_DIR=/path/to/data
export OPENJPEG=/path/to/openjpeg        # folder with bin/opj_decompress
export BIDS_TOOLS=/path/to/this/repository/bids
mkdir -p $STACK_DIR/atlas && ln -s "$PWD" $STACK_DIR/atlas/scripts && cd $STACK_DIR/atlas/scripts
uv venv ../env && uv pip install -p ../env -r requirements.txt
bash get_templates.sh
```

Run all steps from this folder: they read and write `../out`, `../reduced` and `../templates`. Steps marked GPU need CUDA. `publish.py` needs `bfdf/out/final.pkl` from the step that aligns bright and dark field.

## Steps, in this order

| Step | Command | What it does |
|---|---|---|
| 1 | `reduce.py 10` | slides at 1/64 and 1/128 size |
| 2 | `masks.py`, `bf2df.py`, `pieces.py` | tissue, single pieces, gray and white contrast |
| 3 | `prep_template.py`, `combine.py`, `homba3d.py` | atlases in the frame of the LINC template |
| 4 | `poseg.py ../out/pose/c1.npz 1.0 15,0 20,0 25,0`, `nf.py` (GPU) | search for the cutting plane; order from Nissl against tracer |
| 5 | `fine.py C H` (GPU), `place.py`, `affine2d.py` (GPU) | position of every section with its uncertainty |
| 6 | `vol3d.py`, `coherent.py` (GPU), `vol3d.py affc volc` | one volume of this brain from its own sections |
| 7 | `warp3d.py linc volc lincD`, copy `warp_lincD.npz` to `warp_lincC.npz`, `res2d.py lincD 3 .8`, `res2d.py lincC 1.5 .4` (GPU) | 3-D warp to the template, small 2-D correction for deep nuclei (D) and cortex (C) |
| 8 | `marks.py`, `v1.py`, `marks2.py`, `marks3.py`, `marks4.py`, `tests.py lincD lincC`, `apply.py` | tests, and where each name may be given |
| 9 | `publish.py JOBS`, `pubtest.py`, `dataset_files.py` | the derivative dataset in `../out/bids` |

`levels.py` holds the order of the sections. It was read off the result of `nf.py`, not computed by a script.

For the comparison with a direct alignment to the BICAN template: `mac25.py`, `maclabels.py`, `warp3d.py mac volc mac`, `res2d.py mac 1.5 .4`, `eval2.py linc mac`. The direct way was worse for the midbrain nuclei, so it is not used.

`grid.py` makes the pictures on which outlines were drawn; `figure.py` makes pictures of the result with title and legend; `states.py` writes Neuroglancer states.

## Templates and licenses

| What | Version | License as stated by the source |
|---|---|---|
| [LINC macaque template](https://dandiarchive.org/dandiset/001372/draft) | draft, fetched 2026-12-22 | CC BY 4.0 |
| [NMT v2.0 symmetric](https://afni.nimh.nih.gov/NMT) with CHARM and SARM | 2.0 | CC0 1.0 by TemplateFlow; AFNI states none |
| Mac25Rhesus template and HOMBA basal ganglia, Allen Institute | 2025 | CC BY 4.0 in the files; the BALSA page lists the WU-Minn HCP terms |
| [HOMBA ontology](https://github.com/brain-bican/harmonized_ontology_of_mammalian_brain_anatomy_ontology) | v2026-04-28 | not specified in the file |

No template, atlas or label file is in this repository.
