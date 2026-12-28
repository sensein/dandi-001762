#!/bin/bash
# Downloads the templates and atlases into $STACK_DIR/atlas/templates. Needs curl, tar, git and python3.
set -euo pipefail; T=$STACK_DIR/atlas/templates; mkdir -p $T/linc/dandi $T/nmt $T/bican/ontology; cd $T
API=https://api.dandiarchive.org/api
python3 - "$API" <<'P' | while IFS=$'\t' read -r id name; do [ -s "linc/dandi/$name" ] || curl -sfL -o "linc/dandi/$name" "$API/assets/$id/download/"; done
import json,sys,urllib.request
u=sys.argv[1]+'/dandisets/001372/versions/draft/assets/?page_size=1000&path=derivatives/template'
while u:
    d=json.load(urllib.request.urlopen(u))
    for a in d['results']:
        n=a['path'].split('/')[-1]
        if not any(k in n for k in ('tensor','INIA19','CIVMR')): print(a['asset_id'],n,sep='\t')
    u=d['next']
P
[ -s nmt/NMT_v2.0_sym.tgz ] || curl -sfL -o nmt/NMT_v2.0_sym.tgz https://afni.nimh.nih.gov/pub/dist/atlases/macaque/nmt/NMT_v2.0_sym.tgz
tar xzf nmt/NMT_v2.0_sym.tgz -C nmt --exclude='*05mm*' --exclude='*surf*' --exclude='*D99*'
B=https://allen-atlas-assets.s3.us-west-2.amazonaws.com
for f in templates/hmba-adult-rhesusmacaque-mri-template/2025/{template_160.nii.gz,data_description.json} annotation-sets/hmba-adult-rhesusmacaque-homba-annotation/2025/{annotations_compressed_160.nii.gz,data_description.json} annotation-sets/afni-adult-macaque-sarmhomba-annotation/2021/{annotations_compressed_160.nii.gz,data_description.json} terminologies/hmba-mammalian-homba-terminology/2025/{terminology.csv,data_description.json}; do mkdir -p bican/$(dirname $f); [ -s bican/$f ] || curl -sf -o bican/$f $B/$f; done
[ -s bican/ontology/homba-base.obo ] || curl -sfL -o bican/ontology/homba-base.obo https://github.com/brain-bican/harmonized_ontology_of_mammalian_brain_anatomy_ontology/releases/download/v2026-04-28/homba-base.obo
# NMT v2.1 (CHARM and SARM) and D99 v2.0 from AFNI, for the label store. Not in this repository: AFNI states no license.
A=https://afni.nimh.nih.gov/pub/dist/atlases/macaque; mkdir -p nmt/v2.1 d99v2
[ -s nmt/v2.1/NMT_v2.1_sym.tgz ] || curl -sfL -o nmt/v2.1/NMT_v2.1_sym.tgz $A/nmt/NMT_v2.1_sym.tgz
[ -s d99v2/D99_v2.0_dist.tgz ] || curl -sfL -o d99v2/D99_v2.0_dist.tgz $A/D99_Saleem/D99_v2.0_dist.tgz
echo '35c8770f050403a8e77416521116131fddeead82c732f929fd70e1b0f0ddb51c  nmt/v2.1/NMT_v2.1_sym.tgz
3ae655acc0d33a155dad5cfa3383f65beec31a2b3386b397f3b1d40bf654f9a0  d99v2/D99_v2.0_dist.tgz' | sha256sum -c
tar xzf nmt/v2.1/NMT_v2.1_sym.tgz -C nmt/v2.1 --exclude='*surf*'; tar xzf d99v2/D99_v2.0_dist.tgz -C d99v2
