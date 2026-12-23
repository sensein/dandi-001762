#!/bin/bash
# Downloads the templates and atlases into $STACK_DIR/atlas/templates. Needs curl, tar, git and python.
set -eu; T=$STACK_DIR/atlas/templates; mkdir -p $T/linc/dandi $T/nmt $T/bican/ontology; cd $T
API=https://api.dandiarchive.org/api
python - "$API" <<'P' | while IFS=$'\t' read -r id name; do [ -s "linc/dandi/$name" ] || curl -sfL -o "linc/dandi/$name" "$API/assets/$id/download/"; done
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
