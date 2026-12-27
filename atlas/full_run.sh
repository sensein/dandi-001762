#!/bin/bash
# Label store with its tables, checks and pictures. Uploads nothing. Run from this folder: bash full_run.sh STORE_FOLDER
# On a cluster, the maps can run in parts: python maps.py make 2 part:0/19 ... part:18/19, then NOMAPS=1 bash full_run.sh STORE_FOLDER
set -euo pipefail; S=${1:?folder for the store}; P="${PYTHON:-../env/bin/python} -W ignore"; Z=$S/sub-MR243/micr/sub-MR243_desc-labels_dseg.ome.zarr
[ -n "${NOMAPS:-}" ] || $P maps.py make "${JOBS:-4}" all
[ -n "${NOWRITE:-}" ] || $P store21.py "$S" all
$P sections21.py "$S" ../out/sections_in.tsv "$S/sections.tsv"; $P check21.py "$Z"; $P link_check.py "$Z"
$P pick21.py ../out/sections_in.tsv | xargs -n 4 -P 4 $P maps_fig.py ../out/fig/maps "$Z"
