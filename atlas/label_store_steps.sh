#!/bin/bash
# All steps of the label store, in order, from the small copies of the images (step 1, reduce.py) to the
# finished dataset. Needs CUDA and the internet. Uploads nothing.
#
#   bash label_store_steps.sh OUT COMMIT
#
# OUT     new folder for the dataset
# COMMIT  full commit of this repository, which the files name as the version of the scripts
#
# DEPTH_TESTS=0 leaves out the long comparison with the depth of the template (about 3 hours). Its results
# (../out/pose/d2_*) must be there already, because order_groups.py reads them.
set -euo pipefail
OUT=${1:?new folder for the dataset}
COMMIT=${2:?full commit of this repository}
PYTHON=${PYTHON:-../env/bin/python}
STORE=${STORE:-../out/store_labels}
export PYTHON

step() {
  echo "== $(date +%T) $*"
  "$PYTHON" -W ignore "$@"
}

mkdir -p ../out/{pose,look,fig,v2,marks,marks2,maps,template/v21,bfdf_public}

# 2. tissue and its pieces
step masks.py
step bf2df.py
step pieces.py
step bf_pieces.py

# 3 and 10. atlases on the LINC template
step prep_template.py
step combine.py
step atlas21.py nmt d99
step homba3d.py
step maps_vol.py
step regions21.py

# 5 to 7. place of the sections and the 3-D warp
step fine.py C H
step place.py
step affine2d.py
step vol3d.py
step coherent.py
step vol3d.py affc volc
step warp3d.py linc volc lincD
cp ../out/v2/warp_lincD.npz ../out/v2/warp_lincC.npz
step res2d.py lincD 3 .8
step res2d.py lincC 1.5 .4

# 11. sections that the steps above cannot place
step add29.py lincD 3 .8
step res2d.py lincD 3 .8 mr243FS_c19_s29n
step res2d.py lincC 1.5 .4 mr243FS_c19_s29n
step add46.py lincD 3 .8

# 12. is the number order right?
step poseg.py ../out/pose/free.npz 1.0 15,0 20,0 25,0
step order.py
step order_test.py
step order_flags.py ../out/fig/order
step sections_table.py
for pair in "DF DF" "BF BF" "N N" "DF N" "BF N"; do
  step pairs2.py $pair 0.1
done
step pairs2_test.py
if [ "${DEPTH_TESTS:-1}" = 1 ]; then
  for kind in DF BF N; do
    for contrast in T2w invFA mixF mixN NMT photo; do
      step depth2.py $kind $contrast
    done
  done
  step depth2_test.py
fi
step order_groups.py ../out
step sections_in.py

# outlines for the test of the borders
step marks.py
step marks2.py
step marks3.py
step marks4.py

# 13. number order
NOSTORE=1 bash redo_groups.sh "$STORE" number all
step maps.py eye

# 14. what is on DANDI now
step get_bfdf.py
step published.py

# 15. maps, store, checks and pictures
bash full_run.sh "$STORE"

# 16. tables, texts and provenance
[ -f ../out/times.json ] || echo '{}' > ../out/times.json
step dataset21.py "$OUT" "$STORE" ../out/times.json "$COMMIT"
echo "== $(date +%T) done"
