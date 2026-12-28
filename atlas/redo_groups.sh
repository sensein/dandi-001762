#!/bin/bash
# Set the order of single groups and make only their sections again, after an answer about the order. Needs CUDA. Uploads nothing.
# bash redo_groups.sh STORE_FOLDER number|images GROUP...      example: bash redo_groups.sh ../out/store_labels images N69 F66
# NOSTORE=1 makes the maps only. The numbers of the groups are in order_state.py; "all" takes all ten.
set -euo pipefail; S=${1:?folder of the store}; shift; P="${PYTHON:-../env/bin/python} -W ignore"; export TAG=${TAG:-redo}
$P order_state.py set "$@"; $P refit.py lincC 1.5 .4
F=$($P -c "import pandas as pd;c=pd.read_csv('../out/changed.tsv',sep='\t');print(*sorted(set(c.image[(c['do']=='fit')&~c.image.str.contains('46a')])))"); I=$($P -c "import pandas as pd;c=pd.read_csv('../out/changed.tsv',sep='\t');print(*sorted(set(c.image)))")
for i in $F; do $P res2d.py lincD 3 .8 $i >/dev/null; $P res2d.py lincC 1.5 .4 $i > /dev/null; echo "bent $i"; done
[ -z "$I" ] || $P maps.py make 4 $I
if [ -z "${NOSTORE:-}" ]; then $P store21.py "$S" update $($P -c "
from order_state import *; from maps import images; import re
w='$*'.split()[1:]; w=list(G) if w==['all'] else w
print(*[i for i in images() if GROUP.get(('F' if 'FS' in i else 'N',int(re.search(r'_s(\d+)',i)[1]))) in w])"); $P sections21.py "$S" ../out/sections_in.tsv "$S/sections.tsv"; fi
