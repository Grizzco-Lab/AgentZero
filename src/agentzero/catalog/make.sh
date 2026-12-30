#!/bin/bash
# make.sh [FOLDER ...]: the catalog of the top players' videos again, and into the folder Grizzco Lab's app Catalog shows.
#
#   bash src/agentzero/catalog/make.sh              everything again: new videos of the corpus are read (slow), the rest is made anew
#   bash src/agentzero/catalog/make.sh FOLDER ...   first take what an agent left in its folder: frames of new videos, pages and
#                                                   tables of movement tricks (gather.py says which files)
#
# CPUS (default 1-15) names the processors, CATALOG_WORK another work folder than runs/catalog, GRIZZCO_DATA another data
# folder of the lab's. The shown folder is written file by file, each whole, so the lab may go on showing it.
set -e
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
export PYTHONPATH=$repo/src CATALOG_WORK=${CATALOG_WORK:-$repo/runs/catalog} CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
python=${PYTHON:-$repo/.venv/bin/python}
run() {
  systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 -p CPUWeight=idle nice -n 19 taskset -c "${CPUS:-1-15}" "$python" -s -m "agentzero.catalog.$1" "${@:2}"
}
run gather "$@"
run rows > "$CATALOG_WORK/rows.log"
run build
run shifts > "$CATALOG_WORK/shifts.log"
run moves.climbs
run page

shown=${GRIZZCO_DATA:-${XDG_DATA_HOME:-$HOME/.local/share}/grizzco-lab}/catalog
mkdir -p "$shown"
moves=$(find "$CATALOG_WORK/moves" -maxdepth 1 \( -name 'moves*.html' -o -name 'spots*.json' \))
# shellcheck disable=SC2086 # the names hold no spaces
rsync -a "$CATALOG_WORK/index.html" "$CATALOG_WORK/catalog.sqlite" "$here/catalog.py" "$here/README.md" $moves "$shown/"
echo "in $shown: $(ls "$shown" | tr '\n' ' ')"
