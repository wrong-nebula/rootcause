#!/usr/bin/env bash
# Fetch the TreeQSM cylinder models (not the point clouds) for both Scots pine datasets.
# Both are CC BY 4.0. About 16 MB in total.
set -euo pipefail
DIR="${SCOTS_PINE_DATA:-$(cd "$(dirname "$0")" && pwd)/data}"
mkdir -p "$DIR/loobos" "$DIR/belgium/qsm"

# Loobos, the Netherlands (Bekkers & Lau, 4TU.ResearchData, doi:10.4121/2b7e832f-12e9-4d0e-92e2-5aef9bcf9142)
curl -sfL "https://data.4tu.nl/v2/articles/2b7e832f-12e9-4d0e-92e2-5aef9bcf9142" -o "$DIR/loobos/meta.json"
python3 -I - "$DIR/loobos/meta.json" > "$DIR/loobos/files.txt" <<'EOF'
import json, sys
for f in json.load(open(sys.argv[1]))["files"]:
    n = f["name"]
    if (n.startswith(("cyl_data_TREE", "branch_data_TREE", "tree_data_TREE"))
            or n in ("README.txt", "Bomen.csv")):
        print(n, f["download_url"])
EOF
while read -r name url; do
  curl -sfL "$url" -o "$DIR/loobos/$name"
done < "$DIR/loobos/files.txt"

# Belgium (Demol et al., Zenodo record 4557401): optimal TreeQSM models, Scots pine plots only.
curl -sfL "https://zenodo.org/records/4557401/files/optimal_QSMs.zip?download=1" -o "$DIR/belgium/optimal_QSMs.zip"
curl -sfL "https://zenodo.org/records/4557401/files/Destructive_and_qsm_data_DEMOL.csv?download=1" -o "$DIR/belgium/demol.csv"
unzip -o -q "$DIR/belgium/optimal_QSMs.zip" 'PSYL*' -d "$DIR/belgium/qsm"
echo "Loobos: $(ls "$DIR"/loobos/cyl_data_TREE* | wc -l) trees; Belgium: $(ls "$DIR"/belgium/qsm/PSYL*.mat | wc -l) trees in $DIR"
