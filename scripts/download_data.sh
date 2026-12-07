#!/usr/bin/env bash
# Download MuSiQue v1.0, 2WikiMultihopQA (data_ids release) and IRCoT's processed files from their official links, check the
# sha256 of the archives used in the paper, and lay them out as the code expects. Needs gdown (pip install gdown), curl, unzip.
set -euo pipefail
cd "$(dirname "$0")/.."
D=baselines/shared/downloads
mkdir -p "$D/musique" "$D/2wiki" "$D/ircot_processed" datasets/musique datasets/2wiki

[ -f "$D/musique/musique_data_v1.0.zip" ] || gdown --id 1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h -O "$D/musique/musique_data_v1.0.zip"
[ -f "$D/2wiki/data_ids.zip" ] || curl -L -o "$D/2wiki/data_ids.zip" "https://www.dropbox.com/s/7ep3h8unu2njfxv/data_ids.zip?dl=1"
[ -f "$D/ircot_processed/processed_data.zip" ] || gdown "1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC&confirm=t" -O "$D/ircot_processed/processed_data.zip"
shasum -a 256 -c scripts/SHA256SUMS

unzip -q -o "$D/musique/musique_data_v1.0.zip" -d "$D/musique/x"          # -> x/data/musique_{ans,full}_v1.0_{train,dev,test}.jsonl
unzip -q -o "$D/2wiki/data_ids.zip" -d "$D/2wiki/x"                       # -> x/data_ids/{train,dev,test}.json, id_aliases.json
unzip -q -o "$D/ircot_processed/processed_data.zip" -x "*.DS_Store" -d "$D/ircot_processed/x"   # -> x/processed_data/

cp "$D/musique/x/data/musique_ans_v1.0_dev.jsonl" "$D/musique/x/data/musique_ans_v1.0_train.jsonl" datasets/musique/
cp "$D/2wiki/x/data_ids/dev.json" "$D/2wiki/x/data_ids/train.json" "$D/2wiki/x/data_ids/id_aliases.json" datasets/2wiki/

# The tuning split (1,000 train questions per dataset, stratified as dev, fixed seed); its sha256 is checked against
# configs/datasets/<dataset>.toml when it is read.
uv run python -m engine.ingest.tuning --dataset musique
uv run python -m engine.ingest.tuning --dataset 2wiki
echo "data ready"
