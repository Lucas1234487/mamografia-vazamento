#!/bin/bash
# Roda tudo no Kaggle com uma linha: !curl -sL <raw deste arquivo> | bash
set -euo pipefail
BASE=$(python -c "import kagglehub; print(kagglehub.dataset_download('awsaf49/cbis-ddsm-breast-cancer-image-dataset'))")
CSV=$(find "$BASE" -name mass_case_description_train_set.csv | head -1)
K=$(dirname "$(dirname "$CSV")")
echo "dataset: $K"
rm -rf /tmp/m && git clone -q https://github.com/Lucas1234487/mamografia-vazamento /tmp/m && cd /tmp/m
git log --oneline -1
OUT=/kaggle/working/resultados_kaggle && mkdir -p "$OUT"
python scripts/auditar.py --pasta "$K/csv" --saida "$OUT/auditoria.json"
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'nenhuma')"
python scripts/experimento_kaggle.py --kaggle "$K" --saida "$OUT" --workers 4 "$@"
ls -la "$OUT"
