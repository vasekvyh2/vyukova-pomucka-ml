#!/bin/bash
# Spustí předpočty, které ještě nejsou hotové (po opravě early stoppingu u gradient boostingu se přepočítá jen GB):
#   1. learning curves pro notebook 3 (results/precompute_learning_curves.json): jen chybějící modely, asi 15 minut
#   2. odhad velikosti vzorku: referenční křivka a skutečné běhy metod (results/sample_size/*.json): jen chybějící, asi 1 hodina
# Oba skripty po přerušení pokračují tam, kde skončily: stačí tento soubor spustit znovu.
# Na Macu caffeinate brání počítači usnout, dokud výpočet běží (víko nechte otevřené a Mac na nabíječce).
# Na Linuxu skript běží bez něj. Na Windows spusťte oba příkazy python ručně (viz README.md).
# Průběh se zapisuje do results/sample_size/log_*.txt. Varování knihoven se nevypisují.
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
mkdir -p results/sample_size
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; else KEEP_AWAKE=""; fi
PYTHON="${PYTHON:-python3}"
echo "== 1/2 learning curves pro notebook 3 =="
$KEEP_AWAKE "$PYTHON" scripts/precompute_learning_curves.py 2>&1 | tee -a results/sample_size/log_learning_curves.txt
echo "== 2/2 odhad velikosti vzorku: referenční křivka a běhy metod =="
$KEEP_AWAKE "$PYTHON" scripts/precompute_sample_size_methods.py 2>&1 | tee -a results/sample_size/log_sample_size_methods.txt
echo "Hotovo."
