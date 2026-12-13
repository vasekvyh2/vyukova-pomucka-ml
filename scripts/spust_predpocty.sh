#!/bin/bash
# Spustí předpočty notebooku 3:
#   1. learning curves (results/precompute_learning_curves.json)
#   2. odhad velikosti vzorku: referenční křivka a skutečné běhy metod (results/sample_size/*.json)
#
#   bash scripts/spust_predpocty.sh            dopočítá jen to, co chybí (po přerušení pokračuje)
#   bash scripts/spust_predpocty.sh --znovu    všechno od začátku, např. po změně atributů v notebooku 2;
#                                              staré výsledky (learning curves, results/sample_size/) smaže
#
# Výpočet od začátku trvá několik hodin, nejdéle neuronová síť. Na Macu caffeinate brání počítači
# usnout, dokud výpočet běží (víko nechte otevřené a Mac na nabíječce). Na Linuxu skript běží bez něj.
# Na Windows spusťte oba příkazy python ručně (viz README.md).
# Průběh se zapisuje do results/sample_size/log_*.txt. Varování knihoven se nevypisují.
set -e
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; else KEEP_AWAKE=""; fi
PYTHON="${PYTHON:-python3}"

ZNOVU=""
if [ "$1" = "--znovu" ]; then
    ZNOVU="--znovu"
    rm -f results/precompute_learning_curves.json
    rm -rf results/sample_size
    echo "Staré výsledky jsou smazané."
fi
mkdir -p results/sample_size

echo "== 1/2 learning curves pro notebook 3 =="
$KEEP_AWAKE "$PYTHON" scripts/precompute_learning_curves.py $ZNOVU 2>&1 | tee -a results/sample_size/log_learning_curves.txt
echo "== 2/2 odhad velikosti vzorku: referenční křivka a běhy metod =="
$KEEP_AWAKE "$PYTHON" scripts/precompute_sample_size_methods.py 2>&1 | tee -a results/sample_size/log_sample_size_methods.txt
echo "Hotovo."
