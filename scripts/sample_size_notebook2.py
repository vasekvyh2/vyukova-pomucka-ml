"""Velikost trénovacího vzorku pro notebook 2 (výběr atributů), určená bisekcí.

Notebook 2 vybírá atributy ze všech 27 atributů. Tento skript předem určí, kolik zákazníků
potřebuje hlavní model pomůcky (gradient boosting) se všemi 27 atributy, aby se jeho výsledek
na validačním vzorku dosáhl aspoň 95 % výsledku modelu natrénovaného na všech datech. Je to stejný
cíl jako u bisekce v notebooku 3.

Postup:
1. Data se rozdělí stejně jako v notebooku 3 (funkce prepare_data): stratifikovaný testovací
   vzorek 100 000 zákazníků (skript ho nepoužije), stratifikovaný validační vzorek 100 000
   zákazníků (měří se na něm PR-AUC) a zbylých 769 903 zákazníků jako zásobník pro trénování.
2. Modely: HistGradientBoostingClassifier(early_stopping=True), stejně jako v celé pomůcce.
3. Měřítko: deset modelů natrénovaných na celém zásobníku. Jejich průměrné PR-AUC je
   „výsledek na všech datech“.
4. Kritérium (výchozí, "cil"): vzorek je dost velký, když průměrné PR-AUC deseti modelů na něm
   dosáhne aspoň 95 % průměrného PR-AUC měřítka (stejně jako notebook 3). Cíl jako výsledek na
   velkém vzorku minus přípustná ztráta používají Olaniran et al. (2026).
   Pro srovnání lze zvolit kritérium "1se" (pravidlo jedné směrodatné chyby): vzorek je dost velký,
   když průměrné PR-AUC je nejvýš o jednu směrodatnou chybu horší než měřítko. Směrodatná chyba
   PR-AUC měřítka na validačním vzorku se odhadne bootstrapem (300 převzorkování) jako v notebooku 2.
6. Bisekce: půlí interval mezi nejmenším vzorkem (1 000) a celým zásobníkem, dokud horní mez
   není nejvýš o 2 % větší než dolní. Výsledkem je horní mez. Vzorky jsou vnořené a
   stratifikované (funkce training_sample), každé z deseti opakování má vlastní pořadí zákazníků.

Navíc skript změří, jak přesně se PR-AUC měří na validačním vzorku různé velikosti: model natrénovaný
na trénovacím vzorku notebooku 2 (50 000 zákazníků), směrodatná chyba PR-AUC bootstrapem (300 převzorkování)
na celém validačním vzorku (100 000) a na jeho stratifikovaných částech (12 500, 25 000, 50 000; 12 500 je
validační vzorek v poměru 80 : 20 k trénovacímu). Výsledek je v klíči „presnost_mereni“.

Spuštění v hlavní složce:  python scripts/sample_size_notebook2.py          (cíl 95 %)
                           python scripts/sample_size_notebook2.py 1se      (srovnání)
Výsledek: results/sample_size_notebook2.json, resp. results/sample_size_notebook2_1se.json
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "helpers"))  # soubory helpers_*.py jsou ve složce helpers
from helpers_common import (CATEGORICAL_FEATURES, DATA_PATH, RESULTS_DIR, SEED, TARGET,  # noqa: E402
                            prepare_data, sample_matrix, training_sample)

N_REPEATS = 10        # modelů na každé velikosti vzorku (stejně jako bisekce v notebooku 3)
MIN_N = 1_000         # dolní mez intervalu
PRECISION = 0.02      # bisekce končí, když je horní mez nejvýš o 2 % nad dolní
N_BOOTSTRAP = 300     # převzorkování validačního vzorku pro směrodatnou chybu (jako notebook 2)
TARGET_SHARE = 0.95   # cíl: podíl průměrného PR-AUC na celém zásobníku
SELECTION_SIZE = 50_000                      # trénovací vzorek notebooku 2
VALIDATION_SUBSETS = (12_500, 25_000, 50_000)   # menší validační vzorky pro srovnání přesnosti měření
CRITERION = sys.argv[1] if len(sys.argv) > 1 else "cil"   # "cil" nebo "1se"
assert CRITERION in ("cil", "1se"), CRITERION
OUTPUT = RESULTS_DIR / ("sample_size_notebook2.json" if CRITERION == "cil" else "sample_size_notebook2_1se.json")


def make_model():
    return HistGradientBoostingClassifier(early_stopping=True, random_state=SEED)


def scores(data, n):
    """PR-AUC deseti modelů natrénovaných na vzorcích velikosti n a predikce prvního z nich."""
    values, first = [], None
    for repeat in range(N_REPEATS):
        X, y = sample_matrix(data, training_sample(data, n, posun=repeat))
        p = make_model().fit(X, y).predict_proba(data.X_va)[:, 1]
        values.append(average_precision_score(data.y_va, p))
        if first is None:
            first = p
    return np.array(values), first


def standard_error(y, p, repeats=N_BOOTSTRAP):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(repeats):
        i = rng.integers(0, len(y), len(y))
        values.append(average_precision_score(y[i], p[i]))
    return float(np.std(values))


def measurement_precision(data):
    """Směrodatná chyba PR-AUC podle velikosti validačního vzorku (model z trénovacího vzorku notebooku 2)."""
    X, y = sample_matrix(data, training_sample(data, SELECTION_SIZE))
    p = make_model().fit(X, y).predict_proba(data.X_va)[:, 1]
    y_va = np.asarray(data.y_va)
    rows = [{"validacni_vzorek": len(y_va), "odchazejicich": int(y_va.sum()),
             "pr_auc": float(average_precision_score(y_va, p)), "smerodatna_chyba": standard_error(y_va, p)}]
    for n in VALIDATION_SUBSETS:
        i = train_test_split(np.arange(len(y_va)), train_size=n, stratify=y_va, random_state=SEED)[0]
        rows.append({"validacni_vzorek": n, "odchazejicich": int(y_va[i].sum()),
                     "pr_auc": float(average_precision_score(y_va[i], p[i])),
                     "smerodatna_chyba": standard_error(y_va[i], p[i])})
    for r in rows:
        print(f"validační vzorek {r['validacni_vzorek']:>7}: {r['odchazejicich']:>5} odcházejících, "
              f"PR-AUC {r['pr_auc']:.4f}, směrodatná chyba {r['smerodatna_chyba']:.4f}", flush=True)
    return rows


def main():
    start = time.time()
    df = pd.read_csv(DATA_PATH)
    # 27 atributů stejně jako v notebooku 2: číselné atributy + kategorické
    numeric = df.select_dtypes(include="number").drop(columns=TARGET)
    features = list(numeric.columns) + CATEGORICAL_FEATURES
    assert len(features) == 27, len(features)
    data = prepare_data(df, features)
    max_n = data.max_velikost

    top, p_top = scores(data, max_n)
    se = standard_error(np.asarray(data.y_va), p_top)
    limit = TARGET_SHARE * top.mean() if CRITERION == "cil" else top.mean() - se
    print(f"měřítko: {max_n} zákazníků, PR-AUC {top.mean():.4f} (min {top.min():.4f}, max {top.max():.4f}), "
          f"směrodatná chyba {se:.4f}, hranice {limit:.4f}  ({time.time() - start:.0f} s)", flush=True)

    steps = [{"step": 0, "n": max_n, "pr_auc_mean": float(top.mean()), "pr_auc_std": float(top.std()),
              "good_enough": True}]
    bottom, _ = scores(data, MIN_N)
    steps.append({"step": 0, "n": MIN_N, "pr_auc_mean": float(bottom.mean()), "pr_auc_std": float(bottom.std()),
                  "good_enough": bool(bottom.mean() >= limit)})
    print(f"nejmenší vzorek {MIN_N}: PR-AUC {bottom.mean():.4f}", flush=True)
    lower, upper = MIN_N, max_n
    if bottom.mean() >= limit:
        upper = MIN_N
    while upper / lower > 1 + PRECISION:
        mid = (lower + upper) // 2
        values, _ = scores(data, mid)
        ok = values.mean() >= limit
        if ok:
            upper = mid
        else:
            lower = mid
        steps.append({"step": len(steps) - 1, "n": mid, "pr_auc_mean": float(values.mean()),
                      "pr_auc_std": float(values.std()), "good_enough": bool(ok), "lower": lower, "upper": upper})
        print(f"krok {len(steps) - 2}: {mid} zákazníků, PR-AUC {values.mean():.4f} "
              f"({'dost dobrý' if ok else 'horší'}), interval {lower} až {upper}  ({time.time() - start:.0f} s)",
              flush=True)

    result = {
        "popis": "Bisekce velikosti trénovacího vzorku pro notebook 2: gradient boosting, všech 27 atributů, "
                 + ("cíl 95 % průměrného PR-AUC modelu na celém zásobníku." if CRITERION == "cil"
                    else "kritérium jedné směrodatné chyby proti modelu na celém zásobníku."),
        "kriterium": CRITERION,
        "datum": datetime.now().isoformat(timespec="seconds"),
        "sklearn": sklearn.__version__,
        "atributu": len(features),
        "testovaci_vzorek": int(len(data.idx_te)), "validacni_vzorek": int(len(data.idx_va)),
        "zasobnik": int(max_n), "opakovani": N_REPEATS, "min_n": MIN_N, "presnost": PRECISION,
        "pr_auc_meritko": float(top.mean()), "smerodatna_chyba": se, "hranice": float(limit),
        "vysledek": int(upper),
        "modelu": int(len(steps) * N_REPEATS),
        "kroky": steps,
        "presnost_mereni": measurement_precision(data),
        "cas_s": round(time.time() - start),
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"výsledek: {upper} zákazníků, uloženo do {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
