"""Předpočet learning curves pro interaktivní pomůcku (notebook 3, kapitola 4).

Každý model se natrénuje pro každou hloubku stromu a každou velikost vzorku (500 až 700 000
zákazníků), a to pětkrát, pokaždé na jiném stratifikovaném vzorku. U každého natrénování se uloží
PR-AUC na trénovacím a validačním vzorku, čas trénování a zisk retenční kampaně na validaci
(při nejvýhodnějším prahu, s výchozími parametry z kapitoly 3.2).

Výpočet trvá desítky minut, proto se spočítá předem tímto skriptem a uloží do souboru
results/precompute_learning_curves.json. Notebook soubor jen načte.

Spuštění (v terminálu v hlavní složce, kde je helpers_*.py; potřebuje data/KKBOX_data.csv
a results/selected_features.json):

    python scripts/precompute_learning_curves.py             # celý výpočet (na Macu: caffeinate -i python …)
    python scripts/precompute_learning_curves.py --zkouska   # rychlá zkouška se třemi velikostmi (jiný výstupní soubor)

Výsledky se ukládají průběžně. Po přerušení stačí skript spustit znovu, hotové části přeskočí.
Když se změní data, atributy nebo nastavení v helpers_*.py, spusťte ho s --znovu (začne od začátku).

Časy trénování závisí na počítači, na kterém skript běží. Pomůcka i volba nejrychlejší
kombinace proto platí pro tento počítač; poměry časů mezi kombinacemi bývají podobné i jinde.
"""

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # soubory helpers_*.py jsou v hlavní složce
import helpers_common as common
import helpers_03 as nb3

VYSTUP = common.RESULTS_DIR / "precompute_learning_curves.json"


def uloz(stav, cesta):
    """Uloží stav do JSON tak, aby přerušení uprostřed zápisu soubor nepoškodilo."""
    Path(cesta).parent.mkdir(parents=True, exist_ok=True)
    docasny = Path(str(cesta) + ".tmp")
    docasny.write_text(json.dumps(stav, ensure_ascii=False), encoding="utf-8")
    os.replace(docasny, cesta)


def cas(s):
    return f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zkouska", action="store_true", help="rychlá zkouška: 3 velikosti, 2 opakování")
    parser.add_argument("--znovu", action="store_true", help="začít od začátku, i když výstup existuje")
    parser.add_argument("--data", default=str(common.DATA_PATH), help="cesta ke KKBOX_data.csv")
    parser.add_argument("--vystup", default=None, help="výstupní soubor JSON")
    args = parser.parse_args()

    velikosti = (500, 5_000, 50_000) if args.zkouska else nb3.PRECOMPUTE_SIZES
    opakovani = 2 if args.zkouska else nb3.PRECOMPUTE_REPEATS
    vystup = Path(args.vystup) if args.vystup else (
        VYSTUP.with_name("precompute_learning_curves_zkouska.json") if args.zkouska else VYSTUP)
    start = time.time()

    print(f"Načítám data: {args.data}", flush=True)
    df = pd.read_csv(args.data)
    atributy = common.load_selected_features()["atributy"]
    data = common.prepare_data(df, atributy)
    velikosti = [n for n in velikosti if n <= data.max_velikost]
    hloubky = {m: [nb3.complexity_label(m, h) for h in hs] for m, hs in nb3.COMPLEXITY_OPTIONS.items()}

    otisk = {"pocet_radku": len(df), "atributy": atributy, "seed": common.SEED, "velikosti": velikosti,
             "hloubky": hloubky, "opakovani": opakovani,
             "kampan": [nb3.OFFER_COST, nb3.CUSTOMER_VALUE, nb3.CAMPAIGN_SUCCESS]}
    del df
    stav = None
    if vystup.exists() and not args.znovu:
        stav = json.loads(vystup.read_text(encoding="utf-8"))
        if stav["meta"]["otisk"] != otisk:
            sys.exit(f"Soubor {vystup.name} vznikl z jiných dat nebo jiného nastavení. "
                     f"Spusťte skript s --znovu, nebo soubor přejmenujte.")
        print(f"Pokračuji v rozpracovaném výpočtu ({vystup.name}).", flush=True)
    if stav is None:
        stav = {"meta": {"otisk": otisk, "hotovo": False, "opakovani": opakovani,
                         "scikit_learn": sklearn.__version__,
                         "pocitac": f"{platform.system()} {platform.machine()}, {os.cpu_count()} jader"},
                "vysledky": {}}

    ulohy = [(m, h, n) for m, hs in nb3.COMPLEXITY_OPTIONS.items() for h in hs for n in velikosti]
    zbyva = [u for u in ulohy
             if str(u[2]) not in stav["vysledky"].get(f"{u[0]}|{nb3.complexity_label(u[0], u[1])}", {})]
    print(f"Kombinací modelu, hloubky a velikosti: {len(ulohy)}, zbývá {len(zbyva)}, "
          f"každá {opakovani}× (počítač: {stav['meta']['pocitac']}).", flush=True)
    t0 = time.time()
    for i, (nazev, hloubka, n) in enumerate(zbyva, 1):
        klic = f"{nazev}|{nb3.complexity_label(nazev, hloubka)}"
        behy = [nb3.train_run(data, nazev, hloubka, n, r) for r in range(opakovani)]
        stav["vysledky"].setdefault(klic, {})[str(n)] = [
            {"trenink": round(b["trenink"], 5), "validace": round(b["validace"], 5),
             "cas": round(b["cas"], 4), "zisk": round(b["zisk"])} for b in behy]
        uloz(stav, vystup)
        prumer = sum(b["validace"] for b in behy) / opakovani
        print(f"{i:>3}/{len(zbyva)}  {klic:<32} {common.fmt_number(n):>8} zák.  PR-AUC validace {prumer:.3f}  "
              f"(uplynulo {cas(time.time() - t0)})", flush=True)

    stav["meta"].update(hotovo=True, vytvoreno=datetime.now().strftime("%Y-%m-%d %H:%M"))
    uloz(stav, vystup)
    print(f"\nHotovo za {cas(time.time() - start)}. Výsledky jsou v souboru {vystup.name}.")


if __name__ == "__main__":
    main()
