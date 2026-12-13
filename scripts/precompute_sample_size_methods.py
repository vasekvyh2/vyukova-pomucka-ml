"""Předpočet pro kapitolu o odhadu velikosti vzorku (notebook 3): referenční křivka (klíč) a skutečné běhy metod (odhady).

Skript má dvě části, které na sobě nezávisí a používají jiná náhodná opakování (jiné vzorky zákazníků):

reference  Referenční learning curve pro gradient boosting a neuronovou síť 3 × 64: hrubá mřížka 200 až 700 000
           zákazníků (10 opakování) a jemná mřížka po 2 % mezi 4 000 a 60 000 zákazníky, kde leží optimum
           (30 opakování); na všech 700 000 zákaznících také 30 opakování. Z ní notebook spočítá skutečné optimum.
           Soubor reference_learning_curves.json.

piskoviste Každé nastavení, které nabízejí posuvníky pomůcek (začátek řady, násobek, okolí, u bisekce κ a kritérium),
           proběhne doopravdy jednou; progresivní vzorkování až do konce dat, aby šla v pomůcce přepínat hranice zisku
           i statistické kritérium. Soubor sandbox_runs.json.

metody     Progresivní vzorkování a bisekce poběží doopravdy: trénují přesně na velikostech, které si samy určí,
           a v každém kroku uloží snapshot (velikosti, PR-AUC každého modelu, čas, rozhodnutí). Pomůcky a tabulky
           v notebooku se skládají jen z těchto snapshotů. Soubor method_runs.json.

Každé natrénování se hned ukládá do training_cache.json; po přerušení skript pokračuje tam, kde skončil.

Spuštění v hlavní složce (projektu):
    python scripts/precompute_sample_size_methods.py              (obě části, nejdřív reference)
    python scripts/precompute_sample_size_methods.py reference
    python scripts/precompute_sample_size_methods.py metody
    python scripts/precompute_sample_size_methods.py --zkouska    (rychlá zkouška na malých vzorcích)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "helpers"))  # soubory helpers_*.py jsou ve složce helpers
import helpers_common as common
import helpers_03 as nb3

HERE = Path(__file__).resolve().parent.parent / "results" / "sample_size"   # výstupy a cache
HERE.mkdir(parents=True, exist_ok=True)
MODELS = {"gradient boosting": "bez omezení", "neuronová síť": "3 × 64"}
OTISK = None      # otisk dat, ze kterých předpočet vzniká (nastaví main); notebook podle něj pozná zastaralý předpočet
SKLEARN = None


def stamp(state):
    """Doplní do výsledku otisk dat a verzi scikit-learn."""
    state.setdefault("meta", {}).update({"otisk": OTISK, "scikit_learn": SKLEARN})
    return state


def fresh(state, empty, name):
    """Rozpracovaný výsledek z jiných dat nebo atributů nepoužijeme a začneme znovu."""
    old_one = state.get("meta", {}).get("otisk")
    if old_one is not None and old_one != OTISK:
        print(f"{name}: uložený výsledek vznikl z jiných dat nebo atributů, počítám znovu.", flush=True)
        return empty
    return state
MAX_N = 700_000
COARSE = [int(x) for x in np.unique(np.round(np.geomspace(200, MAX_N, 48)))]
FINE = [int(x) for x in np.unique(np.round(np.geomspace(4_000, 60_000, round(np.log(15) / np.log(1.02)) + 1)))]

# Posuny (semínka) opakování: klíč a odhady se nikdy nepotkají, notebook 3 používá posuny 0 až 4.
REFERENCE_POSUN = 1_000            # klíč: posun 1 000 + opakování
METHOD_POSUN = 2_000               # odhady: posun 2 000 + 100 × běh + opakování

# Základní nastavení metod (jen ta jsou v pomůckách); počet běhů = kolikrát metodu pustíme s jinými daty.
# Statistická kritéria pouštíme jen pro gradient boosting: u sítě by došla až k 700 000 zákazníkům a trvala by
# desítky hodin, přitom stačí jeden model, na kterém je vidět, že u velkých dat selhávají.
CONFIGS = [
    {"metoda": "progresivní", "kriterium": "zisk", "tol": 0.05, "behy": {"gradient boosting": 10, "neuronová síť": 5}},
    {"metoda": "progresivní", "kriterium": "nula", "tol": None, "behy": {"gradient boosting": 1, "neuronová síť": 0}},
    {"metoda": "bisekce", "kriterium": "cíl", "tol": 0.95, "behy": {"gradient boosting": 10, "neuronová síť": 3}},
    {"metoda": "bisekce", "kriterium": "t-test", "tol": 0.05, "behy": {"gradient boosting": 1, "neuronová síť": 0}},
]
N0, FACTOR, WIDTH, KAPPA, MIN_N, BISECTION_PRECISION = 500, 2, 1.25, 10, 200, 0.02


class Trainer:
    """Trénuje modely a výsledky ukládá do cache, takže se nic netrénuje dvakrát a výpočet jde přerušit."""

    def __init__(self, data, cache_file):
        self.data, self.file = data, cache_file
        self.cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
        if self.cache.get("_otisk", OTISK) != OTISK:   # cache z jiných dat nebo atributů zahodíme
            print("cache: vznikla z jiných dat nebo atributů, začínám s prázdnou.", flush=True)
            self.cache = {}
        self.cache["_otisk"] = OTISK
        self.new = 0

    def __call__(self, model, n, posun):
        key = f"{model}|{n}|{posun}"
        if key not in self.cache:
            r = nb3.train_run(self.data, model, nb3.complexity_value(MODELS[model]), n, posun)
            self.cache[key] = {"pr_auc": r["validace"], "cas": r["cas"]}
            self.new += 1
            if self.new % 20 == 0:
                self.save()
        return self.cache[key]

    def save(self):
        self.file.write_text(json.dumps(self.cache), encoding="utf-8")


def reference(trainer, out, trial=False):
    runs = []
    for model in MODELS:
        sizes = sorted(set(COARSE) | set(FINE))
        if trial:
            sizes = [s for s in sizes if s <= 6_000][::6]
        t0 = time.time()
        for n in sizes:
            opakovani = 2 if trial else (30 if (n in FINE or n == MAX_N) else 10)
            for rep in range(opakovani):
                r = trainer(model, n, REFERENCE_POSUN + rep)
                runs.append({"model": model, "n": n, "opakovani": rep, "pr_auc": r["pr_auc"], "cas": r["cas"]})
            print(f"reference: {model} n = {n:>7} hotovo, {(time.time() - t0) / 60:.1f} min", flush=True)
        trainer.save()
    out.write_text(json.dumps(stamp({"meta": {"posun": REFERENCE_POSUN, "jemna_mrizka": FINE, "hotovo": True}, "runs": runs}),
                              ensure_ascii=False), encoding="utf-8")


def _neighbours(n, width=WIDTH):
    return [round(n / width), n, round(n * width)]


def progressive(trainer, model, beh, kriterium, tol, max_n, reps, n0=N0, factor=FACTOR, width=WIDTH, run_to_end=False):
    """Progresivní vzorkování: geometrická řada, v okolí bodu tři velikosti po `reps` modelech, přímka a rozhodnutí.
    S do_konce=True pokračuje až na konec dat (pro pískoviště: kritérium se pak vyhodnotí v notebooku)."""
    kroky, n = [], n0
    while True:
        velikosti = [v for v in _neighbours(n, width) if v <= max_n]
        body = [(v, k, trainer(model, v, METHOD_POSUN + 100 * beh + k)) for v in velikosti for k in range(reps)]
        x = np.array([v for v, _, _ in body]) / 1000
        y = np.array([r["pr_auc"] for _, _, r in body])
        fit = stats.linregress(x, y)
        t = stats.t.ppf(0.975, len(y) - 2)
        ci = (fit.slope - t * fit.stderr, fit.slope + t * fit.stderr)
        zisk = fit.slope * n / 1000 / y.mean()
        stop = (ci[0] <= 0 <= ci[1]) if kriterium == "nula" else (zisk < tol)
        last_ = round(n * factor * width) > max_n
        kroky.append({"n": n, "velikosti": velikosti, "modely": [[v, k, r["pr_auc"], r["cas"]] for v, k, r in body],
                      "prumer": float(y.mean()), "sklon": float(fit.slope), "ci": [float(ci[0]), float(ci[1])],
                      "zisk": float(zisk), "zastavit": bool(stop), "konec_dat": bool(last_ and not stop)})
        if (stop and not run_to_end) or last_:
            return kroky
        n = int(round(n * factor))


def bisection(trainer, model, beh, kriterium, tol, max_n, reps):
    """Bisekce: modely na maximu a minimu, pak středy intervalu, dokud není užší než 2 %."""
    def train(n):
        res = [trainer(model, n, METHOD_POSUN + 100 * beh + k) for k in range(reps)]
        return [r["pr_auc"] for r in res], [r["cas"] for r in res]
    top, top_time = train(max_n)
    bottom, bottom_cas = train(MIN_N)
    kroky = [{"krok": 0, "n": [max_n, MIN_N], "pr_auc": [top, bottom], "cas": [top_time, bottom_cas],
              "lo": MIN_N, "hi": max_n}]
    lo, hi = MIN_N, max_n
    while hi / lo > 1 + BISECTION_PRECISION:
        mid = (lo + hi) // 2
        vals, cas = train(mid)
        if kriterium == "cíl":
            p = None
            ok = np.mean(vals) >= tol * np.mean(top)
        else:
            p = float(stats.ttest_ind(vals, top, equal_var=False, alternative="less").pvalue)
            ok = p >= tol
        if ok:
            hi = mid
        else:
            lo = mid
        kroky.append({"krok": len(kroky), "n": mid, "pr_auc": vals, "cas": cas, "p": p, "dost_dobry": bool(ok),
                      "lo": lo, "hi": hi})
    return kroky


def methods(trainer, out, trial=False):
    state = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"runs": []}
    state = fresh(state, {"runs": []}, "metody")
    done = {(r["model"], r["metoda"], r["kriterium"], r["beh"]) for r in state["runs"]}
    max_n, reps = (20_000, 3) if trial else (MAX_N, KAPPA)
    t0 = time.time()
    for model in MODELS:
        for cfg in CONFIGS:
            for beh in range(min(1, cfg["behy"][model]) if trial else cfg["behy"][model]):
                key = (model, cfg["metoda"], cfg["kriterium"], beh)
                if key in done:
                    continue
                run = (progressive if cfg["metoda"] == "progresivní" else bisection)(
                    trainer, model, beh, cfg["kriterium"], cfg["tol"], max_n, reps)
                state["runs"].append({"model": model, "metoda": cfg["metoda"], "kriterium": cfg["kriterium"],
                                      "tol": cfg["tol"], "beh": beh, "kroky": run})
                trainer.save()
                out.write_text(json.dumps(stamp(state), ensure_ascii=False), encoding="utf-8")
                end_ = run[-1]["n"] if cfg["metoda"] == "progresivní" else run[-1]["hi"]
                print(f"metody: {model}, {cfg['metoda']} ({cfg['kriterium']}), běh {beh + 1}: odhad {end_}, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    state["meta"] = {"posun": METHOD_POSUN, "n0": N0, "nasobek": FACTOR, "okoli": WIDTH, "kappa": reps,
                     "max_n": max_n, "presnost_bisekce": BISECTION_PRECISION, "hotovo": True}
    out.write_text(json.dumps(stamp(state), ensure_ascii=False), encoding="utf-8")


# Pískoviště: každé nastavení, které nabízejí posuvníky v pomůckách, proběhne doopravdy jednou (data běhu 1).
SANDBOX_PROGRESSIVE = {
    "gradient boosting": {"n0": [200, 500, 1000, 2000], "nasobek": [1.5, 2, 3], "okoli": [1.25, 1.5], "max_n": MAX_N},
    "neuronová síť": {"n0": [200, 500, 1000, 2000], "nasobek": [2], "okoli": [1.25], "max_n": 130_000},
}
SANDBOX_BISECTION = {"gradient boosting": {"cíl": [5, 10, 20], "t-test": [5, 10, 20]}, "neuronová síť": {"cíl": [5, 10]}}


def sandbox(trainer, out, trial=False):
    state = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"progresivní": [], "bisekce": []}
    state = fresh(state, {"progresivní": [], "bisekce": []}, "pískoviště")
    done_p = {(r["model"], r["n0"], r["nasobek"], r["okoli"]) for r in state["progresivní"]}
    done_b = {(r["model"], r["kriterium"], r["kappa"]) for r in state["bisekce"]}
    t0 = time.time()
    for model, grid_lines in SANDBOX_PROGRESSIVE.items():
        max_n = 20_000 if trial else grid_lines["max_n"]
        for n0 in grid_lines["n0"][:2] if trial else grid_lines["n0"]:
            for a in grid_lines["nasobek"]:
                for w in grid_lines["okoli"]:
                    if (model, n0, a, w) in done_p:
                        continue
                    kroky = progressive(trainer, model, 0, "zisk", 0.0, max_n, 3 if trial else KAPPA,
                                        n0=n0, factor=a, width=w, run_to_end=True)
                    state["progresivní"].append({"model": model, "n0": n0, "nasobek": a, "okoli": w, "max_n": max_n,
                                                 "kroky": kroky})
                    trainer.save()
                    out.write_text(json.dumps(stamp(state), ensure_ascii=False), encoding="utf-8")
                    print(f"pískoviště: {model}, progresivní n0 = {n0}, a = {a}, okolí ±{round((w - 1) * 100)} %: "
                          f"{len(kroky)} bodů řady, {(time.time() - t0) / 60:.1f} min", flush=True)
    for model, criterion_box in SANDBOX_BISECTION.items():
        for kriterium, kappa_options in criterion_box.items():
            for kappa in kappa_options:
                if (model, kriterium, kappa) in done_b:
                    continue
                tol = 0.95 if kriterium == "cíl" else 0.05
                kroky = bisection(trainer, model, 0, kriterium, tol, 20_000 if trial else MAX_N, 3 if trial else kappa)
                state["bisekce"].append({"model": model, "kriterium": kriterium, "kappa": kappa, "kroky": kroky})
                trainer.save()
                out.write_text(json.dumps(stamp(state), ensure_ascii=False), encoding="utf-8")
                print(f"pískoviště: {model}, bisekce ({kriterium}), κ = {kappa}: odhad {kroky[-1]['hi']}, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    state["hotovo"] = True
    out.write_text(json.dumps(stamp(state), ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("casti", nargs="*", help="reference, metody, piskoviste (výchozí: všechny)")
    parser.add_argument("--zkouska", dest="trial", action="store_true", help="rychlá zkouška na malých vzorcích (do jiných souborů)")
    args = parser.parse_args()
    args.casti = args.casti or ["reference", "metody", "piskoviste"]
    if set(args.casti) - {"reference", "metody", "piskoviste"}:
        parser.error("části jsou jen reference, metody a piskoviste")
    suffix = "_zkouska" if args.trial else ""
    global OTISK, SKLEARN
    import sklearn
    df = pd.read_csv(common.DATA_PATH)
    atributy = common.load_selected_features()["atributy"]
    OTISK = {"pocet_radku": len(df), "atributy": atributy, "seed": common.SEED}
    SKLEARN = sklearn.__version__
    data = common.prepare_data(df, atributy)
    trainer = Trainer(data, HERE / f"training_cache{suffix}.json")
    if "reference" in args.casti:
        reference(trainer, HERE / f"reference_learning_curves{suffix}.json", args.trial)
    if "metody" in args.casti:
        methods(trainer, HERE / f"method_runs{suffix}.json", args.trial)
    if "piskoviste" in args.casti:
        sandbox(trainer, HERE / f"sandbox_runs{suffix}.json", args.trial)
    trainer.save()


if __name__ == "__main__":
    main()
