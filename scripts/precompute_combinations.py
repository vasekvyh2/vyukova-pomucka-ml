"""Předpočet kombinací metod pro interaktivní výběr atributů (notebook 2, kapitola 2.7).

Student v notebooku volí:
  1. které metody hledání duplicit použít (korelace a Cramérovo V, rodokmen, VIF),
  2. rozhodčí metodu: podle jejího pořadí atributů se rozhoduje, který atribut z duplicit zůstane,
  3. jestli nakonec odříznout atributy s malým přínosem (pravidlo jedné směrodatné chyby).

Trénování modelů pro každou kombinaci trvá dlouho, proto se všechny kombinace spočítají
předem tímto skriptem a uloží do souboru results/precompute_combinations.json. Notebook soubor jen načte.

Spuštění (v terminálu v hlavní složce, potřebuje data/KKBOX_data.csv):

    python scripts/precompute_combinations.py              # celý výpočet (na Macu: caffeinate -i python scripts/precompute_combinations.py)
    python scripts/precompute_combinations.py --zkouska    # rychlá zkouška se dvěma rozhodčími metodami (jiný výstupní soubor)

Výsledky se ukládají průběžně. Po přerušení stačí skript spustit znovu, hotové části přeskočí.
Když se změní data nebo helpers_*.py, spusťte ho s --znovu (začne od začátku).
"""

import argparse
import contextlib
import io
import itertools
import json
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "helpers"))  # soubory helpers_*.py jsou ve složce helpers
import helpers_common as common
import helpers_02 as nb2

# =============================================================================
# NASTAVENÍ: tady se dá výpočet upravit bez zásahu do zbytku skriptu
# =============================================================================

PRAH_KORELACE = 0.7   # stejný práh jako v kapitole 2.1 (Spearman i Cramérovo V)
PRAH_VIF = 10         # stejný práh jako v kapitole 2.2

# rozhodčí metody: klíč → (název ve widgetu, jak vzniká pořadí atributů); zkratky pro důvody vyřazení jsou níže
METODY = {
    "MI":  ("mutual information (2.4)",
            "Pořadí podle mutual information s churnem, každý atribut zvlášť."),
    "CA":  ("chí² a ANOVA (2.4)",
            "Pořadí podle podílu vysvětleného rozptylu: číselné atributy podle η² (ANOVA), "
            "kategorické podle V² (Cramérovo V z chí-kvadrát testu)."),
    "FW":  ("dopředná selekce, LR (2.5)",
            "Pořadí, v jakém dopředná selekce s logistickou regresí atributy přidávala."),
    "BW":  ("zpětná eliminace, LR (2.5)",
            "Obrácené pořadí, v jakém zpětná eliminace s logistickou regresí atributy odebírala."),
    "RLR": ("RFE, logistická regrese (2.5)",
            "Obrácené pořadí, v jakém RFE s logistickou regresí atributy odebírala."),
    "RDT": ("RFE, rozhodovací strom (2.5)",
            "Obrácené pořadí, v jakém RFE s rozhodovacím stromem atributy odebírala."),
    "RRF": ("RFE, random forest (2.5)",
            "Obrácené pořadí, v jakém RFE s random forestem atributy odebírala."),
    "RGB": ("RFE, gradient boosting (2.5)",
            "Obrácené pořadí, v jakém RFE s gradient boostingem atributy odebírala."),
    "L1":  ("L1 regularizace (2.6)",
            "Pořadí, v jakém atributy dostanou nenulovou váhu, když sílu pokuty zeslabujeme od C = 0,0001 (nejsilnější) do C = 1 (nejslabší) ve 25 krocích. Dřív vstoupí důležitější atribut, při shodě rozhodne větší váha."),
}
ZKRATKY = {"MI": "mutual information", "CA": "chí² a ANOVA", "FW": "dopředná selekce (LR)",
           "BW": "zpětná eliminace (LR)", "RLR": "RFE (LR)", "RDT": "RFE (DT)", "RRF": "RFE (RF)",
           "RGB": "RFE (GB)", "L1": "L1"}
VYCHOZI_METODA = "RGB"   # výchozí kombinace: všechny metody duplicit + RFE (GB) + ořez

# modely vyhodnocené na testovacím vzorku pro každou výslednou sadu (část 3 notebooku);
# kratší seznam = rychlejší předpočet, např. ["gradient boosting"]
MODELS = ["logistická regrese", "rozhodovací strom", "random forest", "gradient boosting"]

BODU_KRIVKY = 201     # počet bodů uložené křivky precision–recall
C_L1 = np.logspace(-4, 0, 25)   # síly regularizace pro pořadí L1 (od nejsilnější)

VYSTUP = common.RESULTS_DIR / "precompute_combinations.json"


# =============================================================================
# Ukládání
# =============================================================================

def save_(state_, path_):
    """Uloží stav do JSON tak, aby přerušení uprostřed zápisu soubor nepoškodilo."""
    Path(path_).parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path_) + ".tmp")
    temporary.write_text(json.dumps(state_, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path_)


def z(x, des=4):
    """Zaokrouhlené číslo pro JSON."""
    return round(float(x), des)


def cas(seconds_):
    m, s = divmod(int(seconds_), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


# =============================================================================
# 1) Duplicity: konflikty z korelace, Cramérova V a rodokmenu (stejně jako v 2.1–2.4)
# =============================================================================

def find_conflicts(df, numeric_features, atributy):
    konflikty = []
    korelace = numeric_features.corr(method="spearman")
    upper_ = korelace.where(np.triu(np.ones(korelace.shape, dtype=bool), k=1))
    pair_list = upper_.stack().reset_index()
    pair_list.columns = ["a", "b", "r"]
    strong = pair_list[pair_list["r"].abs() >= PRAH_KORELACE].sort_values("r", key=abs, ascending=False)
    for _, r in strong.iterrows():
        konflikty.append({"clenove": [r["a"], r["b"]], "zdroj": "korelace",
                          "popis": f"korelace r = {common._c(r['r'], 2)}"})

    cramer = nb2.compute_cramers_v(df, common.CATEGORICAL_FEATURES)
    for a, b in itertools.combinations(common.CATEGORICAL_FEATURES, 2):
        if cramer.loc[a, b] >= PRAH_KORELACE:
            konflikty.append({"clenove": [a, b], "zdroj": "korelace",
                              "popis": f"Cramérovo V = {common._c(cramer.loc[a, b], 2)}"})

    descriptions = pd.DataFrame(common.FEATURE_DESCRIPTIONS).T
    rodokmen = descriptions.loc[descriptions["vznikl_z"] != "", "vznikl_z"]
    for atribut, vznikl_z in rodokmen.items():
        sources = [a for a in atributy if a != atribut and re.search(rf"\b{a}\b", vznikl_z)]
        if atribut in atributy and sources:
            konflikty.append({"clenove": [atribut, *sources], "zdroj": "rodokmen",
                              "popis": f"rodokmen: {atribut} = {vznikl_z}"})
    return konflikty


class VifTool:
    """VIF z korelační matice (stejný výsledek jako funkce.spocitej_vif, ale okamžitě)."""

    def __init__(self, numeric_features):
        self.R = numeric_features.fillna(0).corr()   # Pearsonova korelace, chybějící hodnoty → 0 jako v 2.2
        self._memory = {}

    def compute_(self, columns_):
        key_ = frozenset(columns_)
        if key_ not in self._memory:
            R = self.R.loc[list(columns_), list(columns_)].to_numpy()
            vysledek = {}
            for j, nazev in enumerate(columns_):
                others_ = [i for i in range(len(columns_)) if i != j]
                coef, *_ = np.linalg.lstsq(R[np.ix_(others_, others_)], R[others_, j], rcond=None)
                r2 = float(R[others_, j] @ coef)
                vysledek[nazev] = np.inf if r2 > 1 - 1e-9 else 1 / (1 - r2)
            self._memory[key_] = vysledek
        return self._memory[key_]


def remove_duplicates(poradi, method_name, konflikty, vif, numeric_attrs, corr_box, lineage_box, use_vif):
    """Vyřadí duplicity podle pořadí rozhodčí metody. Vrací seznam {atribut, krok, duvod}."""
    place = {a: i + 1 for i, a in enumerate(poradi)}
    dropped, gone = [], set()

    def drop_attr(atribut, krok, duvod):
        gone.add(atribut)
        dropped.append({"atribut": atribut, "krok": krok, "duvod": duvod})

    # a) dvojice z korelace a Cramérova V, potom skupiny z rodokmenu
    for k in konflikty:
        if not (corr_box if k["zdroj"] == "korelace" else lineage_box):
            continue
        if any(a in gone for a in k["clenove"]):
            continue   # konflikt už vyřešilo dřívější vyřazení
        worse = max(k["clenove"], key=place.get)
        remaining_people = [a for a in k["clenove"] if a != worse]
        if k["zdroj"] == "korelace":
            duvod = (f"dvojice s {remaining_people[0]} ({k['popis']}); v pořadí metody {method_name} je níž "
                     f"({place[worse]}. místo proti {place[remaining_people[0]]}.)")
        else:
            duvod = (f"{k['popis']}; ze skupiny je v pořadí metody {method_name} nejníž "
                     f"({place[worse]}. místo; {', '.join(f'{a} {place[a]}.' for a in remaining_people)})")
        drop_attr(worse, k["zdroj"], duvod)

    # b) VIF na číselných atributech, které zbyly: po jednom, dokud je nějaký VIF nad prahem
    if use_vif:
        while True:
            remaining_ = [a for a in numeric_attrs if a not in gone]
            values_ = vif.compute_(remaining_)
            above_ = [a for a in remaining_ if values_[a] >= PRAH_VIF]
            if not above_:
                break
            worse = max(above_, key=place.get)
            value_ = "inf" if np.isinf(values_[worse]) else common._c(values_[worse], 1)
            others_ = [a for a in above_ if a != worse]
            duvod = (f"VIF = {value_} (práh {PRAH_VIF}); z atributů nad prahem je v pořadí metody "
                     f"{method_name} nejníž ({place[worse]}. místo"
                     + (f"; další nad prahem: {', '.join(others_)})" if others_ else ")"))
            drop_attr(worse, "VIF", duvod)
    return dropped


# =============================================================================
# 2) Pořadí atributů podle rozhodčích metod
# =============================================================================

def order_mi(data):
    X = data.surova_tr.copy()
    discrete_flags = []
    for a in data.atributy:
        if a in data.kategoricke:
            X[a] = pd.factorize(X[a])[0]
            discrete_flags.append(True)
        else:
            X[a] = X[a].fillna(0)
            discrete_flags.append(X[a].nunique() <= 2)
    mi = mutual_info_classif(X, data.y_tr, discrete_features=discrete_flags, random_state=common.SEED)
    return list(pd.Series(mi, index=data.atributy).sort_values(ascending=False, kind="stable").index)


def order_chi2_anova(data):
    """Číselné atributy podle η² (ANOVA), kategorické podle V² (Cramérovo V s churnem).

    Obě čísla jsou podíl vysvětleného rozptylu, proto jdou dát do jednoho pořadí
    (u binárního atributu vyjdou η² a V² stejně).
    """
    X = data.surova_tr[data.numeric_features].fillna(0)
    F, _ = f_classif(X, data.y_tr)
    strength = dict(zip(data.numeric_features, F / (F + len(X) - 2)))
    for a in data.kategoricke:
        strength[a] = nb2.cramers_v(data.surova_tr[a].fillna("chybí"), data.y_tr) ** 2
    return list(pd.Series(strength)[data.atributy].sort_values(ascending=False, kind="stable").index)


def order_l1(data):
    """Atributy v pořadí, v jakém dostanou nenulovou váhu při slábnoucí L1 regularizaci."""
    input_, weight_at_entry = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, C in enumerate(C_L1):
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000)
            m.fit(data.Z_tr, data.y_tr)
            weights_ = pd.Series(np.abs(m.coef_[0]), index=data.Z_tr.columns).groupby(data.column_map_).sum()
            for a in data.atributy:
                if a not in input_ and weights_[a] > 1e-6:
                    input_[a], weight_at_entry[a] = i, weights_[a]
    last_ = weights_
    # dřív = důležitější; při vstupu ve stejném kroku rozhoduje větší váha
    return sorted(data.atributy, key=lambda a: (input_.get(a, len(C_L1)), -weight_at_entry.get(a, last_[a])))


def method_order(key_, data):
    if key_ == "MI":
        return order_mi(data)
    if key_ == "CA":
        return order_chi2_anova(data)
    if key_ == "FW":
        return list(nb2.forward_selection(data).historie["změna"])
    if key_ == "BW":
        h = nb2.backward_elimination(data).historie
        return h.iloc[-1]["sada"] + list(h["změna"].iloc[1:])[::-1]
    if key_ in ("RLR", "RDT", "RRF", "RGB"):
        return list(nb2.rfe(data, key_[1:]).historie["změna"])[::-1]
    if key_ == "L1":
        return order_l1(data)
    raise ValueError(key_)


# =============================================================================
# 3) Ořez a vyhodnocení sad
# =============================================================================

class ArbiterChoice:
    """Gradient boosting na validačním vzorku (stejný „rozhodčí“ jako funkce.skore_sady)."""

    def __init__(self, data, state_):
        self.data, self.state_ = data, state_
        self._predictions = {}

    def sort_rows(self, sada):
        return [a for a in self.data.atributy if a in set(sada)]   # vždy stejné pořadí sloupců

    def id(self, sada):
        return "|".join(self.sort_rows(sada))

    def _train_models(self, sada):
        s = self.sort_rows(sada)
        skore, m, columns_ = nb2._score(self.data, nb2._gb_arbiter, s, False)
        self.state_["skore"][self.id(s)] = z(skore, 6)
        self._predictions = {self.id(s): m.predict_proba(self.data.X_va[columns_])[:, 1]}   # jen poslední

    def skore(self, sada):
        if self.id(sada) not in self.state_["skore"]:
            self._train_models(sada)
        return self.state_["skore"][self.id(sada)]

    def se(self, sada):
        i = self.id(sada)
        if i not in self.state_["se"]:
            if i not in self._predictions:
                self._train_models(sada)
            self.state_["se"][i] = z(nb2.standard_error(self.data.y_va, self._predictions[i]), 6)
        return self.state_["se"][i]


def trim(remaining_, arbiter):
    """Pravidlo jedné směrodatné chyby na křivce „prvních k atributů podle pořadí“."""
    krivka = [(k, arbiter.skore(remaining_[:k])) for k in range(1, len(remaining_) + 1)]
    k_max, best_one = max(krivka, key=lambda b: b[1])
    se = arbiter.se(remaining_[:k_max])
    hranice = best_one - se
    k_choice = min(k for k, s in krivka if s >= hranice)
    return k_choice, krivka, se, hranice


def evaluate_set(sada, data, arbiter):
    """Vše, co ukazuje část 3 notebooku: metriky modelů na testu, křivky PR a matice záměn."""
    with contextlib.redirect_stdout(io.StringIO()):
        tabulka, probabilities = nb2.evaluate_models(data, {"sada": arbiter.sort_rows(sada)})
    grid_lines = np.linspace(0, 1, BODU_KRIVKY)
    y = data.y_te.to_numpy()
    modely = {}
    for (_, nazev), p in probabilities.items():
        row_ = tabulka.loc[("sada", nazev)]
        precision, recall, _ = precision_recall_curve(y, p)
        prediction = p >= common.THRESHOLD
        modely[nazev] = {
            "metriky": {s: z(row_[s]) for s in tabulka.columns if s != "počet atributů"},
            "precision": [z(v) for v in np.interp(grid_lines, recall[::-1], precision[::-1])],
            # matice záměn: [zůstal a předpověď zůstane, zůstal a předpověď odejde, odešel/zůstane, odešel/odejde]
            "matice": [int((~prediction & (y == 0)).sum()), int((prediction & (y == 0)).sum()),
                       int((~prediction & (y == 1)).sum()), int((prediction & (y == 1)).sum())],
        }
    return {"atributy": arbiter.sort_rows(sada),
            "validace": {"pr_auc": arbiter.skore(sada), "se": arbiter.se(sada)},
            "modely": modely}


# =============================================================================
# Hlavní běh
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zkouska", dest="trial", action="store_true", help="rychlá zkouška: jen MI a RFE (GB)")
    parser.add_argument("--znovu", dest="again", action="store_true", help="začít od začátku, i když výstup existuje")
    parser.add_argument("--data", default=str(common.DATA_PATH), help="cesta ke KKBOX_data.csv")
    parser.add_argument("--vystup", dest="output", default=None, help="výstupní soubor JSON")
    args = parser.parse_args()

    metody = {k: METODY[k] for k in (["MI", "RGB"] if args.trial else METODY)}
    output = Path(args.output) if args.output else (
        VYSTUP.with_name("precompute_combinations_zkouska.json") if args.trial else VYSTUP)
    nb2.EVALUATION_MODELS = {k: v for k, v in nb2.EVALUATION_MODELS.items() if k in MODELS}
    start = time.time()

    print(f"Načítám data: {args.data}", flush=True)
    df = pd.read_csv(args.data)
    numeric_features = df.select_dtypes(include="number").drop(columns=common.TARGET)
    atributy = list(numeric_features.columns) + common.CATEGORICAL_FEATURES
    data = nb2.prepare_selection_data(df, atributy, common.CATEGORICAL_FEATURES)

    otisk = {"pocet_radku": len(df), "atributy": atributy, "seed": common.SEED,
             "prah_korelace": PRAH_KORELACE, "prah_vif": PRAH_VIF, "modely": list(nb2.EVALUATION_MODELS)}
    state_ = None
    if output.exists() and not args.again:
        state_ = json.loads(output.read_text(encoding="utf-8"))
        if state_["meta"]["otisk"] != otisk:
            sys.exit(f"Soubor {output.name} vznikl z jiných dat nebo jiného nastavení. "
                     f"Spusťte skript s --znovu, nebo soubor přejmenujte.")
        print(f"Pokračuji v rozpracovaném výpočtu ({output.name}).", flush=True)
    if state_ is None:
        state_ = {"meta": {"otisk": otisk, "hotovo": False, "vychozi": f"111|{VYCHOZI_METODA}|1",
                         "scikit_learn": sklearn.__version__},
                "metody": {}, "konflikty": None, "kombinace": {}, "sady": {}, "skore": {}, "se": {}}

    # --- duplicity ---
    if state_["konflikty"] is None:
        print("Hledám duplicity (korelace, Cramérovo V, rodokmen)…", flush=True)
        state_["konflikty"] = find_conflicts(df, numeric_features, atributy)
        save_(state_, output)
    konflikty = state_["konflikty"]
    vif = VifTool(numeric_features)
    print(f"Konfliktů: {len(konflikty)}; atributy s VIF ≥ {PRAH_VIF}: "
          f"{', '.join(a for a, v in vif.compute_(list(numeric_features.columns)).items() if v >= PRAH_VIF)}", flush=True)
    del df

    # --- pořadí rozhodčích metod ---
    for key_, (nazev, popis) in metody.items():
        if key_ not in state_["metody"]:
            print(f"Pořadí atributů: {nazev}…", flush=True)
            poradi = method_order(key_, data)
            assert sorted(poradi) == sorted(atributy), f"pořadí metody {key_} neobsahuje všechny atributy"
            state_["metody"][key_] = {"nazev": nazev, "popis": popis, "poradi": poradi}
            save_(state_, output)
    print(f"Pořadí hotová ({cas(time.time() - start)}).", flush=True)

    # --- kombinace: duplicity → (ořez) → výsledná sada ---
    arbiter = ArbiterChoice(data, state_)
    choices = [(corr_box, lineage_box, v, key_, o)
             for key_ in metody for corr_box, lineage_box, v in itertools.product((1, 0), repeat=3) for o in (1, 0)]
    choices.sort(key=lambda x: (x[3] != VYCHOZI_METODA, -sum(x[:3]), -x[4]))   # výchozí kombinace napřed
    t0 = time.time()
    for i, (corr_box, lineage_box, v, key_, o) in enumerate(choices, 1):
        combination_id = f"{corr_box}{lineage_box}{v}|{key_}|{o}"
        if combination_id in state_["kombinace"]:
            continue
        poradi = state_["metody"][key_]["poradi"]
        nazev = ZKRATKY[key_]
        dropped = remove_duplicates(poradi, nazev, konflikty, vif, data.numeric_features, corr_box, lineage_box, v)
        gone = {x["atribut"] for x in dropped}
        remaining_ = [a for a in poradi if a not in gone]
        entry = {"krivka": None, "se": None, "hranice": None}
        if o:
            k, krivka, se, hranice = trim(remaining_, arbiter)
            for j, a in enumerate(remaining_[k:], k + 1):
                dropped.append({"atribut": a, "krok": "ořez",
                                 "duvod": f"ořez: {j}. z {len(remaining_)} zbylých atributů v pořadí metody {nazev}; "
                                          f"podle pravidla jedné směrodatné chyby stačí prvních {k}"})
            remaining_ = remaining_[:k]
            entry = {"krivka": [[k_, z(s)] for k_, s in krivka], "se": z(se), "hranice": z(hranice)}
        entry.update(vyrazene=dropped, sada=arbiter.id(remaining_))   # klíč „vyrazene“ čte helpers_02.py
        state_["kombinace"][combination_id] = entry
        save_(state_, output)
        print(f"kombinace {i:>3}/{len(choices)}  {combination_id:<12} → {len(remaining_):>2} atributů  "
              f"({cas(time.time() - t0)})", flush=True)

    # --- vyhodnocení unikátních sad na testovacím vzorku ---
    sady = [arbiter.id(atributy)] + [k["sada"] for k in state_["kombinace"].values()]
    sady = [s for s in dict.fromkeys([state_["kombinace"][state_["meta"]["vychozi"]]["sada"]] + sady)]
    remains = [s for s in sady if s not in state_["sady"]]
    print(f"Unikátních sad: {len(sady)} (z {len(state_['kombinace'])} kombinací), zbývá vyhodnotit {len(remains)}.",
          flush=True)
    t0 = time.time()
    for i, s in enumerate(remains, 1):
        state_["sady"][s] = evaluate_set(s.split("|"), data, arbiter)
        save_(state_, output)
        prumer = (time.time() - t0) / i
        print(f"sada {i:>3}/{len(remains)}  ({len(s.split('|')):>2} atributů)  hotovo za {cas(time.time() - t0)}, "
              f"zbývá asi {cas(prumer * (len(remains) - i))}", flush=True)

    state_["meta"].update(hotovo=True, vsechny_atributy=arbiter.id(atributy),
                        vytvoreno=datetime.now().strftime("%Y-%m-%d %H:%M"))
    save_(state_, output)
    print(f"\nHotovo za {cas(time.time() - start)}. Výsledky jsou v souboru {output.name} "
          f"({output.stat().st_size / 1e6:.1f} MB).")


if __name__ == "__main__":
    main()
