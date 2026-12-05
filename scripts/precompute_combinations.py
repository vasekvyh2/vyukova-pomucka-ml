"""Předpočet kombinací metod pro interaktivní výběr atributů (notebook 2, kapitola 2.7).

Student v notebooku volí:
  1. které metody hledání duplicit použít (korelace a Cramérovo V, rodokmen, VIF),
  2. rozhodčí metodu: podle jejího pořadí atributů se rozhoduje, který atribut z duplicit zůstane,
  3. jestli nakonec odříznout atributy s malým přínosem (pravidlo jedné směrodatné chyby).

Trénování modelů pro každou kombinaci trvá dlouho, proto se všechny kombinace spočítají
předem tímto skriptem a uloží do souboru results/precompute_combinations.json. Notebook soubor jen načte.

Spuštění (v terminálu v hlavní složce, kde je helpers_*.py; potřebuje data/KKBOX_data.csv):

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
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # soubory helpers_*.py jsou v hlavní složce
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
            "Pořadí, v jakém atributy vstupují do modelu, když regularizace slábne."),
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

def uloz(stav, cesta):
    """Uloží stav do JSON tak, aby přerušení uprostřed zápisu soubor nepoškodilo."""
    Path(cesta).parent.mkdir(parents=True, exist_ok=True)
    docasny = Path(str(cesta) + ".tmp")
    docasny.write_text(json.dumps(stav, ensure_ascii=False), encoding="utf-8")
    os.replace(docasny, cesta)


def z(x, des=4):
    """Zaokrouhlené číslo pro JSON."""
    return round(float(x), des)


def cas(sekundy):
    m, s = divmod(int(sekundy), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


# =============================================================================
# 1) Duplicity: konflikty z korelace, Cramérova V a rodokmenu (stejně jako v 2.1–2.4)
# =============================================================================

def najdi_konflikty(df, ciselne, atributy):
    konflikty = []
    korelace = ciselne.corr(method="spearman")
    horni = korelace.where(np.triu(np.ones(korelace.shape, dtype=bool), k=1))
    dvojice = horni.stack().reset_index()
    dvojice.columns = ["a", "b", "r"]
    silne = dvojice[dvojice["r"].abs() >= PRAH_KORELACE].sort_values("r", key=abs, ascending=False)
    for _, r in silne.iterrows():
        konflikty.append({"clenove": [r["a"], r["b"]], "zdroj": "korelace",
                          "popis": f"korelace r = {common._c(r['r'], 2)}"})

    cramer = nb2.compute_cramers_v(df, common.CATEGORICAL_FEATURES)
    for a, b in itertools.combinations(common.CATEGORICAL_FEATURES, 2):
        if cramer.loc[a, b] >= PRAH_KORELACE:
            konflikty.append({"clenove": [a, b], "zdroj": "korelace",
                              "popis": f"Cramérovo V = {common._c(cramer.loc[a, b], 2)}"})

    popisy = pd.DataFrame(common.FEATURE_DESCRIPTIONS).T
    rodokmen = popisy.loc[popisy["vznikl_z"] != "", "vznikl_z"]
    for atribut, vznikl_z in rodokmen.items():
        zdroje = [a for a in atributy if a != atribut and re.search(rf"\b{a}\b", vznikl_z)]
        if atribut in atributy and zdroje:
            konflikty.append({"clenove": [atribut, *zdroje], "zdroj": "rodokmen",
                              "popis": f"rodokmen: {atribut} = {vznikl_z}"})
    return konflikty


class Vif:
    """VIF z korelační matice (stejný výsledek jako funkce.spocitej_vif, ale okamžitě)."""

    def __init__(self, ciselne):
        self.R = ciselne.fillna(0).corr()   # Pearsonova korelace, chybějící hodnoty → 0 jako v 2.2
        self._pamet = {}

    def spocitej(self, sloupce):
        klic = frozenset(sloupce)
        if klic not in self._pamet:
            R = self.R.loc[list(sloupce), list(sloupce)].to_numpy()
            vysledek = {}
            for j, nazev in enumerate(sloupce):
                ostatni = [i for i in range(len(sloupce)) if i != j]
                koef, *_ = np.linalg.lstsq(R[np.ix_(ostatni, ostatni)], R[ostatni, j], rcond=None)
                r2 = float(R[ostatni, j] @ koef)
                vysledek[nazev] = np.inf if r2 > 1 - 1e-9 else 1 / (1 - r2)
            self._pamet[klic] = vysledek
        return self._pamet[klic]


def odstran_duplicity(poradi, nazev_metody, konflikty, vif, ciselne_atributy, kor, rod, pouzit_vif):
    """Vyřadí duplicity podle pořadí rozhodčí metody. Vrací seznam {atribut, krok, duvod}."""
    misto = {a: i + 1 for i, a in enumerate(poradi)}
    dropped, pryc = [], set()

    def vyrad(atribut, krok, duvod):
        pryc.add(atribut)
        dropped.append({"atribut": atribut, "krok": krok, "duvod": duvod})

    # a) dvojice z korelace a Cramérova V, potom skupiny z rodokmenu
    for k in konflikty:
        if not (kor if k["zdroj"] == "korelace" else rod):
            continue
        if any(a in pryc for a in k["clenove"]):
            continue   # konflikt už vyřešilo dřívější vyřazení
        horsi = max(k["clenove"], key=misto.get)
        zbyli = [a for a in k["clenove"] if a != horsi]
        if k["zdroj"] == "korelace":
            duvod = (f"dvojice s {zbyli[0]} ({k['popis']}); v pořadí metody {nazev_metody} je níž "
                     f"({misto[horsi]}. místo proti {misto[zbyli[0]]}.)")
        else:
            duvod = (f"{k['popis']}; ze skupiny je v pořadí metody {nazev_metody} nejníž "
                     f"({misto[horsi]}. místo; {', '.join(f'{a} {misto[a]}.' for a in zbyli)})")
        vyrad(horsi, k["zdroj"], duvod)

    # b) VIF na číselných atributech, které zbyly: po jednom, dokud je nějaký VIF nad prahem
    if pouzit_vif:
        while True:
            zbyle = [a for a in ciselne_atributy if a not in pryc]
            hodnoty = vif.spocitej(zbyle)
            nad = [a for a in zbyle if hodnoty[a] >= PRAH_VIF]
            if not nad:
                break
            horsi = max(nad, key=misto.get)
            hodnota = "inf" if np.isinf(hodnoty[horsi]) else common._c(hodnoty[horsi], 1)
            ostatni = [a for a in nad if a != horsi]
            duvod = (f"VIF = {hodnota} (práh {PRAH_VIF}); z atributů nad prahem je v pořadí metody "
                     f"{nazev_metody} nejníž ({misto[horsi]}. místo"
                     + (f"; další nad prahem: {', '.join(ostatni)})" if ostatni else ")"))
            vyrad(horsi, "VIF", duvod)
    return dropped


# =============================================================================
# 2) Pořadí atributů podle rozhodčích metod
# =============================================================================

def poradi_mi(data):
    X = data.surova_tr.copy()
    diskretni = []
    for a in data.atributy:
        if a in data.kategoricke:
            X[a] = pd.factorize(X[a])[0]
            diskretni.append(True)
        else:
            X[a] = X[a].fillna(0)
            diskretni.append(X[a].nunique() <= 2)
    mi = mutual_info_classif(X, data.y_tr, discrete_features=diskretni, random_state=common.SEED)
    return list(pd.Series(mi, index=data.atributy).sort_values(ascending=False, kind="stable").index)


def poradi_chi2_anova(data):
    """Číselné atributy podle η² (ANOVA), kategorické podle V² (Cramérovo V s churnem).

    Obě čísla jsou podíl vysvětleného rozptylu, proto jdou dát do jednoho pořadí
    (u binárního atributu vyjdou η² a V² stejně).
    """
    X = data.surova_tr[data.ciselne].fillna(0)
    F, _ = f_classif(X, data.y_tr)
    sila = dict(zip(data.ciselne, F / (F + len(X) - 2)))
    for a in data.kategoricke:
        sila[a] = nb2.cramers_v(data.surova_tr[a].fillna("chybí"), data.y_tr) ** 2
    return list(pd.Series(sila)[data.atributy].sort_values(ascending=False, kind="stable").index)


def poradi_l1(data):
    """Atributy v pořadí, v jakém dostanou nenulovou váhu při slábnoucí L1 regularizaci."""
    vstup, vaha_pri_vstupu = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, C in enumerate(C_L1):
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000)
            m.fit(data.Z_tr, data.y_tr)
            vahy = pd.Series(np.abs(m.coef_[0]), index=data.Z_tr.columns).groupby(data.mapa).sum()
            for a in data.atributy:
                if a not in vstup and vahy[a] > 1e-6:
                    vstup[a], vaha_pri_vstupu[a] = i, vahy[a]
    posledni = vahy
    # dřív = důležitější; při vstupu ve stejném kroku rozhoduje větší váha
    return sorted(data.atributy, key=lambda a: (vstup.get(a, len(C_L1)), -vaha_pri_vstupu.get(a, posledni[a])))


def poradi_metody(klic, data):
    if klic == "MI":
        return poradi_mi(data)
    if klic == "CA":
        return poradi_chi2_anova(data)
    if klic == "FW":
        return list(nb2.forward_selection(data).historie["změna"])
    if klic == "BW":
        h = nb2.backward_elimination(data).historie
        return h.iloc[-1]["sada"] + list(h["změna"].iloc[1:])[::-1]
    if klic in ("RLR", "RDT", "RRF", "RGB"):
        return list(nb2.rfe(data, klic[1:]).historie["změna"])[::-1]
    if klic == "L1":
        return poradi_l1(data)
    raise ValueError(klic)


# =============================================================================
# 3) Ořez a vyhodnocení sad
# =============================================================================

class Rozhodci:
    """Gradient boosting na validačním vzorku (stejný „rozhodčí“ jako funkce.skore_sady)."""

    def __init__(self, data, stav):
        self.data, self.stav = data, stav
        self._predpovedi = {}

    def serad(self, sada):
        return [a for a in self.data.atributy if a in set(sada)]   # vždy stejné pořadí sloupců

    def id(self, sada):
        return "|".join(self.serad(sada))

    def _natrenuj(self, sada):
        s = self.serad(sada)
        skore, m, sloupce = nb2._skore(self.data, nb2._gb_rozhodci, s, False)
        self.stav["skore"][self.id(s)] = z(skore, 6)
        self._predpovedi = {self.id(s): m.predict_proba(self.data.X_va[sloupce])[:, 1]}   # jen poslední

    def skore(self, sada):
        if self.id(sada) not in self.stav["skore"]:
            self._natrenuj(sada)
        return self.stav["skore"][self.id(sada)]

    def se(self, sada):
        i = self.id(sada)
        if i not in self.stav["se"]:
            if i not in self._predpovedi:
                self._natrenuj(sada)
            self.stav["se"][i] = z(nb2.standard_error(self.data.y_va, self._predpovedi[i]), 6)
        return self.stav["se"][i]


def orez(zbyle, rozhodci):
    """Pravidlo jedné směrodatné chyby na křivce „prvních k atributů podle pořadí“."""
    krivka = [(k, rozhodci.skore(zbyle[:k])) for k in range(1, len(zbyle) + 1)]
    k_max, nejlepsi = max(krivka, key=lambda b: b[1])
    se = rozhodci.se(zbyle[:k_max])
    hranice = nejlepsi - se
    k_vyber = min(k for k, s in krivka if s >= hranice)
    return k_vyber, krivka, se, hranice


def vyhodnot_sadu(sada, data, rozhodci):
    """Vše, co ukazuje část 3 notebooku: metriky modelů na testu, křivky PR a matice záměn."""
    with contextlib.redirect_stdout(io.StringIO()):
        tabulka, pravdepodobnosti = nb2.evaluate_models(data, {"sada": rozhodci.serad(sada)})
    mrizka = np.linspace(0, 1, BODU_KRIVKY)
    y = data.y_te.to_numpy()
    modely = {}
    for (_, nazev), p in pravdepodobnosti.items():
        radek = tabulka.loc[("sada", nazev)]
        precision, recall, _ = precision_recall_curve(y, p)
        predikce = p >= common.THRESHOLD
        modely[nazev] = {
            "metriky": {s: z(radek[s]) for s in tabulka.columns if s != "počet atributů"},
            "precision": [z(v) for v in np.interp(mrizka, recall[::-1], precision[::-1])],
            # matice záměn: [zůstal a předpověď zůstane, zůstal a předpověď odejde, odešel/zůstane, odešel/odejde]
            "matice": [int((~predikce & (y == 0)).sum()), int((predikce & (y == 0)).sum()),
                       int((~predikce & (y == 1)).sum()), int((predikce & (y == 1)).sum())],
        }
    return {"atributy": rozhodci.serad(sada),
            "validace": {"pr_auc": rozhodci.skore(sada), "se": rozhodci.se(sada)},
            "modely": modely}


# =============================================================================
# Hlavní běh
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--zkouska", action="store_true", help="rychlá zkouška: jen MI a RFE (GB)")
    parser.add_argument("--znovu", action="store_true", help="začít od začátku, i když výstup existuje")
    parser.add_argument("--data", default=str(common.DATA_PATH), help="cesta ke KKBOX_data.csv")
    parser.add_argument("--vystup", default=None, help="výstupní soubor JSON")
    args = parser.parse_args()

    metody = {k: METODY[k] for k in (["MI", "RGB"] if args.zkouska else METODY)}
    vystup = Path(args.vystup) if args.vystup else (
        VYSTUP.with_name("precompute_combinations_zkouska.json") if args.zkouska else VYSTUP)
    nb2.EVALUATION_MODELS = {k: v for k, v in nb2.EVALUATION_MODELS.items() if k in MODELS}
    start = time.time()

    print(f"Načítám data: {args.data}", flush=True)
    df = pd.read_csv(args.data)
    ciselne = df.select_dtypes(include="number").drop(columns=common.TARGET)
    atributy = list(ciselne.columns) + common.CATEGORICAL_FEATURES
    data = nb2.prepare_selection_data(df, atributy, common.CATEGORICAL_FEATURES)

    otisk = {"pocet_radku": len(df), "atributy": atributy, "seed": common.SEED,
             "prah_korelace": PRAH_KORELACE, "prah_vif": PRAH_VIF, "modely": list(nb2.EVALUATION_MODELS)}
    stav = None
    if vystup.exists() and not args.znovu:
        stav = json.loads(vystup.read_text(encoding="utf-8"))
        if stav["meta"]["otisk"] != otisk:
            sys.exit(f"Soubor {vystup.name} vznikl z jiných dat nebo jiného nastavení. "
                     f"Spusťte skript s --znovu, nebo soubor přejmenujte.")
        print(f"Pokračuji v rozpracovaném výpočtu ({vystup.name}).", flush=True)
    if stav is None:
        stav = {"meta": {"otisk": otisk, "hotovo": False, "vychozi": f"111|{VYCHOZI_METODA}|1",
                         "scikit_learn": sklearn.__version__},
                "metody": {}, "konflikty": None, "kombinace": {}, "sady": {}, "skore": {}, "se": {}}

    # --- duplicity ---
    if stav["konflikty"] is None:
        print("Hledám duplicity (korelace, Cramérovo V, rodokmen)…", flush=True)
        stav["konflikty"] = najdi_konflikty(df, ciselne, atributy)
        uloz(stav, vystup)
    konflikty = stav["konflikty"]
    vif = Vif(ciselne)
    print(f"Konfliktů: {len(konflikty)}; atributy s VIF ≥ {PRAH_VIF}: "
          f"{', '.join(a for a, v in vif.spocitej(list(ciselne.columns)).items() if v >= PRAH_VIF)}", flush=True)
    del df

    # --- pořadí rozhodčích metod ---
    for klic, (nazev, popis) in metody.items():
        if klic not in stav["metody"]:
            print(f"Pořadí atributů: {nazev}…", flush=True)
            poradi = poradi_metody(klic, data)
            assert sorted(poradi) == sorted(atributy), f"pořadí metody {klic} neobsahuje všechny atributy"
            stav["metody"][klic] = {"nazev": nazev, "popis": popis, "poradi": poradi}
            uloz(stav, vystup)
    print(f"Pořadí hotová ({cas(time.time() - start)}).", flush=True)

    # --- kombinace: duplicity → (ořez) → výsledná sada ---
    rozhodci = Rozhodci(data, stav)
    volby = [(kor, rod, v, klic, o)
             for klic in metody for kor, rod, v in itertools.product((1, 0), repeat=3) for o in (1, 0)]
    volby.sort(key=lambda x: (x[3] != VYCHOZI_METODA, -sum(x[:3]), -x[4]))   # výchozí kombinace napřed
    t0 = time.time()
    for i, (kor, rod, v, klic, o) in enumerate(volby, 1):
        id_kombinace = f"{kor}{rod}{v}|{klic}|{o}"
        if id_kombinace in stav["kombinace"]:
            continue
        poradi = stav["metody"][klic]["poradi"]
        nazev = ZKRATKY[klic]
        dropped = odstran_duplicity(poradi, nazev, konflikty, vif, data.ciselne, kor, rod, v)
        pryc = {x["atribut"] for x in dropped}
        zbyle = [a for a in poradi if a not in pryc]
        zaznam = {"krivka": None, "se": None, "hranice": None}
        if o:
            k, krivka, se, hranice = orez(zbyle, rozhodci)
            for j, a in enumerate(zbyle[k:], k + 1):
                dropped.append({"atribut": a, "krok": "ořez",
                                 "duvod": f"ořez: {j}. z {len(zbyle)} zbylých atributů v pořadí metody {nazev}; "
                                          f"podle pravidla jedné směrodatné chyby stačí prvních {k}"})
            zbyle = zbyle[:k]
            zaznam = {"krivka": [[k_, z(s)] for k_, s in krivka], "se": z(se), "hranice": z(hranice)}
        zaznam.update(dropped=dropped, sada=rozhodci.id(zbyle))
        stav["kombinace"][id_kombinace] = zaznam
        uloz(stav, vystup)
        print(f"kombinace {i:>3}/{len(volby)}  {id_kombinace:<12} → {len(zbyle):>2} atributů  "
              f"({cas(time.time() - t0)})", flush=True)

    # --- vyhodnocení unikátních sad na testovacím vzorku ---
    sady = [rozhodci.id(atributy)] + [k["sada"] for k in stav["kombinace"].values()]
    sady = [s for s in dict.fromkeys([stav["kombinace"][stav["meta"]["vychozi"]]["sada"]] + sady)]
    zbyva = [s for s in sady if s not in stav["sady"]]
    print(f"Unikátních sad: {len(sady)} (z {len(stav['kombinace'])} kombinací), zbývá vyhodnotit {len(zbyva)}.",
          flush=True)
    t0 = time.time()
    for i, s in enumerate(zbyva, 1):
        stav["sady"][s] = vyhodnot_sadu(s.split("|"), data, rozhodci)
        uloz(stav, vystup)
        prumer = (time.time() - t0) / i
        print(f"sada {i:>3}/{len(zbyva)}  ({len(s.split('|')):>2} atributů)  hotovo za {cas(time.time() - t0)}, "
              f"zbývá asi {cas(prumer * (len(zbyva) - i))}", flush=True)

    stav["meta"].update(hotovo=True, vsechny_atributy=rozhodci.id(atributy),
                        vytvoreno=datetime.now().strftime("%Y-%m-%d %H:%M"))
    uloz(stav, vystup)
    print(f"\nHotovo za {cas(time.time() - start)}. Výsledky jsou v souboru {vystup.name} "
          f"({vystup.stat().st_size / 1e6:.1f} MB).")


if __name__ == "__main__":
    main()
