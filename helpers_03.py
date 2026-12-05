"""Pomůcky k notebooku 03_sampling.ipynb (vzorkování, nevyváženost, práh, learning curve, velikost vzorku).

Srovnání náhodného a stratifikovaného výběru, metody pro nevyvážené třídy, ekonomika prahu, learning
curves a jejich pomůcky, odhad velikosti vzorku (bisekce, progresivní vzorkování, referenční křivka)
a úlohy notebooku 3. Předpočty odhadu velikosti vzorku jsou ve složce results/sample_size
(skript scripts/precompute_sample_size_methods.py). Společné funkce jsou v helpers_common.py.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from IPython.display import HTML, display
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from helpers_common import (
    ChoiceTask,
    ChoicesTask,
    GuidedTask,
    MODELS,
    MODEL_SETTINGS_FILE,
    NumbersTask,
    PROJECT_DIR,
    RESULTS_DIR,
    SEED,
    THRESHOLD,
    Task,
    _c,
    _cislo,
    _presne,
    fmt_number,
    fmt_percent,
    make_model,
    sample_matrix,
    training_sample,
)

__all__ = [
    "FIGURES_DIR",
    "compare_random_stratified",
    "compare_imbalance_methods",
    "CALIBRATION_BINS",
    "CALIBRATION_COLORS",
    "calibration_table",
    "plot_calibration",
    "OFFER_COST",
    "CUSTOMER_VALUE",
    "CAMPAIGN_SUCCESS",
    "CAMPAIGN_THRESHOLDS",
    "ThresholdEconomics",
    "show_threshold_tool",
    "save_model_settings",
    "PRECOMPUTE_SIZES",
    "COMPLEXITY_OPTIONS",
    "PRECOMPUTE_REPEATS",
    "OPTIMUM_SHARE",
    "TIME_TOLERANCE",
    "LEARNING_CURVES_FILE",
    "OTHER_MODELS_DASHES",
    "complexity_label",
    "complexity_value",
    "best_campaign_profit",
    "profit_at_threshold",
    "train_run",
    "load_learning_curves",
    "summarize_curves",
    "optimal_settings",
    "show_optimal_settings",
    "plot_pareto_front",
    "LearningCurveTool",
    "show_learning_curve_tool",
    "evaluate_settings",
    "task_stratified_count",
    "task_imbalance",
    "task_test_profit",
    "task_combination",
    "task_epv_size",
    "task_lc_share",
    "SAMPLE_SIZE_DIR",
    "METHOD_RUNS_FILE",
    "SANDBOX_RUNS_FILE",
    "REFERENCE_CURVES_FILE",
    "LAB_MODELS",
    "MAX_N",
    "GAIN_LIMIT",
    "SMOOTH_WINDOW",
    "load_method_runs",
    "load_sandbox_runs",
    "load_reference_curves",
    "get_runs",
    "get_run",
    "step_models",
    "estimate",
    "is_bisection",
    "trained_count",
    "run_time",
    "lrls",
    "smooth_curve",
    "reference_keys",
    "show_reference_curve",
    "RepeatedRunsTool",
    "show_repeated_runs_tool",
    "task_threshold",
    "task_count_progressive",
    "task_network_runs",
    "task_ttest_why",
    "task_bisection_steps",
    "task_halvings",
    "PROG_DEFAULTS",
    "TOL_OPTIONS",
    "sandbox_trajectory",
    "stop_step",
    "sandbox_progressive",
    "sandbox_bisection",
    "ProgressiveSamplingTool",
    "BisectionTool",
    "show_progressive_sampling_tool",
    "show_bisection_tool",
    "task_network_start",
    "task_ttest_kappa",
    "task_count_bisection_cost",
    "task_factor_three",
]


FIGURES_DIR = PROJECT_DIR / "thesis" / "figures"  # statické grafy pro text práce (PDF)


def _metriky(y, p, prah=THRESHOLD):
    predikce = p >= prah
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
            "precision": precision_score(y, predikce, zero_division=0),
            "recall": recall_score(y, predikce), "F1": f1_score(y, predikce)}


def compare_random_stratified(y, velikosti=(200, 1_000, 5_000), opakovani=50):
    """Podíl churnu v náhodných a stratifikovaných vzorcích (pro každou velikost `opakovani` vzorků)."""
    rng = np.random.RandomState(SEED)
    radky, body = [], []
    for n in velikosti:
        for typ in ("náhodný", "stratifikovaný"):
            podily = []
            for s in range(opakovani):
                if typ == "náhodný":
                    i = rng.choice(len(y), n, replace=False)
                else:
                    i = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=s)[0]
                podily.append(y[i].mean())
            podily = np.array(podily)
            radky.append((n, typ, podily.min(), podily.max(), podily.std()))
            body += [(f"{fmt_number(n)} zákazníků", typ, 100 * p) for p in podily]
    tabulka = pd.DataFrame(radky, columns=["velikost vzorku", "typ vzorku", "nejmenší podíl churnu",
                                           "největší podíl churnu", "směrodatná odchylka"])
    for s in tabulka.columns[2:]:
        tabulka[s] = (100 * tabulka[s]).round(1).astype(str).str.replace(".", ",", regex=False) + " %"

    body = pd.DataFrame(body, columns=["velikost", "typ", "podíl churnu (%)"])
    fig = px.strip(body, x="velikost", y="podíl churnu (%)", color="typ",
                   color_discrete_map={"náhodný": "#eb6834", "stratifikovaný": "#2a78d6"},
                   title=f"Podíl churnu v {opakovani} vzorcích každé velikosti (čára = celý dataset)")
    fig.add_hline(y=100 * y.mean(), line_dash="dot", line_color="grey")
    fig.update_layout(template="plotly_white", height=420, xaxis_fixedrange=True, yaxis_fixedrange=True)
    fig.show(config={"scrollZoom": False, "displayModeBar": False})
    return tabulka.set_index(["velikost vzorku", "typ vzorku"])


def compare_imbalance_methods(data, n=50_000):
    """Gradient boosting na vzorku n zákazníků: bez úprav, s vahami tříd, s undersamplingem a oversamplingem.

    Vyhodnocuje se na validačním vzorku. Vrací tabulku metrik a předpovězené pravděpodobnosti.
    """
    idx = training_sample(data, n)
    X, y = sample_matrix(data, idx)
    rng = np.random.RandomState(SEED)
    churn, zustal = np.where(y == 1)[0], np.where(y == 0)[0]
    pod = np.concatenate([churn, rng.choice(zustal, len(churn), replace=False)])      # undersampling 1 : 1
    nad = np.concatenate([zustal, rng.choice(churn, len(zustal), replace=True)])     # oversampling 1 : 1
    varianty = {
        "bez úprav": (X, y, {}),
        "váhy tříd": (X, y, {"class_weight": "balanced"}),
        "undersampling 1 : 1": (X.iloc[pod], y[pod], {}),
        "oversampling 1 : 1": (X.iloc[nad], y[nad], {}),
    }
    radky, pravdepodobnosti = [], {}
    for nazev, (Xv, yv, nastaveni) in varianty.items():
        m = MODELS["gradient boosting"](**nastaveni).fit(Xv, yv)
        p = m.predict_proba(data.X_va)[:, 1]
        pravdepodobnosti[nazev] = p
        radky.append({"varianta": nazev, "trénovacích záznamů": len(yv),
                      "podíl churnu v tréninku": fmt_percent(yv.mean()), **_metriky(data.y_va, p),
                      "průměrná předpověď": p.mean()})
    tabulka = pd.DataFrame(radky).set_index("varianta").round(3)
    return tabulka, pravdepodobnosti


CALIBRATION_BINS = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.000001]


CALIBRATION_COLORS = {"bez úprav": "#2a78d6", "váhy tříd": "#eb6834",
                   "undersampling 1 : 1": "#1baf7a", "oversampling 1 : 1": "#6250d6"}


def calibration_table(y, p, pasma=CALIBRATION_BINS, min_zakazniku=100):
    """Pro každé pásmo předpovědí: průměrná předpověď, skutečný podíl odcházejících a počet zákazníků.

    Pásma s méně než `min_zakazniku` zákazníky se vynechají, protože podíl v nich je jen šum.
    """
    y, p = np.asarray(y), np.asarray(p)
    pasmo = np.digitize(p, pasma) - 1
    radky = []
    for k in range(len(pasma) - 1):
        v_pasmu = pasmo == k
        if v_pasmu.sum() >= min_zakazniku:
            radky.append({"předpověď": p[v_pasmu].mean(), "skutečnost": y[v_pasmu].mean(),
                          "zákazníků": int(v_pasmu.sum())})
    return pd.DataFrame(radky)


def plot_calibration(y, pravdepodobnosti, soubor="calibration.pdf"):
    """Podklad pro text práce: graf kalibrace, předpověď modelu (osa x) proti skutečnému podílu
    odcházejících (osa y). Kalibrovaný model leží na přerušované diagonále, pod ní jsou modely,
    které riziko nadhodnocují.

    Graf se uloží i do souboru (PDF, vektorový obrázek pro LaTeX); soubor=None ho neuloží.
    Vrací tabulku pásem, ze které je graf nakreslený.
    """
    import matplotlib.pyplot as plt
    fig, osa = plt.subplots(figsize=(6.4, 6))
    osa.plot([0, 1], [0, 1], ls="--", color="#898781", lw=1.2, label="dokonale kalibrovaný model")
    tabulky = []
    for nazev, p in pravdepodobnosti.items():
        t = calibration_table(y, p)
        osa.plot(t["předpověď"], t["skutečnost"], "-o", color=CALIBRATION_COLORS.get(nazev), lw=2, ms=5, label=nazev)
        tabulky.append(t.assign(varianta=nazev))
    osa.set_xlim(0, 1)
    osa.set_ylim(0, 1)
    osa.set_aspect("equal")
    osa.xaxis.set_major_formatter(lambda v, _: fmt_percent(v, 0))
    osa.yaxis.set_major_formatter(lambda v, _: fmt_percent(v, 0))
    osa.set_xlabel("předpověď modelu (pravděpodobnost odchodu)")
    osa.set_ylabel("skutečný podíl odcházejících")
    osa.set_title("Kalibrace modelu bez úprav a s úpravami tříd", fontsize=12)
    osa.grid(alpha=0.3)
    osa.spines[["top", "right"]].set_visible(False)
    osa.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    if soubor:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / soubor, bbox_inches="tight")
        print(f"Graf uložen do souboru {(FIGURES_DIR / soubor).relative_to(PROJECT_DIR)}.")
    plt.show()
    tabulka = pd.concat(tabulky).set_index(["varianta", "zákazníků"]).reset_index("zákazníků")
    return tabulka[["předpověď", "skutečnost", "zákazníků"]].round(3)


OFFER_COST = 100          # Kč za osloveného zákazníka (smyšlené, pro výukové účely)


CUSTOMER_VALUE = 1000    # Kč, které přinese udržený zákazník (smyšlené)


CAMPAIGN_SUCCESS = 30      # % odcházejících, které nabídka opravdu udrží (smyšlené)


CAMPAIGN_THRESHOLDS = np.round(np.arange(0.01, 0.96, 0.01), 2)


def _pocty_podle_prahu(y, p, prahy=CAMPAIGN_THRESHOLDS):
    """Pro každý práh: (počet oslovených, z toho skutečně odcházejících)."""
    y, p = np.asarray(y), np.asarray(p)
    return [(int((p >= t).sum()), int(((p >= t) & (y == 1)).sum())) for t in prahy]


class ThresholdEconomics:
    """Interaktivní pomůcka: student posouvá rozhodovací práh a sleduje, koho kampaň osloví
    a kolik vydělá. Práh se volí na validačním vzorku, test se ukáže jen na požádání
    a jen pro práh nastavený v tu chvíli (podle testu se práh ladit nemá).

    Vše se kreslí do widgetů HTML (žádné plochy Output), aby se výstup ve VS Code nehromadil.
    """

    def __init__(self, y_va, p_va, y_te, p_te, tecek=200):
        self.n_va, self.n_te = len(y_va), len(y_te)
        self.churn_va, self.churn_te = int(np.sum(y_va)), int(np.sum(y_te))
        self.val = _pocty_podle_prahu(y_va, p_va)
        self.test = _pocty_podle_prahu(y_te, p_te)
        # tečky: stratifikovaný náhodný vzorek validačních zákazníků
        rng = np.random.default_rng(SEED)
        y_va, p_va = np.asarray(y_va), np.asarray(p_va)
        k1 = round(tecek * np.mean(y_va))
        i1 = rng.choice(np.where(y_va == 1)[0], k1, replace=False)
        i0 = rng.choice(np.where(y_va == 0)[0], tecek - k1, replace=False)
        self.tecky = [(float(p_va[i]), 1, 28 + rng.random() * 52) for i in i1] + \
                     [(float(p_va[i]), 0, 112 + rng.random() * 136) for i in i0]
        self.k1, self.k0 = k1, tecek - k1
        self._optimum_zobrazeno = False

    # --- výpočty ---

    def _parametry(self):
        if not hasattr(self, "_cena"):
            return OFFER_COST, CUSTOMER_VALUE, CAMPAIGN_SUCCESS / 100
        return (max(self._cena.value, 0), max(self._hodnota.value, 0), min(max(self._uspesnost.value, 0), 100) / 100)

    def _ekonomika(self, osloveno, oduvodneno):
        cena, hodnota, uspesnost = self._parametry()
        naklady = osloveno * cena
        vynos = oduvodneno * uspesnost * hodnota
        return naklady, vynos, vynos - naklady

    def _i(self):
        return int(round(self._prah.value * 100)) - 1

    def optimum(self):
        """Práh s nejvyšším ziskem na validačním vzorku a teoretický práh."""
        zisky = [self._ekonomika(o, tp)[2] for o, tp in self.val]
        i = int(np.argmax(zisky))
        cena, hodnota, uspesnost = self._parametry()
        teorie = cena / (uspesnost * hodnota) if uspesnost * hodnota > 0 else float("nan")
        return CAMPAIGN_THRESHOLDS[i], zisky[i], teorie

    # --- HTML ---

    @staticmethod
    def _metriky(osloveno, oduvodneno, odchazejicich):
        recall = oduvodneno / odchazejicich if odchazejicich else 0
        precision = oduvodneno / osloveno if osloveno else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        return [(fmt_percent(recall, 0), "recall: kolik odcházejících kampaň najde", False),
                (fmt_percent(precision, 0) if osloveno else "–", "precision: kolik oslovených by opravdu odešlo", False),
                (_c(f1, 2), "F1: harmonický průměr precision a recall", False)]

    @staticmethod
    def _kc(x):
        return f"{fmt_number(round(x))} Kč"

    @staticmethod
    def _dlazdice(polozky, sloupcu=3):
        bunky = "".join(
            f"<div style='border:1px solid rgba(128,128,128,.35);border-radius:6px;padding:6px 10px'>"
            f"<div style='font-size:125%;font-weight:600;{'color:#c0392b' if zaporne else ''}'>{hodnota}</div>"
            f"<div style='font-size:85%;opacity:.75'>{popis}</div></div>"
            for hodnota, popis, zaporne in polozky)
        return (f"<div style='display:grid;grid-template-columns:repeat({sloupcu},1fr);gap:8px;margin:6px 0 4px'>"
                f"{bunky}</div>")

    def _svg(self, prah):
        X = lambda p: 40 + p * 600
        c = ["<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 680 300' width='680' "
             "style='max-width:100%;background:white;font-family:sans-serif;font-size:12px'>",
             f"<text x='40' y='16' fill='#444'>odejdou ({self.k1} ze vzorku teček)</text>",
             f"<text x='40' y='100' fill='#444'>zůstanou ({self.k0} ze vzorku teček)</text>",
             "<line x1='40' y1='258' x2='640' y2='258' stroke='#999'/>"]
        for k in range(11):
            p = k / 10
            c.append(f"<line x1='{X(p)}' y1='258' x2='{X(p)}' y2='263' stroke='#999'/>"
                     f"<text x='{X(p)}' y='277' text-anchor='middle' fill='#555'>{_c(p, 1)}</text>")
        c.append("<text x='340' y='295' text-anchor='middle' fill='#444'>pravděpodobnost odchodu podle modelu</text>")
        for p, odejde, y in self.tecky:
            barva = "#D85A30" if odejde else "#888780"
            r = 5 if odejde else 3.5
            if p >= prah:
                c.append(f"<circle cx='{X(p):.1f}' cy='{y:.1f}' r='{r}' fill='{barva}'/>")
            else:
                c.append(f"<circle cx='{X(p):.1f}' cy='{y:.1f}' r='{r}' fill='none' stroke='{barva}' "
                         f"stroke-width='1' opacity='{0.9 if odejde else 0.45}'/>")
        c.append(f"<line x1='{X(prah)}' y1='22' x2='{X(prah)}' y2='256' stroke='#534AB7' stroke-width='2'/>"
                 f"<text x='{X(prah) + 6}' y='34' fill='#534AB7'>oslovit →</text></svg>")
        return "".join(c)

    def _html_validace(self):
        prah = CAMPAIGN_THRESHOLDS[self._i()]
        o, tp = self.val[self._i()]
        naklady, vynos, zisk = self._ekonomika(o, tp)
        h = lambda t: f"<div style='font-weight:600;margin-top:10px'>{t}</div>"
        return (self._svg(prah) +
                f"<div style='font-size:85%;opacity:.75'>Tečky: náhodný vzorek {self.k1 + self.k0} zákazníků "
                f"z validačního vzorku. Plná tečka = zákazník dostane nabídku, oranžová = odejde, šedá = zůstane.</div>" +
                h(f"Validační vzorek ({fmt_number(self.n_va)} zákazníků): metriky při prahu {_c(prah, 2)}") +
                self._dlazdice(self._metriky(o, tp, self.churn_va)) +
                h(f"Validační vzorek ({fmt_number(self.n_va)} zákazníků): kampaň") +
                self._dlazdice([
                    (fmt_number(o), "oslovených zákazníků", False),
                    (fmt_number(tp), "oslovených oprávněně (by odešli)", False),
                    (fmt_number(o - tp), "oslovených zbytečně (by zůstali)", False),
                    (fmt_number(self.churn_va - tp), "přehlédnutých odcházejících", False)], sloupcu=4) +
                h(f"Validační vzorek ({fmt_number(self.n_va)} zákazníků): ekonomika") +
                self._dlazdice([
                    (self._kc(naklady), "náklady = oslovení × cena nabídky", False),
                    (self._kc(vynos), "výnos = oprávněně oslovení × úspěšnost × hodnota", False),
                    (self._kc(zisk), "zisk = výnos − náklady", zisk < 0)]))

    def _html_optimum(self):
        prah, zisk, teorie = self.optimum()
        cena, hodnota, uspesnost = self._parametry()
        zisk_05 = self._ekonomika(*self.val[49])[2]
        return (f"<div style='margin-top:8px'>Nejvyšší zisk na validačním vzorku je <b>{self._kc(zisk)}</b> "
                f"při prahu <b>{_c(prah, 2)}</b>. "
                f"Teoretický práh: {fmt_number(cena)} ÷ ({_c(uspesnost, 2)} × {fmt_number(hodnota)}) = <b>{_c(teorie, 2)}</b>. "
                f"Při výchozím prahu 0,50 by byl zisk {self._kc(zisk_05)}.</div>")

    def _html_test(self):
        prah = CAMPAIGN_THRESHOLDS[self._i()]
        o, tp = self.test[self._i()]
        naklady, vynos, zisk = self._ekonomika(o, tp)
        return (f"<div style='border-top:1px solid rgba(128,128,128,.35);margin-top:12px;padding-top:6px'>"
                f"<div style='font-size:90%'>Práh jsme zvolili podle validačního vzorku, takže zisk výše je jen odhad. "
                f"Skutečné chování ukáže testovací vzorek, který model ani volba prahu neviděly.</div>"
                f"<div style='font-weight:600;margin-top:10px'>Testovací vzorek ({fmt_number(self.n_te)} zákazníků) "
                f"při prahu {_c(prah, 2)}</div>" +
                self._dlazdice(self._metriky(o, tp, self.churn_te)) +
                self._dlazdice([
                    (fmt_number(o), "oslovených zákazníků", False),
                    (fmt_number(tp), "oslovených oprávněně (by odešli)", False),
                    (fmt_number(o - tp), "oslovených zbytečně (by zůstali)", False),
                    (fmt_number(self.churn_te - tp), "přehlédnutých odcházejících", False)], sloupcu=4) +
                self._dlazdice([
                    (self._kc(naklady), "náklady", False),
                    (self._kc(vynos), "výnos", False),
                    (self._kc(zisk), "zisk", zisk < 0)]) +
                "</div>")

    # --- okno ---

    def show(self):
        import ipywidgets as w
        styl = {"description_width": "initial"}
        self._cena = w.IntText(value=OFFER_COST, description="cena nabídky [Kč]:", style=styl,
                               layout=w.Layout(width="200px"))
        self._hodnota = w.IntText(value=CUSTOMER_VALUE, description="udržený zákazník [Kč]:", style=styl,
                                  layout=w.Layout(width="220px"))
        self._uspesnost = w.BoundedIntText(value=CAMPAIGN_SUCCESS, min=0, max=100,
                                           description="úspěšnost kampaně [%]:", style=styl,
                                           layout=w.Layout(width="220px"))
        self._prah = w.FloatSlider(value=0.5, min=0.01, max=0.95, step=0.01, readout_format=".2f",
                                   description="práh:", continuous_update=True, layout=w.Layout(width="680px"))
        tl_optimum = w.Button(description="Zobrazit optimum", layout=w.Layout(width="auto"))
        tl_test = w.Button(description="Ověřit zvolený práh na testovacím vzorku", button_style="primary",
                           layout=w.Layout(width="auto"))
        self._validace, self._opt, self._test = w.HTML(), w.HTML(), w.HTML()
        poznamka = w.HTML("<div style='font-size:85%;opacity:.75'>Výchozí hodnoty parametrů jsou smyšlené pro výukové "
                          "účely, nevycházejí z reálných dat firmy. Můžete je změnit a sledovat, jak se posune "
                          "nejvýhodnější práh.</div>")

        def s_chybou(akce):
            """VS Code chyby z tlačítek a posuvníků nezobrazuje, vypíšeme je proto přímo do pomůcky."""
            def obal(*args):
                try:
                    akce(*args)
                except Exception as chyba:
                    import traceback
                    self._opt.value = (f"<pre style='color:#c0392b;white-space:pre-wrap'>Chyba v pomůcce: "
                                       f"{type(chyba).__name__}: {chyba}\n\n{traceback.format_exc()}</pre>")
            return obal

        @s_chybou
        def zmena(_=None):
            self._test.value = ""                      # test se po každé změně schová
            self._validace.value = self._html_validace()
            if self._optimum_zobrazeno:
                self._opt.value = self._html_optimum()

        @s_chybou
        def ukaz_optimum(_=None):
            self._optimum_zobrazeno = True
            self._opt.value = self._html_optimum()

        @s_chybou
        def ukaz_test(_=None):
            self._test.value = self._html_test()

        for prvek in (self._cena, self._hodnota, self._uspesnost, self._prah):
            prvek.observe(zmena, names="value")
        tl_optimum.on_click(ukaz_optimum)
        tl_test.on_click(ukaz_test)
        zmena()
        display(w.VBox([w.HBox([self._cena, self._hodnota, self._uspesnost]), poznamka, self._prah,
                        self._validace, w.HBox([tl_optimum, tl_test]), self._opt, self._test]))

    def souhrn(self):
        """Tabulka bez widgetů: zisk při výchozím, optimálním a teoretickém prahu na validaci i testu."""
        prah, _, teorie = self.optimum()
        radky = []
        for nazev, t in (("výchozí práh 0,50", 0.5), ("nejvyšší zisk na validaci", prah),
                         ("teoretický práh", round(teorie, 2))):
            i = int(round(t * 100)) - 1
            for vzorek, pocty, n in (("validační", self.val, self.n_va), ("testovací", self.test, self.n_te)):
                o, tp = pocty[i]
                zisk = self._ekonomika(o, tp)[2]
                radky.append({"práh": nazev, "hodnota prahu": t, "vzorek": vzorek, "oslovených": o,
                              "zisk [Kč]": round(zisk), "zisk na 1 000 zákazníků [Kč]": round(zisk / n * 1000)})
        return pd.DataFrame(radky).set_index(["práh", "vzorek"])


def show_threshold_tool(data, n=50_000):
    """Interaktivní pomůcka pro volbu prahu podle ekonomiky retenční kampaně (kapitola 3.2).

    Použije stejný model jako kapitola 3 (gradient boosting bez úprav, trénovací vzorek n zákazníků),
    předpovědi na validačním vzorku slouží k volbě prahu, testovací vzorek k ověření.
    """
    X, y = sample_matrix(data, training_sample(data, n))
    model = MODELS["gradient boosting"]().fit(X, y)
    pomucka = ThresholdEconomics(data.y_va, model.predict_proba(data.X_va)[:, 1],
                             data.y_te, model.predict_proba(data.X_te)[:, 1])
    try:
        pomucka.show()
    except ImportError:
        print("Pro interaktivní pomůcku nainstalujte knihovnu ipywidgets (pip install ipywidgets).")
        display(pomucka.souhrn())
    return pomucka


def save_model_settings(nastaveni, cesta=MODEL_SETTINGS_FILE):
    """Uloží zvolené nastavení každého modelu (velikost vzorku a hloubku stromu) pro notebook 4.

    `nastaveni` je tabulka z řešení kapitoly 4.3 (sloupce „velikost vzorku“ a „hloubka“),
    nebo slovník {model: velikost}, jako v dřívější verzi notebooku.
    """
    if isinstance(nastaveni, pd.DataFrame):
        zapis = {m: {"velikost": int(r["velikost vzorku"]), "hloubka": complexity_value(r["hloubka"])}
                 for m, r in nastaveni.iterrows()}
    else:
        zapis = {m: {"velikost": int(n), "hloubka": None} for m, n in nastaveni.items()}
    Path(cesta).parent.mkdir(parents=True, exist_ok=True)
    Path(cesta).write_text(json.dumps(zapis, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Uloženo do souboru {Path(cesta).name}:")
    for m, v in zapis.items():
        print(f"  {m}: {fmt_number(v['velikost'])} zákazníků, hloubka {complexity_label(m, v['hloubka'])}")


PRECOMPUTE_SIZES = (200, 300, 500, 750, 1_000, 1_500, 2_000, 3_000, 5_000, 10_000, 20_000, 50_000,
                       100_000, 200_000, 400_000, 700_000)


COMPLEXITY_OPTIONS = {                 # None = bez omezení (výchozí nastavení modelu v ostatních kapitolách)
    "logistická regrese": [None],  # hloubku nemá
    "rozhodovací strom": [3, 6, 12, None],
    "random forest": [6, 12, 20, None],
    "gradient boosting": [2, 3, 5, None],   # hloubka každého z mnoha malých stromů
    "neuronová síť": ["1 × 16", "2 × 32", "3 × 64"],  # velikost sítě: počet skrytých vrstev × neuronů ve vrstvě
}


PRECOMPUTE_REPEATS = 5            # kolikrát se každá kombinace natrénuje (pokaždé na jiném vzorku)


OPTIMUM_SHARE = 0.95                # kombinace musí dosáhnout aspoň 95 % nejlepšího PR-AUC modelu


TIME_TOLERANCE = 0.10              # časy lišící se o méně než 10 % bereme jako stejné (měření času kolísá)


LEARNING_CURVES_FILE = RESULTS_DIR / "precompute_learning_curves.json"


OTHER_MODELS_DASHES = {"logistická regrese": "none", "rozhodovací strom": "6 3",
                       "random forest": "2 3", "gradient boosting": "9 3 2 3",
                       "neuronová síť": "4 2 1 2"}   # šedé křivky ostatních modelů


def complexity_label(nazev, hloubka):
    """Hloubka stromu jako text: „6“, „bez omezení“, u logistické regrese „–“."""
    if nazev == "logistická regrese":
        return "–"
    if nazev == "neuronová síť":
        return hloubka
    return "bez omezení" if hloubka is None else str(hloubka)


def complexity_value(popis):
    """Opak funkce popis_hloubky: „6“ → 6, „bez omezení“ a „–“ → None."""
    if isinstance(popis, str) and "×" in popis:
        return popis  # velikost neuronové sítě
    return None if popis in ("–", "bez omezení", None) else int(popis)


def best_campaign_profit(y, p):
    """Práh s nejvyšším ziskem kampaně (výchozí parametry z kapitoly 3.2) a tento zisk.

    Když se kampaň nevyplatí při žádném prahu, je nejlepší ji neposílat: zisk 0, práh None.
    """
    zisky = [tp * CAMPAIGN_SUCCESS / 100 * CUSTOMER_VALUE - o * OFFER_COST
             for o, tp in _pocty_podle_prahu(y, p)]
    i = int(np.argmax(zisky))
    return (float(CAMPAIGN_THRESHOLDS[i]), float(zisky[i])) if zisky[i] > 0 else (None, 0.0)


def profit_at_threshold(y, p, prah):
    """Zisk kampaně při daném prahu (výchozí parametry z kapitoly 3.2); práh None = žádná kampaň."""
    if prah is None:
        return 0.0
    y, p = np.asarray(y), np.asarray(p)
    osloveno, oduvodneno = int((p >= prah).sum()), int(((p >= prah) & (y == 1)).sum())
    return oduvodneno * CAMPAIGN_SUCCESS / 100 * CUSTOMER_VALUE - osloveno * OFFER_COST


def train_run(data, nazev, hloubka, n, opakovani):
    """Jedno natrénování pro předpočet: PR-AUC na tréninku a validaci, čas trénování, zisk na validaci."""
    X, y = sample_matrix(data, training_sample(data, n, opakovani))
    model = make_model(nazev, hloubka)
    t = time.perf_counter()
    model.fit(X, y)
    cas = time.perf_counter() - t
    p_va = model.predict_proba(data.X_va)[:, 1]
    return {"trenink": float(average_precision_score(y, model.predict_proba(X)[:, 1])),
            "validace": float(average_precision_score(data.y_va, p_va)),
            "cas": cas, "zisk": best_campaign_profit(data.y_va, p_va)[1]}


def load_learning_curves(cesta=LEARNING_CURVES_FILE):
    """Načte předpočet learning curves; vrací tabulku s jedním řádkem na každé natrénování."""
    cesta = Path(cesta)
    if not cesta.exists():
        raise FileNotFoundError(
            f"Soubor {cesta.name} chybí. Vytvořte ho skriptem scripts/precompute_learning_curves.py "
            f"(v hlavní složce, kde jsou soubory helpers_*.py, spusťte v terminálu: python scripts/precompute_learning_curves.py).")
    stav = json.loads(cesta.read_text(encoding="utf-8"))
    if not stav["meta"].get("hotovo"):
        print(f"Pozor: předpočet v souboru {cesta.name} ještě není dokončený, chybějící kombinace se nezobrazí.")
    radky = []
    for klic, velikosti in stav["vysledky"].items():
        nazev, hloubka = klic.split("|")
        for n, behy in velikosti.items():
            for r, beh in enumerate(behy):
                radky.append({"model": nazev, "hloubka": hloubka, "velikost": int(n), "opakování": r + 1,
                              "PR-AUC trénink": beh["trenink"], "PR-AUC validace": beh["validace"],
                              "čas [s]": beh["cas"], "zisk [Kč]": beh["zisk"]})
    tabulka = pd.DataFrame(radky)
    tabulka.attrs["meta"] = stav["meta"]
    return tabulka


def summarize_curves(lc):
    """Průměr opakování pro každou kombinaci modelu, hloubky a velikosti vzorku."""
    g = lc.groupby(["model", "hloubka", "velikost"], sort=False)
    s = g[["PR-AUC trénink", "PR-AUC validace", "čas [s]", "zisk [Kč]"]].mean()
    s["mezera"] = s["PR-AUC trénink"] - s["PR-AUC validace"]
    s["rozptyl opakování"] = g["PR-AUC validace"].max() - g["PR-AUC validace"].min()
    return s.reset_index()


def _nejrychlejsi_nad_hranici(s_modelu, podil):
    """Ze všech kombinací jednoho modelu ta nejrychlejší s PR-AUC aspoň `podil` × nejlepší PR-AUC.

    Časy, které se od nejkratšího liší o méně než 10 % (TOLERANCE_CASU), bereme jako stejné,
    protože měření času kolísá; z nich se vybere kombinace s nejvyšším PR-AUC.
    """
    nejlepsi = s_modelu.loc[s_modelu["PR-AUC validace"].idxmax()]
    vhodne = s_modelu[s_modelu["PR-AUC validace"] >= podil * nejlepsi["PR-AUC validace"]]
    stejne_rychle = vhodne[vhodne["čas [s]"] <= (1 + TIME_TOLERANCE) * vhodne["čas [s]"].min()]
    return stejne_rychle.loc[stejne_rychle["PR-AUC validace"].idxmax()], nejlepsi


def optimal_settings(lc, podil=OPTIMUM_SHARE):
    """Pro každý model nejrychlejší kombinace hloubky a velikosti vzorku, která dosáhne aspoň
    95 % nejlepšího PR-AUC na validaci, a srovnání s nejlepší kombinací (nejvyšší PR-AUC).
    Při (skoro) stejném čase rozhoduje vyšší PR-AUC, viz _nejrychlejsi_nad_hranici."""
    s = summarize_curves(lc)
    radky = []
    for nazev, s_modelu in s.groupby("model", sort=False):
        volba, nejlepsi = _nejrychlejsi_nad_hranici(s_modelu, podil)
        radky.append({
            "model": nazev, "hloubka": volba["hloubka"], "velikost vzorku": int(volba["velikost"]),
            "PR-AUC validace": volba["PR-AUC validace"],
            "z nejlepšího PR-AUC": volba["PR-AUC validace"] / nejlepsi["PR-AUC validace"],
            "čas [s]": volba["čas [s]"], "zisk [Kč]": volba["zisk [Kč]"],
            "nejlepší: hloubka": nejlepsi["hloubka"], "nejlepší: velikost": int(nejlepsi["velikost"]),
            "nejlepší: PR-AUC": nejlepsi["PR-AUC validace"], "nejlepší: čas [s]": nejlepsi["čas [s]"],
            "nejlepší: zisk [Kč]": nejlepsi["zisk [Kč]"],
            "zrychlení (×)": nejlepsi["čas [s]"] / volba["čas [s]"],
            "rozdíl zisku [Kč]": volba["zisk [Kč]"] - nejlepsi["zisk [Kč]"]})
    t = pd.DataFrame(radky).set_index("model")
    t.attrs["podil"] = podil
    return t


def _podil_text(x):
    """Podíl nejlepšího PR-AUC v procentech, zaokrouhlený dolů (94,96 % se neukáže jako 95,0 %)."""
    return fmt_percent(np.floor(x * 1000 + 1e-9) / 1000, 1)


def _zisk_text(x):
    return f"{fmt_number(round(x))} Kč"


def _rozdil_zisku_text(rozdil, zisk_nejlepsi):
    """O kolik zvolená kombinace vydělá méně (nebo víc) než nejlepší: v Kč a v procentech zisku nejlepší.
    Kampaň je ziskem v obou případech, jde jen o to, kolik zisku rychlejší kombinace stojí."""
    r = round(rozdil)
    if r == 0:
        return "stejně"
    return f"o {fmt_number(abs(r))} Kč {'méně' if r < 0 else 'víc'} ({fmt_percent(abs(rozdil) / zisk_nejlepsi, 1)})"


def show_optimal_settings(solution):
    """Tabulka řešení. Názvy a formát hodnot jsou stejné jako v dlaždicích pomůcky, takže každé
    číslo jde v pomůcce najít: stačí nastavit model, hloubku a velikost vzorku z tabulky."""
    zvolena, nejlepsi, srovnani = "zvolená kombinace", "nejlepší kombinace (nejvyšší PR-AUC)", "srovnání"
    t = pd.DataFrame(index=solution.index)
    t[(zvolena, "hloubka / velikost sítě")] = solution["hloubka"]
    t[(zvolena, "velikost vzorku")] = solution["velikost vzorku"].map(fmt_number)
    t[(zvolena, "PR-AUC validace")] = solution["PR-AUC validace"].map(_c)
    t[(zvolena, "z nejlepšího PR-AUC")] = solution["z nejlepšího PR-AUC"].map(_podil_text)
    t[(zvolena, "čas trénování")] = solution["čas [s]"].map(_cas_text)
    t[(zvolena, "zisk kampaně")] = solution["zisk [Kč]"].map(_zisk_text)
    t[(srovnani, "kolikrát rychleji než nejlepší")] = solution["zrychlení (×)"].map(lambda x: f"{_c(x, 1)}×")
    t[(srovnani, "zisk zvolené proti nejlepší")] = [
        _rozdil_zisku_text(r, z) for r, z in zip(solution["rozdíl zisku [Kč]"], solution["nejlepší: zisk [Kč]"])]
    t[(nejlepsi, "hloubka / velikost sítě")] = solution["nejlepší: hloubka"]
    t[(nejlepsi, "velikost vzorku")] = solution["nejlepší: velikost"].map(fmt_number)
    t[(nejlepsi, "PR-AUC validace")] = solution["nejlepší: PR-AUC"].map(_c)
    t[(nejlepsi, "čas trénování")] = solution["nejlepší: čas [s]"].map(_cas_text)
    t[(nejlepsi, "zisk kampaně")] = solution["nejlepší: zisk [Kč]"].map(_zisk_text)
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    return t


def _cas_text(s):
    if s < 0.1:
        return f"{_c(s * 1000, 1)} ms"
    if s < 1:
        return f"{_c(s, 2)} s"
    if s < 60:
        return f"{_c(s, 1)} s"
    return f"{_c(s / 60, 1)} min"


def _paretova_hranice(s_modelu):
    """Kombinace, ke kterým neexistuje jiná zároveň rychlejší a lepší (seřazené podle času)."""
    serazene = s_modelu.sort_values(["čas [s]", "PR-AUC validace"], ascending=[True, False])
    hranice, nejlepsi = [], -1.0
    for i, r in serazene.iterrows():
        if r["PR-AUC validace"] > nejlepsi:
            hranice.append(i)
            nejlepsi = r["PR-AUC validace"]
    return serazene.loc[hranice]


def plot_pareto_front(lc, podil=OPTIMUM_SHARE, soubor="pareto_front.pdf"):
    """Podklad pro text práce: čas trénování a PR-AUC všech kombinací hloubky a velikosti vzorku.

    Graf se uloží i do souboru (PDF, vektorový obrázek pro LaTeX); soubor=None ho neuloží.
    """
    import matplotlib.pyplot as plt
    s = summarize_curves(lc)
    modely = list(dict.fromkeys(s["model"]))
    radku = (len(modely) + 1) // 2
    fig, osy = plt.subplots(radku, 2, figsize=(11, 4.1 * radku))
    for osa in osy.ravel()[len(modely):]:
        osa.axis("off")  # lichý počet modelů: prázdné pole vpravo dole
    for osa, nazev in zip(osy.ravel(), modely):
        sm = s[s["model"] == nazev]
        volba, nejlepsi = _nejrychlejsi_nad_hranici(sm, podil)
        hr = _paretova_hranice(sm)
        mimo = sm.drop(hr.index)
        osa.scatter(mimo["čas [s]"], mimo["PR-AUC validace"], s=22, color="#b4b2a9",
                    label="kombinace, která se nevyplatí", zorder=2)
        osa.plot(hr["čas [s]"], hr["PR-AUC validace"], "-o", color="#2a78d6", ms=5, lw=1.5,
                 label="hranice nejlepších kompromisů", zorder=3)
        osa.axhline(podil * nejlepsi["PR-AUC validace"], color="#1D9E75", ls="--", lw=1.2,
                    label=f"{fmt_percent(podil, 0)} nejlepšího PR-AUC", zorder=1)
        osa.scatter([volba["čas [s]"]], [volba["PR-AUC validace"]], s=170, facecolors="none",
                    edgecolors="#1D9E75", linewidths=2, label="zvolená kombinace", zorder=4)
        popis = lambda r: (f"{fmt_number(int(r['velikost']))} zák." if nazev == "logistická regrese"
                           else f"{'síť' if nazev == 'neuronová síť' else 'hloubka'} {r['hloubka']}, {fmt_number(int(r['velikost']))} zák.")
        osa.annotate(popis(volba), (volba["čas [s]"], volba["PR-AUC validace"]), xytext=(10, -16),
                     textcoords="offset points", fontsize=9, color="#0F6E56")
        osa.scatter([nejlepsi["čas [s]"]], [nejlepsi["PR-AUC validace"]], marker="*", s=160, color="#333",
                    label="nejvyšší PR-AUC modelu", zorder=5)
        osa.margins(y=0.08)
        osa.set_xscale("log")
        osa.set_title(nazev, fontsize=12)
        osa.set_xlabel("čas trénování [s] (logaritmická osa)")
        osa.set_ylabel("PR-AUC na validaci")
        osa.grid(alpha=0.3)
        osa.spines[["top", "right"]].set_visible(False)
    ruce, popisky = osy.ravel()[0].get_legend_handles_labels()
    fig.legend(ruce, popisky, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    if soubor:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / soubor, bbox_inches="tight")
        print(f"Graf uložen do souboru {(FIGURES_DIR / soubor).relative_to(PROJECT_DIR)}.")
    plt.show()


class LearningCurveTool:
    """Interaktivní pomůcka: learning curve zvoleného modelu a hloubky, posuvník velikosti vzorku.

    Kreslí se do widgetů HTML (SVG), takže se výstup ve VS Code nehromadí a posuvník reaguje
    už během tažení. Nejlepší kombinace se nikde nevyznačuje; čáru 95 % ukáže až metoda reseni().
    """

    def __init__(self, lc):
        self.lc = lc
        self.s = summarize_curves(lc)
        self.modely = list(dict.fromkeys(lc["model"]))
        self.hloubky = {m: list(dict.fromkeys(lc.loc[lc["model"] == m, "hloubka"])) for m in self.modely}
        self.velikosti = sorted(lc["velikost"].unique())
        self._vybrana_hloubka = {m: h[0] for m, h in self.hloubky.items()}
        self._podil_reseni = None
        nejnizsi = min(lc["PR-AUC validace"].min(), lc["PR-AUC trénink"].min())
        self._y_min = max(0.0, np.floor(nejnizsi * 10) / 10)

    # --- data ---

    def _krivka(self, model, hloubka):
        k = self.s[(self.s["model"] == model) & (self.s["hloubka"] == hloubka)]
        return k.sort_values("velikost")

    def _behy(self, model, hloubka):
        return self.lc[(self.lc["model"] == model) & (self.lc["hloubka"] == hloubka)]

    def _nejlepsi_pr_auc(self, model):
        return self.s.loc[self.s["model"] == model, "PR-AUC validace"].max()

    # --- SVG ---

    def _svg(self, model, hloubka, n, ostatni):
        x0, x1, y0, y1 = 64, 664, 14, 300
        lx0, lx1 = np.log(400), np.log(900_000)
        X = lambda v: x0 + (np.log(v) - lx0) / (lx1 - lx0) * (x1 - x0)
        Y = lambda v: y0 + (1 - (v - self._y_min) / (1 - self._y_min)) * (y1 - y0)
        c = ["<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 680 350' width='680' "
             "style='max-width:100%;background:white;font-family:sans-serif;font-size:12px'>"]
        for k in range(int(round(self._y_min * 10)), 11):
            v = k / 10
            c.append(f"<line x1='{x0}' x2='{x1}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='#e1e0d9'/>"
                     f"<text x='{x0 - 8}' y='{Y(v) + 4:.1f}' text-anchor='end' fill='#666'>{_c(v, 1)}</text>")
        for v in (500, 2_000, 10_000, 50_000, 200_000, 700_000):
            c.append(f"<text x='{X(v):.1f}' y='{y1 + 18}' text-anchor='middle' fill='#666'>{fmt_number(v)}</text>")
        c.append(f"<text x='{(x0 + x1) / 2}' y='{y1 + 40}' text-anchor='middle' fill='#444'>"
                 "počet trénovacích zákazníků (logaritmická osa)</text>"
                 f"<text x='16' y='{(y0 + y1) / 2}' text-anchor='middle' fill='#444' "
                 f"transform='rotate(-90 16 {(y0 + y1) / 2})'>PR-AUC</text>")
        if ostatni:
            for m in self.modely:
                if m == model:
                    continue
                k = self._krivka(m, self._vybrana_hloubka[m])
                body = " ".join(f"{X(v):.1f},{Y(p):.1f}" for v, p in zip(k["velikost"], k["PR-AUC validace"]))
                c.append(f"<polyline points='{body}' fill='none' stroke='#9c9a92' stroke-width='1.5' "
                         f"stroke-dasharray='{OTHER_MODELS_DASHES[m]}'/>")
        if self._podil_reseni:
            hranice = self._podil_reseni * self._nejlepsi_pr_auc(model)
            c.append(f"<line x1='{x0}' x2='{x1}' y1='{Y(hranice):.1f}' y2='{Y(hranice):.1f}' stroke='#1D9E75' "
                     f"stroke-width='1.5' stroke-dasharray='6 4'/>"
                     f"<text x='{x0 + 6}' y='{Y(hranice) - 6:.1f}' fill='#0F6E56'>"
                     f"{fmt_percent(self._podil_reseni, 0)} nejlepšího PR-AUC modelu ({_c(hranice)})</text>")
        c.append(f"<line x1='{X(n):.1f}' x2='{X(n):.1f}' y1='{y0}' y2='{y1}' stroke='#888' stroke-dasharray='4 4'/>")
        k = self._krivka(model, hloubka)
        for sloupec, barva in (("PR-AUC trénink", "#eb6834"), ("PR-AUC validace", "#2a78d6")):
            body = " ".join(f"{X(v):.1f},{Y(p):.1f}" for v, p in zip(k["velikost"], k[sloupec]))
            c.append(f"<polyline points='{body}' fill='none' stroke='{barva}' stroke-width='2'/>")
        for _, b in self._behy(model, hloubka).iterrows():
            r = 3 if b["velikost"] == n else 2.2
            c.append(f"<circle cx='{X(b['velikost']):.1f}' cy='{Y(b['PR-AUC trénink']):.1f}' r='{r}' "
                     f"fill='#eb6834' fill-opacity='.45'/>"
                     f"<circle cx='{X(b['velikost']):.1f}' cy='{Y(b['PR-AUC validace']):.1f}' r='{r}' "
                     f"fill='#2a78d6' fill-opacity='.45'/>")
        for _, b in k.iterrows():
            r = 6 if b["velikost"] == n else 3.5
            for sloupec, barva in (("PR-AUC trénink", "#eb6834"), ("PR-AUC validace", "#2a78d6")):
                c.append(f"<circle cx='{X(b['velikost']):.1f}' cy='{Y(b[sloupec]):.1f}' r='{r}' fill='{barva}' "
                         f"stroke='white' stroke-width='1.5'/>")
        c.append("</svg>")
        return "".join(c)

    def _legenda_ostatnich(self, model):
        """Popis šedých křivek ostatních modelů (typ čáry odlišuje model)."""
        polozky = []
        for m in self.modely:
            if m == model:
                continue
            h = self._vybrana_hloubka[m]
            popis = (m if m == "logistická regrese" else f"{m} ({h})" if m == "neuronová síť"
                     else f"{m} (hloubka {h})")
            polozky.append(f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:16px'>"
                           f"<svg width='26' height='6'><line x1='0' y1='3' x2='26' y2='3' stroke='#9c9a92' "
                           f"stroke-width='1.5' stroke-dasharray='{OTHER_MODELS_DASHES[m]}'/></svg>{popis}</span>")
        return ("<div style='font-size:85%;opacity:.85;margin:0 0 6px'>šedě, validace ostatních modelů: "
                + "".join(polozky) + "</div>")

    @staticmethod
    def _legenda():
        polozka = lambda znak, text: (f"<span style='display:inline-flex;align-items:center;gap:5px;"
                                      f"margin-right:16px'>{znak}{text}</span>")
        cara = lambda b: f"<span style='display:inline-block;width:16px;height:3px;background:{b}'></span>"
        tecka = lambda b, r, o: (f"<span style='display:inline-block;width:{r}px;height:{r}px;border-radius:50%;"
                                 f"background:{b};opacity:{o}'></span>")
        return ("<div style='font-size:85%;opacity:.85;margin:2px 0 6px'>" +
                polozka(cara("#eb6834"), "trénink (zákazníci, na kterých se model učil)") +
                polozka(cara("#2a78d6"), "validace (noví zákazníci)") +
                polozka(tecka("#2a78d6", 6, .45), f"jedno z {PRECOMPUTE_REPEATS} opakování") +
                polozka(tecka("#2a78d6", 10, 1), "průměr opakování") + "</div>")

    def _dlazdice(self, model, hloubka, n):
        b = self._krivka(model, hloubka)
        b = b[b["velikost"] == n].iloc[0]
        nastaveni = ("Logistická regrese hloubku nemá." if model == "logistická regrese"
                     else f"Velikost sítě: {hloubka} (skryté vrstvy × neurony)." if model == "neuronová síť"
                     else f"Hloubka stromu: {hloubka}.")
        polozky = [
            ("velikost vzorku", fmt_number(int(n)), f"Počet trénovacích zákazníků (posuvník). {nastaveni}"),
            ("PR-AUC validace", _c(b["PR-AUC validace"]), "Jak dobře předpovídá nové zákazníky. Tohle číslo nás zajímá."),
            ("z nejlepšího PR-AUC", _podil_text(b["PR-AUC validace"] / self._nejlepsi_pr_auc(model)),
             "PR-AUC validace jako podíl nejlepšího PR-AUC tohoto modelu (ze všech hloubek a velikostí)."),
            ("čas trénování", _cas_text(b["čas [s]"]), "Jak dlouho trvá jedno natrénování modelu."),
            ("zisk kampaně", _zisk_text(b["zisk [Kč]"]),
             "Zisk na validačním vzorku při nejvýhodnějším prahu (kapitola 3.2)."),
            ("PR-AUC trénink", _c(b["PR-AUC trénink"]), "Jak dobře model předpovídá zákazníky, na kterých se učil."),
            ("mezera", _c(b["mezera"]), "Trénink minus validace. Čím větší, tím víc se model učí nazpaměť (přeučení)."),
            ("rozptyl opakování", _c(b["rozptyl opakování"]),
             f"Rozdíl mezi nejlepším a nejhorším z {PRECOMPUTE_REPEATS} opakování na validaci. "
             "Čím menší, tím spolehlivější výsledek."),
        ]
        bunky = "".join(
            f"<div style='border:1px solid rgba(128,128,128,.35);border-radius:6px;padding:6px 10px'>"
            f"<div style='font-weight:600'>{nadpis}</div>"
            f"<div style='font-size:130%;font-weight:600;margin:2px 0'>{hodnota}</div>"
            f"<div style='font-size:85%;opacity:.75'>{popis}</div></div>"
            for nadpis, hodnota, popis in polozky)
        return f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:4px 0'>{bunky}</div>"

    # --- okno ---

    def show(self):
        import ipywidgets as w
        vychozi_model = "gradient boosting" if "gradient boosting" in self.modely else self.modely[-1]
        self._model = w.ToggleButtons(options=self.modely, value=vychozi_model, description="model:")
        self._hloubka = w.ToggleButtons(options=self.hloubky[vychozi_model],
                                        value=self._vybrana_hloubka[vychozi_model], description="hloubka:",
                                        style={"description_width": "initial"})
        popisky = [fmt_number(int(v)) for v in self.velikosti]
        self._velikost = w.SelectionSlider(options=popisky, value=fmt_number(50_000) if fmt_number(50_000) in popisky
                                           else popisky[len(popisky) // 2], description="velikost vzorku:",
                                           continuous_update=True, layout=w.Layout(width="680px"),
                                           style={"description_width": "initial"})
        self._ostatni = w.Checkbox(value=False, description="ukázat validační křivky ostatních modelů")
        self._graf, self._cisla = w.HTML(), w.HTML()
        self._meni_se_model = False

        def s_chybou(akce):
            """VS Code chyby z tlačítek a posuvníků nezobrazuje, vypíšeme je proto přímo do pomůcky."""
            def obal(*args):
                try:
                    akce(*args)
                except Exception as chyba:
                    import traceback
                    self._cisla.value = (f"<pre style='color:#c0392b;white-space:pre-wrap'>Chyba v pomůcce: "
                                         f"{type(chyba).__name__}: {chyba}\n\n{traceback.format_exc()}</pre>")
            return obal

        @s_chybou
        def zmena_modelu(_=None):
            m = self._model.value
            self._meni_se_model = True
            self._hloubka.options = self.hloubky[m]
            self._hloubka.value = self._vybrana_hloubka[m]
            self._meni_se_model = False
            self._hloubka.layout.display = "none" if m == "logistická regrese" else None
            self._hloubka.description = "velikost sítě:" if m == "neuronová síť" else "hloubka:"
            self._prekresli()

        @s_chybou
        def zmena_hloubky(_=None):
            if self._meni_se_model or self._hloubka.value is None:
                return
            self._vybrana_hloubka[self._model.value] = self._hloubka.value
            self._prekresli()

        @s_chybou
        def zmena(_=None):
            self._prekresli()

        self._model.observe(zmena_modelu, names="value")
        self._hloubka.observe(zmena_hloubky, names="value")
        self._velikost.observe(zmena, names="value")
        self._ostatni.observe(zmena, names="value")
        zmena_modelu()
        display(w.VBox([self._model, self._hloubka, self._velikost, self._ostatni, self._graf, self._cisla]))

    def _prekresli(self):
        if not hasattr(self, "_graf"):
            return
        m = self._model.value
        h = self._vybrana_hloubka[m]
        n = int(self._velikost.value.replace(" ", ""))
        self._graf.value = (self._svg(m, h, n, self._ostatni.value) + self._legenda() +
                            (self._legenda_ostatnich(m) if self._ostatni.value else ""))
        self._cisla.value = self._dlazdice(m, h, n)

    def solution(self, podil=OPTIMUM_SHARE):
        """Řešení: pro každý model nejrychlejší kombinace s aspoň 95 % nejlepšího PR-AUC.
        V pomůcce se zároveň objeví čára 95 %."""
        self._podil_reseni = podil
        self._prekresli()
        return optimal_settings(self.lc, podil)


def show_learning_curve_tool(cesta=LEARNING_CURVES_FILE):
    """Načte předpočet learning curves a zobrazí interaktivní pomůcku 4.1 (kapitola 4.3)."""
    lc = load_learning_curves(cesta)
    meta = lc.attrs["meta"]
    print(f"Načteno: {len(lc)} natrénování ({len(summarize_curves(lc))} kombinací modelu, hloubky a velikosti, "
          f"každá {meta['opakovani']}×), předpočet ze dne {meta.get('vytvoreno', '?')}.")
    pomucka = LearningCurveTool(lc)
    try:
        pomucka.show()
    except ImportError:
        print("Pro interaktivní pomůcku nainstalujte knihovnu ipywidgets (pip install ipywidgets).")
    return pomucka


def evaluate_settings(data, solution):
    """Kapitola 5: každý model natrénuje se zvolenou kombinací a s nejlepší kombinací z validace
    a vyhodnotí na testovacím vzorku. Práh kampaně se volí na validaci a na testu se jen použije."""
    radky = []
    for nazev, r in solution.iterrows():
        for varianta, hloubka, n in (("zvolená kombinace", r["hloubka"], r["velikost vzorku"]),
                                     ("nejlepší kombinace", r["nejlepší: hloubka"], r["nejlepší: velikost"])):
            X, y = sample_matrix(data, training_sample(data, int(n)))
            model = make_model(nazev, complexity_value(hloubka))
            t = time.perf_counter()
            model.fit(X, y)
            cas = time.perf_counter() - t
            prah, _ = best_campaign_profit(data.y_va, model.predict_proba(data.X_va)[:, 1])
            p = model.predict_proba(data.X_te)[:, 1]
            radky.append({"model": nazev, "varianta": varianta, "hloubka": hloubka, "velikost vzorku": int(n),
                          "PR-AUC test": average_precision_score(data.y_te, p),
                          "ROC-AUC test": roc_auc_score(data.y_te, p), "čas trénování [s]": cas,
                          "zisk na testu [Kč]": round(profit_at_threshold(data.y_te, p, prah))})
        print(f"{nazev}: hotovo", flush=True)
    tabulka = pd.DataFrame(radky).set_index(["model", "varianta"])
    return tabulka.round({"PR-AUC test": 3, "ROC-AUC test": 3, "čas trénování [s]": 2})


def task_stratified_count(data, n=2_000):
    pocet = round(n * data.podil)
    return Task("number", pocet, tolerance=0, near=5, unit="odcházejících zákazníků",
                hint=f"Stratifikovaný vzorek má stejný podíl churnu jako celý dataset, tedy {fmt_percent(data.podil, 2)}.",
                solution=f"Podíl churnu v celém datasetu je {fmt_percent(data.podil, 2)}, takže {fmt_number(n)} × "
                         f"{_c(data.podil, 4)} ≐ <b>{pocet}</b> odcházejících zákazníků. Funkce "
                         "<code>train_test_split()</code> zaokrouhluje stejně. Stratifikovaný vzorek jich má vždy "
                         "tolik, náhodný vzorek stejné velikosti by jich mohl mít o desítky víc nebo méně.").show()


def task_imbalance(table):
    """Úkol: je model s vahami tříd lepší, když má při prahu 0,5 vyšší recall? (rozhoduje PR-AUC)"""
    bez, vahy = table.loc["bez úprav"], table.loc["váhy tříd"]
    under, over = table.loc["undersampling"], table.loc["oversampling"]
    upravy = table.loc[["váhy tříd", "undersampling", "oversampling"]]
    zahozeno = 1 - under["zákazníků v tréninku"] / bez["zákazníků v tréninku"]
    moznosti = ["Ano: najde skoro dvakrát víc odcházejících zákazníků než model bez úprav.",
                "Ne: zákazníky seřadí hůř, jen posunul jejich pravděpodobnosti odchodu nahoru.",
                "Ano: má vyšší F1, takže vyvažuje precision a recall lépe než model bez úprav.",
                "Nedá se to říct: oba modely se učily na jiném vzorku trénovacích zákazníků."]
    return ChoiceTask(moznosti[1], moznosti, michani="7",
                      feedback={moznosti[0]: "Recall i precision závisí na prahu 0,5. Podívejte se na sloupec, který "
                                             "na prahu nezávisí."},
                      hint="Který sloupec tabulky hodnotí pořadí zákazníků bez ohledu na práh?",
                      solution=f"Ne. PR-AUC, které na prahu nezávisí, má model bez úprav vyšší ({_c(bez['PR-AUC'])} proti "
                               f"{_c(vahy['PR-AUC'])}), takže zákazníky seřadí lépe. Model s vahami tříd má recall "
                               f"{_c(vahy['recall'])} místo {_c(bez['recall'])} jen proto, že posunul pravděpodobnosti "
                               f"nahoru, a přes práh 0,5 tak projde víc zákazníků. F1 má "
                               + ("dokonce nižší" if vahy["F1"] < bez["F1"] else "skoro stejné")
                               + f" ({_c(vahy['F1'])} proti {_c(bez['F1'])}).<br><br>"
                               f"Stejně dopadly i ostatní úpravy. Oversampling má PR-AUC {_c(over['PR-AUC'])} a "
                               f"undersampling vychází nejhůř ({_c(under['PR-AUC'])}), protože zahodí "
                               f"{fmt_percent(zahozeno, 0)} trénovacích dat a model se učí jen z "
                               f"{fmt_number(int(under['zákazníků v tréninku']))} zákazníků.<br><br>"
                               "Posun předpovědí má jednoduchou příčinu. Model s úpravami se učil na datech, kde odcházela "
                               "polovina zákazníků, a proto „si myslí“, že jich odchází mnohem víc (průměrná předpověď "
                               f"{_c(upravy['průměrná předpověď'].min(), 2)} až {_c(upravy['průměrná předpověď'].max(), 2)} "
                               f"místo {_c(bez['průměrná předpověď'], 2)}). Za vyšší recall navíc platí nižší "
                               f"<b>precision</b>: klesla z {_c(bez['precision'])} na {_c(upravy['precision'].min(), 2)} až "
                               f"{_c(upravy['precision'].max(), 2)}"
                               + (", takže víc než polovina označených zákazníků ve skutečnosti neodejde. "
                                  if upravy["precision"].max() < 0.5 else ". ")
                               + "Úpravy tříd tedy model nezlepšily, jen ho jinak nastavily.").show()


def task_test_profit(tool):
    """Úkol: kolik vydělá kampaň na testovacím vzorku při prahu, který je nejvýhodnější na validačním vzorku."""
    prah, zisk_val, teorie = tool.optimum()
    i = int(round(prah * 100)) - 1
    zisk_test = tool._ekonomika(*tool.test[i])[2]
    zisk_test_05 = tool._ekonomika(*tool.test[49])[2]
    okoli = lambda x: (x * 0.995, x * 1.005)
    return GuidedTask([(*okoli(zisk_test), "správně", ""),
                       (*okoli(zisk_val), "blízko", "To je zisk na validačním vzorku. Klikněte v pomůcce na tlačítko "
                                                    "Ověřit zvolený práh na testovacím vzorku."),
                       (*okoli(zisk_test_05), "blízko", f"To je zisk na testu při prahu 0,5. Nastavte nejdřív práh "
                                                        f"{_c(prah, 2)}.")],
                      unit="Kč", label="zisk na testovacím vzorku:",
                      hint=f"Nastavte práh {_c(prah, 2)}, parametry kampaně nechte výchozí a klikněte na tlačítko "
                           "Ověřit zvolený práh na testovacím vzorku. Zisk je na poslední dlaždici.",
                      solution=f"Při prahu {_c(prah, 2)} vydělá kampaň na testovacím vzorku <b>{fmt_number(round(zisk_test))} "
                               f"Kč</b>, o {fmt_percent(1 - zisk_test / zisk_val, 1)} méně, než sliboval validační vzorek "
                               f"({fmt_number(round(zisk_val))} Kč). Odhad z validace je mírně optimistický, protože jsme "
                               "podle něj práh vybrali: ze všech prahů jsme vzali ten, kterému se na validačním vzorku "
                               "náhodou dařilo nejlépe. Proti výchozímu prahu 0,5 "
                               f"({fmt_number(round(zisk_test_05))} Kč na testu) přinese ekonomicky zvolený práh asi o "
                               f"{fmt_percent(zisk_test / zisk_test_05 - 1, 0)} víc. Práh ale ladíme jen na validačním "
                               "vzorku. Kdybychom ho ladili podle testu, přestal by test být nezávislou kontrolou.").show()


def task_combination(lc, model="gradient boosting"):
    r = optimal_settings(lc).loc[model]
    hloubky = [complexity_label(model, h) for h in COMPLEXITY_OPTIONS[model]]
    velikosti = [fmt_number(n) for n in PRECOMPUTE_SIZES]
    odpoved = (r["hloubka"], fmt_number(r["velikost vzorku"]))
    nazev_slozitosti = "velikost sítě" if model == "neuronová síť" else "hloubka"
    return ChoicesTask(odpoved, {nazev_slozitosti: hloubky, "velikost vzorku": velikosti},
                       parts=[f"<b>{odpoved[0]}</b>.",
                              f"<b>{odpoved[1]}</b> zákazníků (PR-AUC {_c(r['PR-AUC validace'])}, "
                              f"{_podil_text(r['z nejlepšího PR-AUC'])} nejlepšího)."],
                       hint="Nejdřív najděte nejlepší PR-AUC modelu (dlaždice ukáže 100,0 %), potom hledejte "
                            "nejmenší čas mezi kombinacemi s aspoň 95,0 %.",
                       solution="Větší vzorky a hlubší stromy přidají jen tisíciny PR-AUC, ale trénování trvá déle. "
                                "Stejné pravidlo pro všechny modely najednou použije buňka pod úlohou.").show()


def task_epv_size(n_features, churn_share, epv=200, model="random forest"):
    """Úkol: kolik zákazníků potřebuje model podle pravidla `epv` událostí na atribut."""
    udalosti = epv * n_features
    odpoved = udalosti / churn_share
    return Task("number", odpoved, tolerance=0.05, near=0.3, relative=True, unit="zákazníků",
                label="potřebný vzorek:",
                hint=f"Nejdřív spočítejte potřebný počet odcházejících zákazníků: {epv} × počet atributů. "
                     "Pak ho vydělte podílem odcházejících.",
                solution=f"{epv} × {n_features} = {fmt_number(udalosti)} odcházejících zákazníků. Odchází jich "
                         f"{fmt_percent(churn_share, 2)}, takže celkem potřebujeme {fmt_number(udalosti)} ÷ "
                         f"{_c(churn_share, 4)} ≐ <b>{fmt_number(int(round(odpoved, -2)))} zákazníků</b>. Stejný odhad "
                         "platí pro neuronovou síť, která má podle studie stejné pravidlo. Jestli odhad sedí, "
                         "ověříme v kapitole 4.3.").show()


def task_lc_share(lc, model, hloubka, velikost, also=None):
    """Úkol: kolik procent nejlepšího PR-AUC model dosáhne při dané velikosti vzorku (jako dlaždice pomůcky).

    `also` = (model, hloubka): druhá kombinace, se kterou řešení výsledek porovná."""
    s = summarize_curves(lc)

    def podil_z_nejlepsiho(m, h):
        k = s[s["model"] == m]
        hodnota = k[(k["hloubka"] == h) & (k["velikost"] == velikost)]["PR-AUC validace"].iloc[0]
        return np.floor(1000 * hodnota / k["PR-AUC validace"].max()) / 10   # dlaždice zaokrouhluje dolů

    def nazev(m, h):
        if m == "logistická regrese":
            return m.capitalize()
        return f"{m.capitalize()} {'velikosti' if m == 'neuronová síť' else 's hloubkou'} {h}"

    podil = podil_z_nejlepsiho(model, hloubka)
    staci = "stačí" if podil >= 100 * OPTIMUM_SHARE else "nestačí"
    reseni = (f"{nazev(model, hloubka)} při {fmt_number(velikost)} zákaznících dosáhne "
              f"<b>{_c(podil, 1)} %</b> nejlepšího PR-AUC, odhad z pravidla tedy {staci} (hranice je 95 %). ")
    if also:
        druhy = podil_z_nejlepsiho(*also)
        reseni += (f"{nazev(*also)} dosáhne při stejné velikosti {_c(druhy, 1)} %, takže tady odhad "
                   f"{'stačí' if druhy >= 100 * OPTIMUM_SHARE else 'také nestačí'}. ")
    reseni += ("Pravidlo pochází z jiných (medicínských) dat a nebere ohled na to, jak silný signál naše atributy "
               "nesou, a potřebnou velikost vzorku proto přesně neurčí. Hodí se jako hrubý odhad, kolik dat "
               "sehnat, ještě než začneme trénovat. Jak daleko je odhad od skutečnosti u ostatních modelů, ukáže "
               "tabulka pod úlohou.")
    return Task("number", podil, tolerance=0.15, near=3, unit="%", label="z nejlepšího PR-AUC:",
                hint="Nahoře v pomůcce zvolte model a velikost sítě (hloubku), posuvníkem velikost vzorku. "
                     "Číslo je na dlaždici „z nejlepšího PR-AUC“.",
                solution=reseni).show()


SAMPLE_SIZE_DIR = RESULTS_DIR / "sample_size"   # předpočty k odhadu velikosti vzorku (scripts/precompute_sample_size_methods.py)


METHOD_RUNS_FILE = SAMPLE_SIZE_DIR / "method_runs.json"


SANDBOX_RUNS_FILE = SAMPLE_SIZE_DIR / "sandbox_runs.json"


REFERENCE_CURVES_FILE = SAMPLE_SIZE_DIR / "reference_learning_curves.json"


LAB_MODELS = ["gradient boosting", "neuronová síť"]


MAX_N = 700_000


GAIN_LIMIT = 0.05            # hranice zisku progresivního vzorkování (výukové nastavení)


SMOOTH_WINDOW = 1.07         # vyhlazení: průměr velikostí vzorku, které se liší nejvýš o 7 % (na jemné mřížce asi 7 sousedů)


def _nacti(cesta, cast):
    cesta = Path(cesta)
    if not cesta.exists():
        raise FileNotFoundError(f"Soubor {cesta.name} chybí. Spusťte v hlavní složce: "
                                f"python scripts/precompute_sample_size_methods.py {cast}")
    return json.loads(cesta.read_text(encoding="utf-8"))


def load_method_runs(cesta=METHOD_RUNS_FILE):
    """Skutečné běhy metod: seznam slovníků (model, metoda, kriterium, beh, kroky)."""
    return _nacti(cesta, "metody")["runs"]


def load_sandbox_runs(cesta=SANDBOX_RUNS_FILE):
    """Pískoviště: každé nastavení posuvníků proběhlo doopravdy jednou (progresivní vzorkování až do konce dat)."""
    return _nacti(cesta, "piskoviste")


def load_reference_curves(cesta=REFERENCE_CURVES_FILE):
    """Referenční křivka (klíč): jeden řádek = jeden model natrénovaný na vzorku velikosti n."""
    return pd.DataFrame(_nacti(cesta, "reference")["runs"]).rename(columns={"opakovani": "opakování"})


_CACHE = {}


def _runs(runs=None):
    if runs is not None:
        return runs
    if "runs" not in _CACHE:
        _CACHE["runs"] = load_method_runs()
    return _CACHE["runs"]


def _sandbox(sb=None):
    if sb is not None:
        return sb
    if "sb" not in _CACHE:
        _CACHE["sb"] = load_sandbox_runs()
    return _CACHE["sb"]


def _ref(ref=None):
    if ref is not None:
        return ref
    if "ref" not in _CACHE:
        _CACHE["ref"] = load_reference_curves()
    return _CACHE["ref"]


def get_runs(runs, model, metoda, kriterium):
    """Všechny běhy jedné varianty (seznam seznamů kroků), seřazené podle čísla běhu."""
    vyber = sorted((r for r in runs if r["model"] == model and r["metoda"] == metoda and r["kriterium"] == kriterium),
                   key=lambda r: r["beh"])
    return [r["kroky"] for r in vyber]


def get_run(runs, model, metoda, kriterium, beh=0):
    """Kroky (snapshoty) jednoho běhu metody; beh je číslováno od 0."""
    return get_runs(runs, model, metoda, kriterium)[beh]


def step_models(step):
    """Modely z jednoho kroku progresivního vzorkování jako tabulka: velikost vzorku, opakování, PR-AUC, čas."""
    return pd.DataFrame(step["modely"], columns=["n", "opakování", "pr_auc", "cas"])


def estimate(kroky):
    """Odhad potřebné velikosti vzorku: bod řady, kde se progresivní vzorkování zastavilo, nebo horní mez bisekce."""
    return kroky[-1]["hi"] if "hi" in kroky[-1] else kroky[-1]["n"]


def is_bisection(kroky):
    return "hi" in kroky[-1]


def trained_count(kroky):
    """Počet natrénovaných modelů a vyzkoušených velikostí vzorku jednoho běhu."""
    if is_bisection(kroky):
        velikosti = len(kroky) + 1                          # maximum, minimum a středy
        return velikosti * len(kroky[0]["pr_auc"][0]), velikosti
    modely = sum(len(k["modely"]) for k in kroky)
    return modely, sum(len(k["velikosti"]) for k in kroky)


def run_time(kroky):
    """Celkový čas trénování jednoho běhu v sekundách."""
    if is_bisection(kroky):
        return float(sum(sum(c) for c in kroky[0]["cas"]) + sum(sum(k["cas"]) for k in kroky[1:]))
    return float(sum(m[3] for k in kroky for m in k["modely"]))


def lrls(near, n):
    """Test sklonu (LRLS, Provost et al., 1999) na modelech z okolí bodu n: sklon, 95% interval a zisk ze zdvojnásobení."""
    from scipy import stats
    fit = stats.linregress(near["n"] / 1000, near["pr_auc"])
    t = stats.t.ppf(0.975, len(near) - 2)
    low, high = fit.slope - t * fit.stderr, fit.slope + t * fit.stderr
    prumer = near["pr_auc"].mean()
    return {"sklon": fit.slope, "low": low, "high": high, "prumer": prumer, "intercept": fit.intercept,
            "zisk": fit.slope * n / 1000 / prumer}


def smooth_curve(ref, model, window=SMOOTH_WINDOW):
    """Průměrné PR-AUC pro každou velikost vzorku a jeho vyhlazení: průměr přes velikosti, které se liší nejvýš o 7 %.
    Na jemné mřížce (po 2 %) to tlumí šum, na hrubé (po 19 %) zůstane průměr jen té jedné velikosti."""
    curve = ref[ref["model"] == model].groupby("n")["pr_auc"].mean()
    log_n = np.log(curve.index.to_numpy())
    hodnoty = curve.to_numpy()
    smooth = pd.Series([hodnoty[np.abs(log_n - x) <= np.log(window)].mean() for x in log_n], index=curve.index)
    return curve, smooth


def _keys_from(d):
    curve, smooth = smooth_curve(d, d["model"].iloc[0])
    best = curve.loc[MAX_N]
    above = smooth >= OPTIMUM_SHARE * best
    pod = above[~above].index
    opt95 = above[above.index > (pod.max() if len(pod) else 0)].index.min()
    f = lambda n: np.interp(np.log(n), np.log(smooth.index), smooth.to_numpy())
    ns = smooth.index[(smooth.index >= 500) & (smooth.index <= MAX_N / 2)]
    gain = pd.Series([f(2 * n) / f(n) - 1 for n in ns], index=ns)
    nad = gain[gain >= GAIN_LIMIT].index
    opt_gain = gain[gain.index > (nad.max() if len(nad) else 0)].index.min()
    return float(best), int(opt95), int(opt_gain), gain


def reference_keys(ref, model, boot=200, seed=0):
    """Klíč z referenční křivky a jeho 95% interval z přelosování opakování (bootstrap):

    opt95    nejmenší vzorek, od kterého vyhlazená křivka zůstane nad 95 % PR-AUC na všech datech (klíč pro bisekci),
    opt_gain nejmenší vzorek, od kterého by zdvojnásobení dat přidalo méně než 5 % (klíč pro progresivní vzorkování)."""
    klic = (id(ref), model, boot)
    if klic in _CACHE:
        return _CACHE[klic]
    d = ref[ref["model"] == model]
    best, opt95, opt_gain, gain = _keys_from(d)
    rng = np.random.default_rng(seed)
    skupiny = [g.index.to_numpy() for _, g in d.groupby("n")]
    vzorky = []
    for _ in range(boot):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in skupiny])
        vzorky.append(_keys_from(d.loc[idx])[1:3])
    vzorky = np.array(vzorky)
    vysledek = {"best": best, "opt95": opt95, "ci95": tuple(int(v) for v in np.percentile(vzorky[:, 0], [2.5, 97.5]).round()),
                "opt_gain": opt_gain, "ci_gain": tuple(int(v) for v in np.percentile(vzorky[:, 1], [2.5, 97.5]).round()),
                "gain": gain}
    _CACHE[klic] = vysledek
    return vysledek


def _svg_curve(ref, model, sirka=640, vyska=270, extra="", klice=("opt95",), ymin=None):
    """Šedá čára = vyhlazená referenční křivka; svislé čárkované čáry = klíče."""
    curve, smooth = smooth_curve(ref, model)
    keys = reference_keys(ref, model)
    x0, x1 = np.log(180), np.log(800_000)
    y0 = max(0, smooth.min() - 0.03) if ymin is None else ymin
    y1 = smooth.max() + 0.02
    X = lambda n: 50 + (np.log(n) - x0) / (x1 - x0) * (sirka - 70)
    Y = lambda v: 22 + (y1 - min(max(v, y0), y1)) / (y1 - y0) * (vyska - 57)
    body = " ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in smooth.items())
    osy = "".join(f"<line x1='{X(n):.1f}' x2='{X(n):.1f}' y1='15' y2='{vyska-35}' stroke='#ddd' stroke-width='0.5'/>"
                  f"<text x='{X(n):.1f}' y='{vyska-20}' font-size='11' text-anchor='middle' fill='#777'>{fmt_number(n)}</text>"
                  for n in (200, 1000, 10_000, 100_000, 700_000))
    ytick = "".join(f"<text x='46' y='{Y(v)+4:.1f}' font-size='11' text-anchor='end' fill='#777'>{_cislo(v, 2)}</text>"
                    f"<line x1='50' x2='{sirka-20}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='#eee' stroke-width='0.5'/>"
                    for v in np.linspace(y0, y1, 4))
    popisky = {"opt95": "optimum (95 % maxima)", "opt_gain": "zisk ze zdvojnásobení pod 5 %"}
    cary = ""
    for i, k in enumerate(klice):            # první klíč popíšeme dole, druhý nahoře, aby se popisky nepřekrývaly
        n = keys[k]
        cary += (f"<line x1='{X(n):.1f}' x2='{X(n):.1f}' y1='15' y2='{vyska-35}' stroke='#6b6a65' stroke-dasharray='4 3'/>"
                 f"<text x='{X(n)+4:.1f}' y='{vyska-42 if i == 0 else 30}' font-size='11' fill='#6b6a65'>{popisky[k]}: {fmt_number(n)}</text>")
    return (f"<svg width='{sirka}' height='{vyska}' style='font-family:sans-serif'>{ytick}{osy}"
            f"<polyline points='{body}' fill='none' stroke='#9c9a92' stroke-width='2'/>{cary}"
            f"<text x='12' y='{(vyska-35)/2:.0f}' font-size='11' fill='#555' transform='rotate(-90 12 {(vyska-35)/2:.0f})' text-anchor='middle'>PR-AUC</text>"
            f"{extra(X, Y) if callable(extra) else extra}"
            f"<text x='{sirka/2}' y='{vyska-4}' font-size='11' text-anchor='middle' fill='#555'>počet trénovacích zákazníků (logaritmická osa)</text></svg>")


def show_reference_curve(ref, model="gradient boosting", bisection=None):
    """Referenční křivka: průměr každé velikosti (tečky), vyhlazená křivka (čára), optimum a kde skončila bisekce."""
    curve, smooth = smooth_curve(ref, model)
    keys = reference_keys(ref, model)

    def tecky(X, Y):
        out = "".join(f"<circle cx='{X(n):.1f}' cy='{Y(v):.1f}' r='2' fill='#2a78d6' opacity='0.6'/>" for n, v in curve.items())
        if bisection:
            out += (f"<line x1='{X(bisection):.1f}' x2='{X(bisection):.1f}' y1='15' y2='235' stroke='#1baf7a' stroke-width='2'/>"
                    f"<text x='{X(bisection) + 4:.1f}' y='30' font-size='11' fill='#1b7f4c'>bisekce: {fmt_number(bisection)}</text>")
        return out
    veta = ""
    if bisection:
        veta = (f" Zelená čára je místo, kde skončila bisekce: {fmt_number(bisection)} zákazníků, tedy "
                f"{_odchylka(bisection, keys['opt95'])} od optima.")
    display(HTML(_svg_curve(ref, model, extra=tecky, klice=("opt95",))
                 + f"<div style='font-size:13px;max-width:640px'><b>{model}:</b> tečky jsou průměrné PR-AUC modelů na jednotlivých "
                   "velikostech vzorku, šedá čára je vyhlazená křivka. Čárkovaná čára je optimum: od této velikosti má křivka "
                   f"aspoň 95 % PR-AUC na všech datech ({fmt_number(keys['opt95'])} zákazníků).{veta}</div>"))


def _odchylka(n, klic):
    return f"{100 * (n / klic - 1):+.0f} %".replace("-", "−")


_KRITERIA_PROG = {"zisk": "zisk při zdvojnásobení dat pod 5 %", "nula": "sklon může být 0 (statisticky)"}


_KRITERIA_BIS = {"cíl": "cíl: 95 % maxima", "t-test": "t-test: rozdíl není významný"}


class RepeatedRunsTool:
    """Pomůcka 4.4 (kapitola 4.8): přehraje opakované běhy progresivního vzorkování se základním nastavením (jiní zákazníci)."""

    def __init__(self, runs=None, ref=None):
        self.runs, self.ref = _runs(runs), _ref(ref)

    def _html(self, model, kriterium, beh):
        kroky = get_run(self.runs, model, "progresivní", kriterium, beh)
        fity = [lrls(step_models(k), k["n"]) for k in kroky]

        def kresli(X, Y):
            out = ""
            for k, f in zip(kroky, fity):
                barva = "#1baf7a" if k["zastavit"] else "#e5484d"
                od, do = min(k["velikosti"]), max(k["velikosti"])
                ys = [f["intercept"] + f["sklon"] * n / 1000 for n in (od, do)]
                out += (f"<line x1='{X(od):.1f}' x2='{X(do):.1f}' y1='{Y(ys[0]):.1f}' y2='{Y(ys[1]):.1f}' "
                        f"stroke='{barva}' stroke-width='3'/>"
                        f"<circle cx='{X(k['n']):.1f}' cy='{Y(f['prumer']):.1f}' r='4' fill='{barva}'/>")
            return out
        stop = kroky[-1]["n"]
        modely, velikosti = trained_count(kroky)
        radky = "".join(
            f"<tr><td>{fmt_number(k['n'])}</td><td>{_cislo(f['prumer'])}</td>"
            f"<td>{_cislo(f['low'], 4).replace('-', '−')} až {_cislo(f['high'], 4).replace('-', '−')}</td>"
            f"<td>{_cislo(100 * f['zisk'], 1)} %</td>"
            f"<td style='color:{'#1b7f4c' if k['zastavit'] else '#c0392b'}'>{'zastavit' if k['zastavit'] else 'pokračovat'}</td></tr>"
            for k, f in zip(kroky, fity))
        return (_svg_curve(self.ref, model, extra=kresli, klice=())
                + f"<div style='margin:6px 0'>Běh {beh + 1} se zastavil u <b>{fmt_number(stop)}</b> zákazníků. Natrénováno {modely} modelů "
                  f"na {velikosti} velikostech vzorku za {_cislo(run_time(kroky), 1)} s.</div>"
                + "<table style='font-size:12px'><tr><th>bod řady</th><th>průměrné PR-AUC</th>"
                  "<th>95% interval sklonu (PR-AUC na 1 000 zákazníků)</th><th>zisk při zdvojnásobení</th><th>rozhodnutí</th></tr>"
                  f"{radky}</table>")

    def show(self):
        import ipywidgets as w
        s = {"description_width": "initial"}
        model = w.Dropdown(style=s, options=LAB_MODELS, value=LAB_MODELS[0], description="model:")
        krit = w.Dropdown(style=s, description="kdy zastavit:")
        beh = w.Dropdown(style=s, description="běh:")
        reset = w.Button(description="Výchozí nastavení")
        out = w.HTML()

        def moznosti(_=None):
            krit.options = [(_KRITERIA_PROG[k], k) for k in _KRITERIA_PROG
                            if get_runs(self.runs, model.value, "progresivní", k)]
            krit.value = krit.options[0][1]
            behy(None)

        def behy(_=None):
            pocet = len(get_runs(self.runs, model.value, "progresivní", krit.value))
            beh.options = [(f"{i + 1} z {pocet}", i) for i in range(pocet)]
            beh.value = 0
            obnov()

        def obnov(_=None):
            try:
                if beh.value is not None:
                    out.value = self._html(model.value, krit.value, beh.value)
            except Exception as chyba:
                out.value = f"<pre style='color:#c0392b'>Chyba v pomůcce: {type(chyba).__name__}: {chyba}</pre>"

        def na_vychozi(_=None):
            model.value = LAB_MODELS[0]
            moznosti()
        model.observe(moznosti, names="value")
        krit.observe(behy, names="value")
        beh.observe(obnov, names="value")
        reset.on_click(na_vychozi)
        moznosti()
        display(w.VBox([w.HBox([model, krit]), w.HBox([beh, reset]), out]))
        return self


def show_repeated_runs_tool(runs=None, ref=None):
    return RepeatedRunsTool(runs, ref).show()


def task_threshold():
    """Hranice zisku z příkladu s kampaní: náklad 15 000 Kč ÷ výnos z 1 % PR-AUC (3 zákazníci × 1 000 Kč) = 5 %."""
    return GuidedTask([(4.5, 5.5, "správně", ""),
                       (14.5, 15.5, "blízko", "Výnos z 1 % jste spočítali jen za jednoho zákazníka. Kolik zákazníků navíc "
                                              "kampaň udrží, když se PR-AUC zlepší o 1 %?"),
                       (0.15, 0.25, "blízko", "Zlomek je obráceně. Hranice je náklad děleno výnosem, ne výnos děleno "
                                               "nákladem."),
                       (0.04, 0.06, "blízko", "Číslo je správně, jen ho zapište v procentech, ne jako podíl."),
                       (499.5, 500.5, "blízko", "Hranici už máte v procentech: 15 000 ÷ 3 000 = 5 znamená 5 %, "
                                                 "stem už nenásobte.")],
                      unit="%", label="hranice zisku:",
                      hint="Nejdřív spočítejte výnos z 1 % zlepšení PR-AUC v korunách (kolik zákazníků navíc a kolik každý "
                           "přinese). Pak náklad na zdvojnásobení dat vydělte tímto výnosem.",
                      solution="Výnos z 1 % zlepšení PR-AUC je 3 × 1 000 = 3 000 Kč, hranice je tedy 15 000 ÷ 3 000 = "
                               "<b>5 %</b>. Zdvojnásobení dat se vyplatí, jen když zlepší PR-AUC aspoň o 5 %. Zisk 9 % by "
                               "přinesl 9 × 3 000 = 27 000 Kč, víc než náklad 15 000 Kč, a metoda pokračuje. Zisk 3,6 % "
                               "přinese jen 10 800 Kč, méně než náklad, a metoda se zastaví. Hranici 5 % používáme ve "
                               "zbytku této kapitoly.").show()


def task_count_progressive():
    """Rozpočet 180 modelů: jaký největší bod řady progresivní vzorkování stihne (n0 = 500, a = 2, 3 velikosti × 10)."""
    return GuidedTask([(*_presne(16_000), "správně", ""),
                       (*_presne(32_000), "blízko", "Jste na dobré cestě, ale o jeden bod řady jste přidali. Sedm bodů by "
                                                     "stálo 7 × 30 = 210 modelů, a to už se do rozpočtu nevejde."),
                       (*_presne(8_000), "blízko", "Jste na dobré cestě, jen vám chybí jeden bod řady. Body 500 až 8 000 "
                                                    "stojí 5 × 30 = 150 modelů a na další bod ještě zbývá. Počítá se i první "
                                                    "bod 500."),
                       (*_presne(6), "blízko", "Šest je počet bodů řady, které se do rozpočtu vejdou. Ptáme se ale na "
                                                "velikost vzorku v posledním z nich."),
                       (5.5, 7, "blízko", "Pozor, bod řady se nedá natrénovat jen zčásti: buď na něj zbude všech 30 modelů, "
                                           "nebo žádný. Kolik celých bodů se vejde a jaký je ten poslední?"),
                       (*_presne(18), "blízko", "Tohle je 180 ÷ 10. Jeden bod řady ale nestojí 10 modelů: v jeho okolí "
                                                 "jsou 3 velikosti vzorku, každá desetkrát.")],
                      unit="zákazníků", label="největší bod řady:",
                      hint="Kolik modelů stojí jeden bod řady (3 velikosti v okolí, každá desetkrát)? Kolik takových bodů "
                           "se vejde do 180 modelů? Pak vypište řadu 500, 1 000, 2 000, … a najděte poslední bod.",
                      solution="Jeden bod řady stojí 3 × 10 = 30 modelů, takže 180 modelů stačí na 180 ÷ 30 = <b>6 bodů</b>: "
                               "500, 1 000, 2 000, 4 000, 8 000 a <b>16 000</b>. Rozpočet tedy dosáhne nejvýš bodu 16 000. "
                               "To ale <b>není odpověď metody</b>, jen strop, který si můžeme dovolit. O tom, kde se metoda zastaví, "
                               "rozhoduje hranice zisku: základní běh se zastavil už u 8 000 zákazníků, protože zisk tam "
                               "klesl pod 5 %, a rozpočet nevyčerpal (natrénoval 150 modelů).").show()


def task_network_runs(runs=None):
    """Nejkratší a nejdelší běh progresivního vzorkování u neuronové sítě."""
    sitove = get_runs(_runs(runs), "neuronová síť", "progresivní", "zisk")
    konce = [estimate(k) for k in sitove]
    plato = ", ".join(f"{_cislo(100 * k[-1]['zisk'], 1).replace('-', '−')} %" for k in sitove if estimate(k) <= 2_000)
    return NumbersTask((min(konce), max(konce)), ["nejkratší běh skončil u", "nejdelší běh skončil u"], tolerance=0,
                       parts=[f"<b>{fmt_number(min(konce))}</b> zákazníků.",
                              f"<b>{fmt_number(max(konce))}</b> zákazníků, tedy {round(max(konce) / min(konce))}× dál."],
                       hint="Přepněte pomůcku na neuronovou síť a projděte všechny běhy v nabídce „běh“.",
                       solution=f"Běhy skončily u {', '.join(fmt_number(n) for n in konce)} zákazníků. Krátké běhy narazily "
                                f"na falešné plato: zisk v posledním bodu vyšel {plato}, tedy síť se na pár tisících "
                                "zákazníků „přestala zlepšovat“ jen náhodou. Jeden běh progresivního vzorkování proto "
                                "u nestabilního modelu nestačí. V praxi metodu pustíme víckrát na různých vzorcích "
                                "a vezmeme největší výsledek, nebo po zastavení natrénujeme pár modelů na čtyřnásobku "
                                "dat a ověříme, že už opravdu nejsou lepší.").show()


def task_ttest_why(runs=None):
    kroky = get_run(_runs(runs), "gradient boosting", "bisekce", "t-test")
    top = np.mean(kroky[0]["pr_auc"][0])
    rozdily = [top - np.mean(k["pr_auc"]) for k in kroky[1:] if not k["dost_dobry"]]
    od, do = min(rozdily), max(rozdily)
    prvni = kroky[1]
    p_text = np.format_float_positional(prvni["p"], precision=2, fractional=False).replace(".", ",")
    moznosti = ["Model se nasytil až na velkých vzorcích, menší vzorky jsou výrazně horší.",
                "Měření je tak přesné, že t-test prokáže i prakticky zanedbatelný rozdíl.",
                "Deset opakování je málo, a t-test proto nemá dost síly rozdíl posoudit.",
                "Jednostranný t-test porovnává největší vzorek vždy sám se sebou."]
    return ChoiceTask(moznosti[1], moznosti,
                      feedback={moznosti[2]: "Je to naopak. Slabý test by rozdíl nepoznal a za dost dobrý by uznal i malý "
                                             "vzorek, takže by bisekce skončila příliš vlevo, ne u maxima. Podívejte se, jak "
                                             "malé jsou p-hodnoty."},
                      hint=f"Porovnejte průměrné PR-AUC středů s maximem {_cislo(top)}. Jak velké jsou rozdíly a jak malé "
                           "jsou p-hodnoty?",
                      solution=f"Středy označené jako horší mají PR-AUC jen o {_cislo(od, 4)} až {_cislo(do, 3)} nižší než "
                               f"maximum, a přesto vyšly p-hodnoty pod 0,05. Například střed {fmt_number(prvni['n'])} je horší "
                               f"o {_cislo(top - np.mean(prvni['pr_auc']), 3)} a p-hodnota vyšla {p_text}: kdyby byl stejně "
                               "dobrý jako maximum, takový rozdíl by náhoda skoro nikdy nevyrobila. Deset modelů na každé "
                               "velikosti kolísá tak málo, že t-test pozná i nepatrný rozdíl, který pro praxi nic neznamená. "
                               "Statisticky významný tedy neznamená důležitý, jen prokazatelně nenulový. Bisekce proto za "
                               "dost dobrý uzná jen vzorek, který se od všech dat skoro neliší, a ten leží skoro na konci. "
                               "Co s tím udělá víc opakování, zjistíte v další úloze.").show()


def task_bisection_steps(runs=None):
    kroky = get_run(_runs(runs), "gradient boosting", "bisekce", "cíl", 0)
    prvni = next((i - 1 for i, k in enumerate(kroky[1:], 1) if not k["dost_dobry"]), len(kroky) - 1)
    lo, hi, n_kroku = kroky[-1]["lo"], kroky[-1]["hi"], len(kroky) - 1

    class IntervalTask(NumbersTask):
        """První políčko je správně kdekoli v posledním intervalu bisekce, druhé (počet kroků) jen přesně."""
        def _spravne(self, i, v):
            return lo <= v <= hi if i == 0 else v == n_kroku

    krok0 = ("Krok 0 (maximum a minimum) nic nepůlí, jen nastaví počáteční interval, takže se do kroků nepočítá. "
             "Počítejte jen vyzkoušené středy.")
    return IntervalTask((hi, n_kroku), ["bisekce skončí u (zákazníků)", "počet kroků"],
                        field_feedback=[[], [(n_kroku + 1, krok0)]],
                        parts=[f"Kdekoli v posledním intervalu <b>{fmt_number(lo)} až {fmt_number(hi)}</b> zákazníků. "
                               "Bisekce ví jen to, že hledaná velikost leží někde v tomto intervalu, a jako výsledek bere "
                               f"horní mez ({fmt_number(hi)}), protože o ní jako jediné ví, že cíl splnila.",
                               f"<b>{n_kroku}</b> kroků."],
                        hint="V pomůcce nastavte gradient boosting, cíl 95 % maxima a κ = 10 (výchozí nastavení). Klikejte na "
                             "„Další krok“, dokud se neobjeví věta Hotovo, nebo klikněte rovnou na „Do konce“. Krok 0 (maximum a "
                             "minimum) se do kroků nepočítá.",
                        solution=f"Prvních {prvni} středů ({fmt_number(kroky[1]['n'])} až {fmt_number(kroky[prvni]['n'])}) "
                                 "cíl splní, a horní mez proto klesá. Pak se střídají středy, které cíl splní a nesplní, až "
                                 "se meze přiblíží na 2 %. Jestli je to dobrý výsledek, ověříme v kapitole 4.7.").show()


def task_halvings():
    return Task("number", 10, tolerance=0, near=0.2, relative=True, unit="kroků", label="počet kroků:",
                hint="Po k krocích je interval zhruba 699 800 ÷ 2ᵏ široký. Pro jaké nejmenší k je to méně než 1 000?",
                solution="Potřebujeme 2ᵏ > 699 800 ÷ 1 000 ≐ 700. 2⁹ = 512 nestačí, 2¹⁰ = 1 024 ano, takže <b>10 kroků</b> "
                         "(interval pak měří asi 680 zákazníků). Každý krok zdvojnásobí přesnost, a proto je bisekce tak levná. "
                         "Naše bisekce ale půlí, dokud horní mez není nejvýš o 2 % větší než dolní. U gradient boostingu kolem 15 000 "
                         "zákazníků to je asi 300 zákazníků, a proto potřebovala 12 kroků.").show()


PROG_DEFAULTS = {"model": "gradient boosting", "n0": 500, "nasobek": 2, "okoli": 1.25, "kriterium": "zisk", "tol": 0.05}


TOL_OPTIONS = [("1 %", 0.01), ("2 %", 0.02), ("5 %", 0.05), ("10 %", 0.10)]


def sandbox_trajectory(sb, model, n0, nasobek, okoli):
    """Celá trajektorie progresivního vzorkování (všechny body řady až do konce dat) pro jedno nastavení."""
    for r in sb["progresivní"]:
        if r["model"] == model and r["n0"] == n0 and r["nasobek"] == nasobek and r["okoli"] == okoli:
            return r["kroky"], r["max_n"]
    raise KeyError(f"nastavení {model}, n0 = {n0}, a = {nasobek}, okolí {okoli} v pískovišti není")


def stop_step(kroky, kriterium, tol=GAIN_LIMIT):
    """Index kroku, ve kterém se metoda zastaví, a jestli se zastavila sama (False = došla na konec dat)."""
    for i, k in enumerate(kroky):
        if (kriterium == "nula" and k["ci"][0] <= 0 <= k["ci"][1]) or (kriterium == "zisk" and k["zisk"] < tol):
            return i, True
    return len(kroky) - 1, False


def sandbox_progressive(sb, model, n0, nasobek, okoli, kriterium, tol=GAIN_LIMIT):
    """Kroky progresivního vzorkování až do zastavení, jako by metoda běžela s tímto nastavením."""
    kroky, max_n = sandbox_trajectory(sb, model, n0, nasobek, okoli)
    i, sama = stop_step(kroky, kriterium, tol)
    return kroky[:i + 1], sama, max_n


def sandbox_bisection(sb, model, kriterium, kappa):
    for r in sb["bisekce"]:
        if r["model"] == model and r["kriterium"] == kriterium and r["kappa"] == kappa:
            return r["kroky"]
    raise KeyError(f"bisekce {model}, {kriterium}, κ = {kappa} v pískovišti není")


def _volby(sb, model, klic):
    return sorted({r[klic] for r in sb["progresivní"] if r["model"] == model})


class ProgressiveSamplingTool:
    """Pomůcka 4.3 k progresivnímu vzorkování (kapitola 4.8): posuvníky nastavení, každé nastavení proběhlo doopravdy (soubor sandbox_runs.json)."""

    def __init__(self, sb=None, ref=None):
        self.sb, self.ref = _sandbox(sb), _ref(ref)

    def _html(self, model, n0, nasobek, okoli, kriterium, tol):
        kroky, sama, max_n = sandbox_progressive(self.sb, model, n0, nasobek, okoli, kriterium, tol)
        fity = [lrls(step_models(k), k["n"]) for k in kroky]

        def kresli(X, Y):
            out = ""
            for j, (k, f) in enumerate(zip(kroky, fity)):
                barva = "#1baf7a" if (j == len(kroky) - 1 and sama) else "#e5484d"
                od, do = min(k["velikosti"]), max(k["velikosti"])
                ys = [f["intercept"] + f["sklon"] * n / 1000 for n in (od, do)]
                out += (f"<line x1='{X(od):.1f}' x2='{X(do):.1f}' y1='{Y(ys[0]):.1f}' y2='{Y(ys[1]):.1f}' "
                        f"stroke='{barva}' stroke-width='3'/>"
                        f"<circle cx='{X(k['n']):.1f}' cy='{Y(f['prumer']):.1f}' r='4' fill='{barva}'/>")
            return out
        stop = kroky[-1]["n"]
        modely, velikosti = trained_count(kroky)
        if sama:
            veta = f"Metoda se zastavila u <b>{fmt_number(stop)}</b> zákazníků."
        else:
            veta = (f"Metoda se <b>nezastavila</b> a došla na konec dat ({fmt_number(stop)} zákazníků je poslední bod řady, "
                    f"další by přesáhl {fmt_number(max_n)}).")
        radky = "".join(
            f"<tr><td>{fmt_number(k['n'])}</td><td>{_cislo(f['prumer'])}</td>"
            f"<td>{_cislo(f['low'], 4).replace('-', '−')} až {_cislo(f['high'], 4).replace('-', '−')}</td>"
            f"<td>{_cislo(100 * f['zisk'], 1).replace('-', '−')} %</td>"
            f"<td style='color:{'#1b7f4c' if (j == len(kroky) - 1 and sama) else '#c0392b'}'>"
            f"{'zastavit' if (j == len(kroky) - 1 and sama) else 'pokračovat'}</td></tr>"
            for j, (k, f) in enumerate(zip(kroky, fity)))
        return (_svg_curve(self.ref, model, extra=kresli, klice=())
                + f"<div style='margin:6px 0'>{veta} Natrénováno {modely} modelů na {velikosti} velikostech vzorku "
                  f"za {_cislo(run_time(kroky), 1)} s.</div>"
                + "<table style='font-size:12px'><tr><th>bod řady</th><th>průměrné PR-AUC</th>"
                  "<th>95% interval sklonu (PR-AUC na 1 000 zákazníků)</th><th>zisk při zdvojnásobení</th><th>rozhodnutí</th></tr>"
                  f"{radky}</table>")

    def show(self):
        import ipywidgets as w
        s = {"description_width": "initial"}
        d = PROG_DEFAULTS
        model = w.Dropdown(style=s, options=LAB_MODELS, value=d["model"], description="model:")
        n0 = w.Dropdown(style=s, description="začátek řady n₀:")
        nasobek = w.Dropdown(style=s, description="násobek a:")
        okoli = w.Dropdown(style=s, description="okolí bodu:")
        krit = w.Dropdown(style=s, options=[("zisk při zdvojnásobení pod hranicí", "zisk"),
                                            ("sklon může být 0 (statisticky)", "nula")], value=d["kriterium"],
                          description="kdy zastavit:")
        tol = w.Dropdown(style=s, options=TOL_OPTIONS, value=d["tol"], description="hranice zisku:")
        reset = w.Button(description="Výchozí nastavení")
        out = w.HTML()
        stav = {"ticho": False}

        def moznosti(_=None):
            stav["ticho"] = True
            n0.options = [(fmt_number(v), v) for v in _volby(self.sb, model.value, "n0")]
            nasobek.options = [(str(v).replace(".", ","), v) for v in _volby(self.sb, model.value, "nasobek")]
            okoli.options = [(f"±{round((v - 1) * 100)} %", v) for v in _volby(self.sb, model.value, "okoli")]
            for c, v in ((n0, d["n0"]), (nasobek, d["nasobek"]), (okoli, d["okoli"])):
                c.value = v if v in [o[1] for o in c.options] else c.options[0][1]
            jen_jedno = len(nasobek.options) == 1
            nasobek.disabled = okoli.disabled = jen_jedno
            stav["ticho"] = False
            obnov()

        def obnov(_=None):
            if stav["ticho"]:
                return
            tol.disabled = krit.value != "zisk"
            try:
                out.value = self._html(model.value, n0.value, nasobek.value, okoli.value, krit.value, tol.value)
            except Exception as chyba:
                out.value = f"<pre style='color:#c0392b'>Chyba v pomůcce: {type(chyba).__name__}: {chyba}</pre>"

        def na_vychozi(_=None):
            stav["ticho"] = True
            model.value, krit.value, tol.value = d["model"], d["kriterium"], d["tol"]
            stav["ticho"] = False
            moznosti()
        model.observe(moznosti, names="value")
        for c in (n0, nasobek, okoli, krit, tol):
            c.observe(obnov, names="value")
        reset.on_click(na_vychozi)
        moznosti()
        display(w.VBox([w.HBox([model, n0]), w.HBox([nasobek, okoli]), w.HBox([krit, tol]), reset, out]))
        return self


class BisectionTool:
    """Pomůcka 4.2 k bisekci (kapitola 4.6): krok za krokem, každé nastavení (kritérium, κ) proběhlo doopravdy."""

    def __init__(self, sb=None, ref=None):
        self.sb, self.ref = _sandbox(sb), _ref(ref)

    def _html(self, model, kriterium, kappa, shown):
        kroky = sandbox_bisection(self.sb, model, kriterium, kappa)
        keys = reference_keys(self.ref, model)
        vidim = kroky[:shown + 1]
        k = vidim[-1]
        top = float(np.mean(kroky[0]["pr_auc"][0]))

        def kresli(X, Y):
            out = (f"<rect x='{X(k['lo']):.1f}' width='{max(X(k['hi']) - X(k['lo']), 2):.1f}' y='15' height='220' "
                   f"fill='#2a78d6' opacity='0.12'/>")
            for j in vidim[1:]:
                barva = "#1baf7a" if j["dost_dobry"] else "#e5484d"
                out += f"<circle cx='{X(j['n']):.1f}' cy='{Y(np.mean(j['pr_auc'])):.1f}' r='5' fill='{barva}'/>"
            out += f"<circle cx='{X(MAX_N):.1f}' cy='{Y(top):.1f}' r='5' fill='#2a78d6'/>"
            return out
        hotovo = shown >= len(kroky) - 1
        radky = "".join(
            f"<tr><td>{j['krok']}</td><td>{fmt_number(j['n'])}</td><td>{_cislo(np.mean(j['pr_auc']))}</td>"
            f"<td>{'' if j.get('p') is None else _cislo(j['p'])}</td>"
            f"<td>{'dost dobrý → horní mez' if j['dost_dobry'] else 'horší → dolní mez'}</td>"
            f"<td>{fmt_number(j['lo'])} až {fmt_number(j['hi'])}</td></tr>" for j in vidim[1:])
        modely, velikosti = trained_count(kroky)
        if hotovo:
            zaver = (f"<div style='margin:6px 0'><b>Hotovo:</b> bisekce skončila u <b>{fmt_number(estimate(kroky))}</b> "
                     f"zákazníků po {len(kroky) - 1} krocích. Vyzkoušela {velikosti} velikostí vzorku (maximum, minimum a "
                     f"{len(kroky) - 1} středů), každou {kappa}×, tedy {modely} natrénovaných modelů za "
                     f"{_cislo(run_time(kroky), 1)} s. Optimum z referenční křivky (95 % maxima): {fmt_number(keys['opt95'])}, odchylka "
                     f"{_odchylka(estimate(kroky), keys['opt95'])}.</div>")
        else:
            zaver = (f"<div style='margin:6px 0'>Krok {shown} z {len(kroky) - 1}. Na maximu (700 000 zákazníků) má model "
                     f"průměrné PR-AUC {_cislo(top)}. Modrá plocha je interval, ve kterém hledáme.</div>")
        return (_svg_curve(self.ref, model, extra=kresli, klice=("opt95",)) + zaver
                + "<table style='font-size:12px'><tr><th>krok</th><th>střed n</th><th>průměrné PR-AUC</th><th>p-hodnota</th>"
                  f"<th>rozhodnutí</th><th>nový interval</th></tr>{radky}</table>")

    def show(self):
        import ipywidgets as w
        s = {"description_width": "initial"}
        model = w.Dropdown(style=s, options=LAB_MODELS, value=LAB_MODELS[0], description="model:")
        krit = w.Dropdown(style=s, description="kdy je vzorek dost dobrý:")
        kappa = w.Dropdown(style=s, description="opakování κ:")
        dalsi, konec, znovu = w.Button(description="Další krok"), w.Button(description="Do konce"), w.Button(description="Od začátku")
        reset = w.Button(description="Výchozí nastavení")
        out = w.HTML()
        stav = {"krok": 0, "ticho": False}

        def obnov(_=None):
            if stav["ticho"] or kappa.value is None:
                return
            try:
                n_kroku = len(sandbox_bisection(self.sb, model.value, krit.value, kappa.value)) - 1
                stav["krok"] = min(stav["krok"], n_kroku)
                out.value = self._html(model.value, krit.value, kappa.value, stav["krok"])
            except Exception as chyba:
                out.value = f"<pre style='color:#c0392b'>Chyba v pomůcce: {type(chyba).__name__}: {chyba}</pre>"

        def od_zacatku(_=None):
            stav["krok"] = 0
            obnov()

        def moznosti(_=None):
            stav["ticho"] = True
            krity = sorted({r["kriterium"] for r in self.sb["bisekce"] if r["model"] == model.value}, key=lambda k: k != "cíl")
            krit.options = [(_KRITERIA_BIS[k], k) for k in krity]
            krit.value = krity[0]
            stav["ticho"] = False
            kappy()

        def kappy(_=None):
            if stav["ticho"]:
                return
            stav["ticho"] = True
            hodnoty = sorted(r["kappa"] for r in self.sb["bisekce"] if r["model"] == model.value and r["kriterium"] == krit.value)
            kappa.options = [(str(v), v) for v in hodnoty]
            kappa.value = 10 if 10 in hodnoty else hodnoty[0]
            stav["ticho"] = False
            od_zacatku()

        def krok(_):
            stav["krok"] += 1
            obnov()

        def do_konce(_):
            stav["krok"] = 99
            obnov()

        def na_vychozi(_=None):
            stav["ticho"] = True
            model.value = LAB_MODELS[0]
            stav["ticho"] = False
            moznosti()
        dalsi.on_click(krok)
        konec.on_click(do_konce)
        znovu.on_click(od_zacatku)
        reset.on_click(na_vychozi)
        model.observe(moznosti, names="value")
        krit.observe(kappy, names="value")
        kappa.observe(od_zacatku, names="value")
        moznosti()
        display(w.VBox([w.HBox([model, krit]), kappa, w.HBox([dalsi, konec, znovu, reset]), out]))
        return self


def show_progressive_sampling_tool(sb=None, ref=None):
    return ProgressiveSamplingTool(sb, ref).show()


def show_bisection_tool(sb=None, ref=None):
    return BisectionTool(sb, ref).show()


def task_network_start(sb=None, ref=None):
    sb = _sandbox(sb)
    kroky, _, _ = sandbox_progressive(sb, "neuronová síť", 200, 2, 1.25, "zisk")
    jinde = sorted({sandbox_progressive(sb, "neuronová síť", n0, 2, 1.25, "zisk")[0][-1]["n"] for n0 in (500, 1000, 2000)})
    return Task("number", kroky[-1]["n"], tolerance=0, near=0.5, relative=True, unit="zákazníků", label="zastaví se u:",
                hint="Přepněte model na neuronovou síť a začátek řady na 200, ostatní nastavení nechte výchozí.",
                solution=f"Metoda se zastaví hned v prvním bodu, u <b>{fmt_number(kroky[-1]['n'])}</b> zákazníků: zisk tam vyšel "
                         f"{_cislo(100 * kroky[-1]['zisk'], 1).replace('-', '−')} %, PR-AUC kolem bodu dokonce klesalo. "
                         "Šedá referenční křivka přitom v tom místě strmě stoupá. Síť se na malých vzorcích učí nevyrovnaně "
                         "a jeden nešťastný úsek stačí, aby metoda uvěřila, že je hotovo. Se začátkem 500 až 2 000 se past "
                         f"neobjeví a síť se zastaví až u {' nebo '.join(fmt_number(n) for n in jinde)} zákazníků. U nestabilních "
                         "modelů je proto rozumné začít řadu výš.").show()


def task_ttest_kappa(sb=None):
    sb = _sandbox(sb)
    konce = {k: estimate(sandbox_bisection(sb, "gradient boosting", "t-test", k)) for k in (5, 10, 20)}
    moznosti = ["Skončí blíž optimu: měření je přesnější, takže bisekce najde správnou velikost spolehlivěji.",
                "Skončí blíž maximu: měření je přesnější, takže t-test rozliší i menší rozdíl od maxima.",
                "Skončí stejně: víc opakování jen prodlouží výpočet, rozhodnutí v jednotlivých krocích se nezmění.",
                "Skončí u menšího vzorku: s víc modely vyjde průměr na středu vyšší a střed projde dřív."]
    return ChoiceTask(moznosti[1], moznosti,
                      feedback={moznosti[0]: "Měření je opravdu přesnější. Pomůže ale t-testu najít optimum? Na co se "
                                             "t-test ptá: jestli střed stačí, nebo jestli je prokazatelně horší než maximum?"},
                      hint="Víc opakování znamená přesnější průměr a menší nejistotu. Jaký nejmenší rozdíl pak t-test dokáže "
                           "rozlišit od náhody?",
                      solution=f"S κ = 5 skončila bisekce s t-testem u {fmt_number(konce[5])}, s κ = 10 u {fmt_number(konce[10])} "
                               f"a s κ = 20 u <b>{fmt_number(konce[20])}</b> zákazníků. Víc opakování měří přesněji, takže t-test "
                               "rozliší od maxima i menší rozdíl a za dost dobrý uzná jen vzorek ještě bližší všem datům. "
                               "Přesnější měření tu tedy dá paradoxně horší odpověď. Měříme tak přesně, že t-test prokáže i "
                               "rozdíl, na kterém v praxi nezáleží, a čím víc modelů natrénujeme, tím je to horší. Potřebujeme "
                               "pravidlo, které řekne, <b>o kolik</b> smí být menší vzorek horší. <b>To je druhé pravidlo, cíl.</b>").show()


def task_count_bisection_cost(runs=None):
    """Kolik modelů natrénuje bisekce s κ = 10 a s κ = 20 (cena přesnosti v počtu modelů)."""
    kroky = get_run(_runs(runs), "gradient boosting", "bisekce", "cíl", 0)
    s = len(kroky) - 1
    krok0 = ("Středy máte spočítané správně. Než ale bisekce začne půlit, natrénuje v kroku 0 modely ještě na "
             "největším a nejmenším vzorku. Přičtěte je.")
    jedna = "Jednu velikost z kroku 0 jste započítali. V kroku 0 se ale trénuje největší i nejmenší vzorek."
    return NumbersTask(((s + 2) * 10, (s + 2) * 20), ["modelů s κ = 10", "modelů s κ = 20"], tolerance=0,
                       field_feedback=[[(s * 10, krok0), ((s + 1) * 10, jedna)],
                                       [(s * 20, krok0), ((s + 1) * 20, jedna)]],
                       parts=[f"({s} + 2) × 10 = <b>{(s + 2) * 10}</b>.",
                              f"({s} + 2) × 20 = <b>{(s + 2) * 20}</b>."],
                       hint="Bisekce trénuje na maximu, na minimu a na každém středu, na každé velikosti κ modelů. "
                            "Nezapomeňte na krok 0 (maximum a minimum).",
                       solution=f"Bisekce vyzkouší {s} středů a k nim maximum a minimum, tedy {s + 2} velikostí vzorku. "
                                "Dvojnásobek opakování tedy stojí dvojnásobek modelů. Platí to ale i pro obvyklou "
                                "learning curve: s κ = 10 stojí 48 × 10 = 480 modelů, s κ = 20 by stála 48 × 20 = 960. "
                                f"Bisekce je tedy víc než {int(480 / ((s + 2) * 10))}× levnější, ať trénujeme 10×, nebo "
                                f"20× (480 proti {(s + 2) * 10} i 960 proti {(s + 2) * 20} je "
                                f"{_cislo(480 / ((s + 2) * 10), 1)}×). Bisekce s cílem tedy skončila u "
                                f"<b>{fmt_number(estimate(kroky))}</b> zákazníků za {(s + 2) * 10} modelů.").show()


def task_factor_three(sb=None):
    """Kde se progresivní vzorkování zastaví s násobkem 3 (ostatní výchozí)."""
    a3, _, _ = sandbox_progressive(_sandbox(sb), "gradient boosting", 500, 3, 1.25, "zisk")
    a2, _, _ = sandbox_progressive(_sandbox(sb), "gradient boosting", 500, 2, 1.25, "zisk")
    rada = lambda kroky: ", ".join(fmt_number(k["n"]) for k in kroky[:-1]) + " a " + fmt_number(kroky[-1]["n"])
    return GuidedTask([(*_presne(a3[-1]["n"]), "správně", ""),
                       (*_presne(a2[-1]["n"]), "blízko", "To je výsledek s násobkem 2. Přepněte v pomůcce násobek na 3."),
                       (*_presne(4500), "blízko", "V bodu 4 500 je zisk ještě nad 5 %, metoda pokračuje k dalšímu bodu řady.")],
                      unit="zákazníků", label="zastaví se u:",
                      hint="V pomůcce nechte výchozí nastavení a změňte jen násobek a na 3. Odpověď najdete pod grafem.",
                      solution=f"Metoda se zastaví u <b>{fmt_number(a3[-1]['n'])}</b> zákazníků, tedy později než s násobkem "
                               f"2, i když dělá větší kroky. S násobkem 2 prochází body {rada(a2)}. V bodu "
                               f"{fmt_number(a2[-1]['n'])} je zisk poprvé pod 5 % ({_cislo(100 * a2[-1]['zisk'], 1)} %). "
                               f"S násobkem 3 prochází body {rada(a3)}. V bodu {fmt_number(a3[-2]['n'])} je zisk ještě "
                               f"{_cislo(100 * a3[-2]['zisk'], 1)} %, takže metoda pokračuje, a další bod řady je až "
                               f"{fmt_number(a3[-1]['n'])}. Větší násobek znamená méně bodů řady, a tedy méně modelů, ale "
                               "metoda může místo, kde se data přestanou vyplácet, přestřelit až a-krát.").show()
