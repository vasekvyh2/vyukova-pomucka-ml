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

from helpers_common import _precision_message  # pobídka, když student zadá číslo s málo desetinnými místy
from helpers_common import (
    CAMPAIGN_SUCCESS,       # ekonomika kampaně je v helpers_common.py, protože ji používá i notebook 4
    CUSTOMER_VALUE,
    OFFER_COST,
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
    _num,
    _exact,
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
    "task_test_cost",
    "task_imbalance",
    "smote_tool",
    "task_smote_points",
    "task_simple_models",
    "task_combination",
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
    "task_bisection_target",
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
    "task_factor_three",
]


FIGURES_DIR = PROJECT_DIR / "thesis" / "figures"  # statické grafy pro text práce (PDF)


def _metrics(y, p, threshold_=THRESHOLD):
    prediction = p >= threshold_
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction), "F1": f1_score(y, prediction)}


def compare_random_stratified(y, velikosti=(200, 1_000, 5_000), opakovani=50):
    """Podíl churnu v náhodných a stratifikovaných vzorcích (pro každou velikost `opakovani` vzorků)."""
    rng = np.random.RandomState(SEED)
    radky, body = [], []
    for n in velikosti:
        for typ in ("náhodný", "stratifikovaný"):
            shares_ = []
            for s in range(opakovani):
                if typ == "náhodný":
                    i = rng.choice(len(y), n, replace=False)
                else:
                    i = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=s)[0]
                shares_.append(y[i].mean())
            shares_ = np.array(shares_)
            radky.append((n, typ, shares_.min(), shares_.max(), shares_.std()))
            body += [(f"{fmt_number(n)} zákazníků", typ, 100 * p) for p in shares_]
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
    churn, stayed_ = np.where(y == 1)[0], np.where(y == 0)[0]
    below_ = np.concatenate([churn, rng.choice(stayed_, len(churn), replace=False)])      # undersampling 1 : 1
    above_ = np.concatenate([stayed_, rng.choice(churn, len(stayed_), replace=True)])     # oversampling 1 : 1
    variants = {
        "bez úprav": (X, y, {}),
        "váhy tříd": (X, y, {"class_weight": "balanced"}),
        "undersampling 1 : 1": (X.iloc[below_], y[below_], {}),
        "oversampling 1 : 1": (X.iloc[above_], y[above_], {}),
    }
    radky, probabilities = [], {}
    for nazev, (Xv, yv, settings_) in variants.items():
        m = MODELS["gradient boosting"](**settings_).fit(Xv, yv)
        p = m.predict_proba(data.X_va)[:, 1]
        probabilities[nazev] = p
        radky.append({"varianta": nazev, "trénovacích záznamů": len(yv),
                      "podíl churnu v tréninku": fmt_percent(yv.mean()), **_metrics(data.y_va, p),
                      "průměrná předpověď": p.mean()})
    tabulka = pd.DataFrame(radky).set_index("varianta").round(3)
    return tabulka, probabilities


CALIBRATION_BINS = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.000001]


CALIBRATION_COLORS = {"bez úprav": "#2a78d6", "váhy tříd": "#eb6834",
                   "undersampling 1 : 1": "#1baf7a", "oversampling 1 : 1": "#6250d6"}


def calibration_table(y, p, bands=CALIBRATION_BINS, min_customers=100):
    """Pro každé pásmo předpovědí: průměrná předpověď, skutečný podíl odcházejících a počet zákazníků.

    Pásma s méně než `min_zakazniku` zákazníky se vynechají, protože podíl v nich je jen šum.
    """
    y, p = np.asarray(y), np.asarray(p)
    band = np.digitize(p, bands) - 1
    radky = []
    for k in range(len(bands) - 1):
        in_band_ = band == k
        if in_band_.sum() >= min_customers:
            radky.append({"předpověď": p[in_band_].mean(), "skutečnost": y[in_band_].mean(),
                          "zákazníků": int(in_band_.sum())})
    return pd.DataFrame(radky)


def plot_calibration(y, probabilities, file_="calibration.pdf"):
    """Podklad pro text práce: graf kalibrace, předpověď modelu (osa x) proti skutečnému podílu
    odcházejících (osa y). Kalibrovaný model leží na přerušované diagonále, pod ní jsou modely,
    které riziko nadhodnocují.

    Graf se uloží i do souboru (PDF, vektorový obrázek pro LaTeX); soubor=None ho neuloží.
    Vrací tabulku pásem, ze které je graf nakreslený.
    """
    import matplotlib.pyplot as plt
    fig, axis_ = plt.subplots(figsize=(6.4, 6))
    axis_.plot([0, 1], [0, 1], ls="--", color="#898781", lw=1.2, label="dokonale kalibrovaný model")
    tables = []
    for nazev, p in probabilities.items():
        t = calibration_table(y, p)
        axis_.plot(t["předpověď"], t["skutečnost"], "-o", color=CALIBRATION_COLORS.get(nazev), lw=2, ms=5, label=nazev)
        tables.append(t.assign(varianta=nazev))
    axis_.set_xlim(0, 1)
    axis_.set_ylim(0, 1)
    axis_.set_aspect("equal")
    axis_.xaxis.set_major_formatter(lambda v, _: fmt_percent(v, 0))
    axis_.yaxis.set_major_formatter(lambda v, _: fmt_percent(v, 0))
    axis_.set_xlabel("předpověď modelu (pravděpodobnost odchodu)")
    axis_.set_ylabel("skutečný podíl odcházejících")
    axis_.set_title("Kalibrace modelu bez úprav a s úpravami tříd", fontsize=12)
    axis_.grid(alpha=0.3)
    axis_.spines[["top", "right"]].set_visible(False)
    axis_.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    if file_:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / file_, bbox_inches="tight")
        print(f"Graf uložen do souboru {(FIGURES_DIR / file_).relative_to(PROJECT_DIR)}.")
    plt.show()
    tabulka = pd.concat(tables).set_index(["varianta", "zákazníků"]).reset_index("zákazníků")
    return tabulka[["předpověď", "skutečnost", "zákazníků"]].round(3)


CAMPAIGN_THRESHOLDS = np.round(np.arange(0.01, 0.96, 0.01), 2)


def _counts_by_threshold(y, p, thresholds_=CAMPAIGN_THRESHOLDS):
    """Pro každý práh: (počet oslovených, z toho skutečně odcházejících)."""
    y, p = np.asarray(y), np.asarray(p)
    return [(int((p >= t).sum()), int(((p >= t) & (y == 1)).sum())) for t in thresholds_]


class ThresholdEconomics:
    """Interaktivní pomůcka: student posouvá rozhodovací práh a sleduje, koho kampaň osloví
    a kolik vydělá. Práh se volí na validačním vzorku, test se ukáže jen na požádání
    a jen pro práh nastavený v tu chvíli (podle testu se práh ladit nemá).

    Vše se kreslí do widgetů HTML (žádné plochy Output), aby se výstup ve VS Code nehromadil.
    """

    def __init__(self, y_va, p_va, y_te, p_te, n_dots=200):
        self.n_va, self.n_te = len(y_va), len(y_te)
        self.churn_va, self.churn_te = int(np.sum(y_va)), int(np.sum(y_te))
        self.val = _counts_by_threshold(y_va, p_va)
        self.test = _counts_by_threshold(y_te, p_te)
        # tečky: stratifikovaný náhodný vzorek validačních zákazníků
        rng = np.random.default_rng(SEED)
        y_va, p_va = np.asarray(y_va), np.asarray(p_va)
        k1 = round(n_dots * np.mean(y_va))
        i1 = rng.choice(np.where(y_va == 1)[0], k1, replace=False)
        i0 = rng.choice(np.where(y_va == 0)[0], n_dots - k1, replace=False)
        self.dots = [(float(p_va[i]), 1, 28 + rng.random() * 52) for i in i1] + \
                     [(float(p_va[i]), 0, 112 + rng.random() * 136) for i in i0]
        self.k1, self.k0 = k1, n_dots - k1
        self._optimum_shown = False

    # --- výpočty ---

    def _params(self):
        if not hasattr(self, "_cena"):
            return OFFER_COST, CUSTOMER_VALUE, CAMPAIGN_SUCCESS / 100
        return (max(self._cena.value, 0), max(self._value_html.value, 0), min(max(self._success_rate.value, 0), 100) / 100)

    def _economics(self, contacted_, justified):
        price, value_, success_rate = self._params()
        costs = contacted_ * price
        revenue = justified * success_rate * value_
        return costs, revenue, revenue - costs

    def _i(self):
        return int(round(self._threshold_html.value * 100)) - 1

    def optimum_(self):
        """Práh s nejvyšším ziskem na validačním vzorku a teoretický práh."""
        gains = [self._economics(o, tp)[2] for o, tp in self.val]
        i = int(np.argmax(gains))
        price, value_, success_rate = self._params()
        theory = price / (success_rate * value_) if success_rate * value_ > 0 else float("nan")
        return CAMPAIGN_THRESHOLDS[i], gains[i], theory

    # --- HTML ---

    @staticmethod
    def _metrics(contacted_, justified, odchazejicich):
        recall = justified / odchazejicich if odchazejicich else 0
        precision = justified / contacted_ if contacted_ else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        return [(fmt_percent(recall, 0), "recall: kolik odcházejících kampaň najde", False),
                (fmt_percent(precision, 0) if contacted_ else "–", "precision: kolik oslovených by opravdu odešlo", False),
                (_c(f1, 2), "F1: harmonický průměr precision a recall", False)]

    @staticmethod
    def _kc(x):
        return f"{fmt_number(round(x))} Kč"

    @staticmethod
    def _tiles(items_, n_columns=3):
        cell_styles = "".join(
            f"<div style='border:1px solid rgba(128,128,128,.35);border-radius:6px;padding:6px 10px'>"
            f"<div style='font-size:125%;font-weight:600;{'color:#c0392b' if negative else ''}'>{value_}</div>"
            f"<div style='font-size:85%;opacity:.75'>{popis}</div></div>"
            for value_, popis, negative in items_)
        return (f"<div style='display:grid;grid-template-columns:repeat({n_columns},1fr);gap:8px;margin:6px 0 4px'>"
                f"{cell_styles}</div>")

    def _svg(self, threshold_):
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
        for p, leaves, y in self.dots:
            colour = "#D85A30" if leaves else "#888780"
            r = 5 if leaves else 3.5
            if p >= threshold_:
                c.append(f"<circle cx='{X(p):.1f}' cy='{y:.1f}' r='{r}' fill='{colour}'/>")
            else:
                c.append(f"<circle cx='{X(p):.1f}' cy='{y:.1f}' r='{r}' fill='none' stroke='{colour}' "
                         f"stroke-width='1' opacity='{0.9 if leaves else 0.45}'/>")
        c.append(f"<line x1='{X(threshold_)}' y1='22' x2='{X(threshold_)}' y2='256' stroke='#534AB7' stroke-width='2'/>"
                 f"<text x='{X(threshold_) + 6}' y='34' fill='#534AB7'>oslovit →</text></svg>")
        return "".join(c)

    def _html_validation(self):
        threshold_ = CAMPAIGN_THRESHOLDS[self._i()]
        o, tp = self.val[self._i()]
        costs, revenue, zisk = self._economics(o, tp)
        h = lambda t: f"<div style='font-weight:600;margin-top:10px'>{t}</div>"
        return (self._svg(threshold_) +
                f"<div style='font-size:85%;opacity:.75'>Tečky: náhodný vzorek {self.k1 + self.k0} zákazníků "
                f"z validačního vzorku. Plná tečka = zákazník dostane nabídku, oranžová = odejde, šedá = zůstane.</div>" +
                h(f"Validační vzorek ({fmt_number(self.n_va)} zákazníků): metriky při prahu {_c(threshold_, 2)}") +
                self._tiles(self._metrics(o, tp, self.churn_va)) +
                h(f"Validační vzorek ({fmt_number(self.n_va)} zákazníků): kampaň") +
                self._tiles([
                    (fmt_number(o), "oslovených zákazníků", False),
                    (fmt_number(tp), "oslovených oprávněně (by odešli)", False),
                    (fmt_number(o - tp), "oslovených zbytečně (by zůstali)", False),
                    (fmt_number(self.churn_va - tp), "přehlédnutých odcházejících", False)], n_columns=4) +
                h(f"Validační vzorek ({fmt_number(self.n_va)} zákazníků): ekonomika") +
                self._tiles([
                    (self._kc(costs), "náklady = oslovení × cena nabídky", False),
                    (self._kc(revenue), "výnos = oprávněně oslovení × úspěšnost × hodnota", False),
                    (self._kc(zisk), "zisk = výnos − náklady", zisk < 0)]))

    def _html_optimum_box(self):
        threshold_, zisk, theory = self.optimum_()
        price, value_, success_rate = self._params()
        gain_05 = self._economics(*self.val[49])[2]
        return (f"<div style='margin-top:8px'>Nejvyšší zisk na validačním vzorku je <b>{self._kc(zisk)}</b> "
                f"při prahu <b>{_c(threshold_, 2)}</b>. "
                f"Teoretický práh: {fmt_number(price)} ÷ ({_c(success_rate, 2)} × {fmt_number(value_)}) = <b>{_c(theory, 2)}</b>. "
                f"Při výchozím prahu 0,50 by byl zisk {self._kc(gain_05)}.</div>")

    def _html_test_box(self):
        threshold_ = CAMPAIGN_THRESHOLDS[self._i()]
        o, tp = self.test[self._i()]
        costs, revenue, zisk = self._economics(o, tp)
        return (f"<div style='border-top:1px solid rgba(128,128,128,.35);margin-top:12px;padding-top:6px'>"
                f"<div style='font-size:90%'>Práh jsme zvolili podle validačního vzorku, takže zisk výše je jen odhad. "
                f"Skutečné chování ukáže testovací vzorek, který model ani volba prahu neviděly.</div>"
                f"<div style='font-weight:600;margin-top:10px'>Testovací vzorek ({fmt_number(self.n_te)} zákazníků) "
                f"při prahu {_c(threshold_, 2)}</div>" +
                self._tiles(self._metrics(o, tp, self.churn_te)) +
                self._tiles([
                    (fmt_number(o), "oslovených zákazníků", False),
                    (fmt_number(tp), "oslovených oprávněně (by odešli)", False),
                    (fmt_number(o - tp), "oslovených zbytečně (by zůstali)", False),
                    (fmt_number(self.churn_te - tp), "přehlédnutých odcházejících", False)], n_columns=4) +
                self._tiles([
                    (self._kc(costs), "náklady", False),
                    (self._kc(revenue), "výnos", False),
                    (self._kc(zisk), "zisk", zisk < 0)]) +
                "</div>")

    # --- okno ---

    def show(self):
        import ipywidgets as w
        style_ = {"description_width": "initial"}
        self._cena = w.IntText(value=OFFER_COST, description="cena nabídky [Kč]:", style=style_,
                               layout=w.Layout(width="200px"))
        self._value_html = w.IntText(value=CUSTOMER_VALUE, description="udržený zákazník [Kč]:", style=style_,
                                  layout=w.Layout(width="220px"))
        self._success_rate = w.BoundedIntText(value=CAMPAIGN_SUCCESS, min=0, max=100,
                                           description="úspěšnost kampaně [%]:", style=style_,
                                           layout=w.Layout(width="220px"))
        self._threshold_html = w.FloatSlider(value=0.5, min=0.01, max=0.95, step=0.01, readout_format=".2f",
                                   description="práh:", continuous_update=True, layout=w.Layout(width="680px"))
        btn_optimum = w.Button(description="Zobrazit optimum", layout=w.Layout(width="auto"))
        btn_test = w.Button(description="Ověřit zvolený práh na testovacím vzorku", button_style="primary",
                           layout=w.Layout(width="auto"))
        self._validation, self._opt, self._test = w.HTML(), w.HTML(), w.HTML()
        remark = w.HTML("<div style='font-size:85%;opacity:.75'>Výchozí hodnoty parametrů jsou smyšlené pro výukové "
                          "účely, nevycházejí z reálných dat firmy. Můžete je změnit a sledovat, jak se posune "
                          "nejvýhodnější práh.</div>")

        def with_error(actions):
            """VS Code chyby z tlačítek a posuvníků nezobrazuje, vypíšeme je proto přímo do pomůcky."""
            def wrapper_box(*args):
                try:
                    actions(*args)
                except Exception as chyba:
                    import traceback
                    self._opt.value = (f"<pre style='color:#c0392b;white-space:pre-wrap'>Chyba v pomůcce: "
                                       f"{type(chyba).__name__}: {chyba}\n\n{traceback.format_exc()}</pre>")
            return wrapper_box

        @with_error
        def change_(_=None):
            self._test.value = ""                      # test se po každé změně schová
            self._validation.value = self._html_validation()
            if self._optimum_shown:
                self._opt.value = self._html_optimum_box()

        @with_error
        def show_optimum(_=None):
            self._optimum_shown = True
            self._opt.value = self._html_optimum_box()

        @with_error
        def show_test(_=None):
            self._test.value = self._html_test_box()

        for widget in (self._cena, self._value_html, self._success_rate, self._threshold_html):
            widget.observe(change_, names="value")
        btn_optimum.on_click(show_optimum)
        btn_test.on_click(show_test)
        change_()
        display(w.VBox([w.HBox([self._cena, self._value_html, self._success_rate]), remark, self._threshold_html,
                        self._validation, w.HBox([btn_optimum, btn_test]), self._opt, self._test]))

    def summary_(self):
        """Tabulka bez widgetů: zisk při výchozím, optimálním a teoretickém prahu na validaci i testu."""
        threshold_, _, theory = self.optimum_()
        radky = []
        for nazev, t in (("výchozí práh 0,50", 0.5), ("nejvyšší zisk na validaci", threshold_),
                         ("teoretický práh", round(theory, 2))):
            i = int(round(t * 100)) - 1
            for vzorek, counts_, n in (("validační", self.val, self.n_va), ("testovací", self.test, self.n_te)):
                o, tp = counts_[i]
                zisk = self._economics(o, tp)[2]
                radky.append({"práh": nazev, "hodnota prahu": t, "vzorek": vzorek, "oslovených": o,
                              "zisk [Kč]": round(zisk), "zisk na 1 000 zákazníků [Kč]": round(zisk / n * 1000)})
        return pd.DataFrame(radky).set_index(["práh", "vzorek"])


def show_threshold_tool(data, n=50_000):
    """Interaktivní pomůcka pro volbu prahu podle ekonomiky retenční kampaně (kapitola 5.2).

    Použije stejný model jako kapitola 3 (gradient boosting bez úprav, trénovací vzorek n zákazníků),
    předpovědi na validačním vzorku slouží k volbě prahu, testovací vzorek k ověření.
    """
    X, y = sample_matrix(data, training_sample(data, n))
    model = MODELS["gradient boosting"]().fit(X, y)
    tool = ThresholdEconomics(data.y_va, model.predict_proba(data.X_va)[:, 1],
                             data.y_te, model.predict_proba(data.X_te)[:, 1])
    try:
        tool.show()
    except ImportError:
        print("Pro interaktivní pomůcku nainstalujte knihovnu ipywidgets (pip install ipywidgets).")
        display(tool.summary_())
    return tool


def save_model_settings(settings_, path_=MODEL_SETTINGS_FILE):
    """Uloží zvolené nastavení každého modelu (velikost vzorku a hloubku stromu) pro notebook 4.

    `nastaveni` je tabulka z řešení kapitoly 4.3 (sloupce „velikost vzorku“ a „hloubka“),
    nebo slovník {model: velikost}, jako v dřívější verzi notebooku.
    """
    if isinstance(settings_, pd.DataFrame):
        record = {m: {"velikost": int(r["velikost vzorku"]), "hloubka": complexity_value(r["hloubka"])}
                 for m, r in settings_.iterrows()}
    else:
        record = {m: {"velikost": int(n), "hloubka": None} for m, n in settings_.items()}
    Path(path_).parent.mkdir(parents=True, exist_ok=True)
    Path(path_).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Uloženo do souboru {Path(path_).name}:")
    for m, v in record.items():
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
    """Práh s nejvyšším ziskem kampaně (výchozí parametry z kapitoly 5.2) a tento zisk.

    Když se kampaň nevyplatí při žádném prahu, je nejlepší ji neposílat: zisk 0, práh None.
    """
    gains = [tp * CAMPAIGN_SUCCESS / 100 * CUSTOMER_VALUE - o * OFFER_COST
             for o, tp in _counts_by_threshold(y, p)]
    i = int(np.argmax(gains))
    return (float(CAMPAIGN_THRESHOLDS[i]), float(gains[i])) if gains[i] > 0 else (None, 0.0)


def profit_at_threshold(y, p, threshold_):
    """Zisk kampaně při daném prahu (výchozí parametry z kapitoly 5.2); práh None = žádná kampaň."""
    if threshold_ is None:
        return 0.0
    y, p = np.asarray(y), np.asarray(p)
    contacted_, justified = int((p >= threshold_).sum()), int(((p >= threshold_) & (y == 1)).sum())
    return justified * CAMPAIGN_SUCCESS / 100 * CUSTOMER_VALUE - contacted_ * OFFER_COST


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


def load_learning_curves(path_=LEARNING_CURVES_FILE):
    """Načte předpočet learning curves; vrací tabulku s jedním řádkem na každé natrénování."""
    path_ = Path(path_)
    if not path_.exists():
        raise FileNotFoundError(
            f"Soubor {path_.name} chybí. Vytvořte ho skriptem scripts/precompute_learning_curves.py "
            f"(v hlavní složce projektu spusťte v terminálu: python scripts/precompute_learning_curves.py).")
    state_ = json.loads(path_.read_text(encoding="utf-8"))
    if not state_["meta"].get("hotovo"):
        print(f"Pozor: předpočet v souboru {path_.name} ještě není dokončený, chybějící kombinace se nezobrazí.")
    radky = []
    for key_, velikosti in state_["vysledky"].items():
        nazev, hloubka = key_.split("|")
        for n, behy in velikosti.items():
            for r, beh in enumerate(behy):
                radky.append({"model": nazev, "hloubka": hloubka, "velikost": int(n), "opakování": r + 1,
                              "PR-AUC trénink": beh["trenink"], "PR-AUC validace": beh["validace"],
                              "čas [s]": beh["cas"], "zisk [Kč]": beh["zisk"]})
    tabulka = pd.DataFrame(radky)
    tabulka.attrs["meta"] = state_["meta"]
    return tabulka


def summarize_curves(lc):
    """Průměr opakování pro každou kombinaci modelu, hloubky a velikosti vzorku."""
    g = lc.groupby(["model", "hloubka", "velikost"], sort=False)
    s = g[["PR-AUC trénink", "PR-AUC validace", "čas [s]", "zisk [Kč]"]].mean()
    s["mezera"] = s["PR-AUC trénink"] - s["PR-AUC validace"]
    s["rozptyl opakování"] = g["PR-AUC validace"].max() - g["PR-AUC validace"].min()
    return s.reset_index()


def _fastest_above_threshold(s_model, podil):
    """Ze všech kombinací jednoho modelu ta nejrychlejší s PR-AUC aspoň `podil` × nejlepší PR-AUC.

    Časy, které se od nejkratšího liší o méně než 10 % (TOLERANCE_CASU), bereme jako stejné,
    protože měření času kolísá; z nich se vybere kombinace s nejvyšším PR-AUC.
    """
    best_one = s_model.loc[s_model["PR-AUC validace"].idxmax()]
    suitable = s_model[s_model["PR-AUC validace"] >= podil * best_one["PR-AUC validace"]]
    same_speed = suitable[suitable["čas [s]"] <= (1 + TIME_TOLERANCE) * suitable["čas [s]"].min()]
    return same_speed.loc[same_speed["PR-AUC validace"].idxmax()], best_one


def optimal_settings(lc, podil=OPTIMUM_SHARE):
    """Pro každý model nejrychlejší kombinace hloubky a velikosti vzorku, která dosáhne aspoň
    95 % nejlepšího PR-AUC na validaci, a srovnání s nejlepší kombinací (nejvyšší PR-AUC).
    Při (skoro) stejném čase rozhoduje vyšší PR-AUC, viz _nejrychlejsi_nad_hranici."""
    s = summarize_curves(lc)
    radky = []
    for nazev, s_model in s.groupby("model", sort=False):
        choice_, best_one = _fastest_above_threshold(s_model, podil)
        radky.append({
            "model": nazev, "hloubka": choice_["hloubka"], "velikost vzorku": int(choice_["velikost"]),
            "PR-AUC validace": choice_["PR-AUC validace"],
            "z nejlepšího PR-AUC": choice_["PR-AUC validace"] / best_one["PR-AUC validace"],
            "čas [s]": choice_["čas [s]"], "zisk [Kč]": choice_["zisk [Kč]"],
            "nejlepší: hloubka": best_one["hloubka"], "nejlepší: velikost": int(best_one["velikost"]),
            "nejlepší: PR-AUC": best_one["PR-AUC validace"], "nejlepší: čas [s]": best_one["čas [s]"],
            "nejlepší: zisk [Kč]": best_one["zisk [Kč]"],
            "zrychlení (×)": best_one["čas [s]"] / choice_["čas [s]"],
            "rozdíl zisku [Kč]": choice_["zisk [Kč]"] - best_one["zisk [Kč]"]})
    t = pd.DataFrame(radky).set_index("model")
    t.attrs["podil"] = podil
    return t


def _share_text(x):
    """Podíl nejlepšího PR-AUC v procentech, zaokrouhlený dolů (94,96 % se neukáže jako 95,0 %)."""
    return fmt_percent(np.floor(x * 1000 + 1e-9) / 1000, 1)


def show_optimal_settings(solution):
    """Tabulka řešení. Názvy a formát hodnot jsou stejné jako v dlaždicích pomůcky, takže každé
    číslo jde v pomůcce najít: stačí nastavit model, hloubku a velikost vzorku z tabulky."""
    chosen_, best_one, comparison = "zvolená kombinace", "nejlepší kombinace", "srovnání"
    t = pd.DataFrame(index=solution.index)
    t[(chosen_, "hloubka")] = solution["hloubka"]
    t[(chosen_, "vzorek")] = solution["velikost vzorku"].map(fmt_number)
    t[(chosen_, "PR-AUC")] = solution["PR-AUC validace"].map(_c)
    t[(chosen_, "z nejlepšího")] = solution["z nejlepšího PR-AUC"].map(_share_text)
    t[(chosen_, "čas")] = solution["čas [s]"].map(_time_text)
    t[(best_one, "hloubka")] = solution["nejlepší: hloubka"]
    t[(best_one, "vzorek")] = solution["nejlepší: velikost"].map(fmt_number)
    t[(best_one, "PR-AUC")] = solution["nejlepší: PR-AUC"].map(_c)
    t[(best_one, "čas")] = solution["nejlepší: čas [s]"].map(_time_text)
    t[(comparison, "zrychlení")] = solution["zrychlení (×)"].map(lambda x: f"{_c(x, 1)}×")
    groups = [(chosen_, 5), (best_one, 4), (comparison, 1)]   # nadpis skupiny a počet jejích sloupců

    # Tabulka jako HTML s vlastním stylem (pandas Styler by potřeboval knihovnu jinja2).
    line_style = "1px solid rgba(128,128,128,.35)"
    divider = "2px solid rgba(128,128,128,.7)"
    starts = {0, 5, 9}   # sloupce, kterými začíná skupina
    cell_style = lambda i: f"padding:4px 10px;border-bottom:{line_style};" + (f"border-left:{divider};" if i in starts else "")
    background_ = "background:rgba(128,128,128,.13);"   # nadpisy a názvy modelů odlišené od čísel
    h = [f"<table style='border-collapse:collapse;margin:6px 0;border:{divider}'>",
         f"<tr><th style='{background_}border-bottom:{line_style}'></th>"
         + "".join(f"<th colspan='{n}' style='{background_}text-align:center;padding:4px 10px;border-bottom:{divider};"
                   f"border-left:{divider}'>{nazev}</th>" for nazev, n in groups) + "</tr>",
         f"<tr><th style='{background_}border-bottom:{divider}'></th>"
         + "".join(f"<th style='{background_}text-align:center;{cell_style(i)}border-bottom:{divider}'>{c[1]}</th>" for i, c in enumerate(t.columns))
         + "</tr>"]
    for model, row_ in t.iterrows():
        h.append(f"<tr><th style='{background_}text-align:left;padding:4px 10px;border-bottom:{line_style};border-right:{divider}'>{model}</th>"
                 + "".join(f"<td style='text-align:right;{cell_style(i)}'>{v}</td>" for i, v in enumerate(row_))
                 + "</tr>")
    h.append("</table><div style='font-size:85%;opacity:.8'><b>Zvolená kombinace</b>: nejrychlejší s aspoň 95 % "
             "nejlepšího PR-AUC modelu. <b>Nejlepší kombinace</b>: nejvyšší PR-AUC. Hloubka je u neuronové sítě "
             "velikost sítě, PR-AUC je z validačního vzorku.</div>")
    return HTML("".join(h))


def _time_text(s):
    if s < 0.1:
        return f"{_c(s * 1000, 1)} ms"
    if s < 1:
        return f"{_c(s, 2)} s"
    if s < 60:
        return f"{_c(s, 1)} s"
    return f"{_c(s / 60, 1)} min"


def _pareto_front(s_model):
    """Kombinace, ke kterým neexistuje jiná zároveň rychlejší a lepší (seřazené podle času)."""
    sorted_ = s_model.sort_values(["čas [s]", "PR-AUC validace"], ascending=[True, False])
    hranice, best_one = [], -1.0
    for i, r in sorted_.iterrows():
        if r["PR-AUC validace"] > best_one:
            hranice.append(i)
            best_one = r["PR-AUC validace"]
    return sorted_.loc[hranice]


def plot_pareto_front(lc, podil=OPTIMUM_SHARE, file_="pareto_front.pdf"):
    """Podklad pro text práce: čas trénování a PR-AUC všech kombinací hloubky a velikosti vzorku.

    Graf se uloží i do souboru (PDF, vektorový obrázek pro LaTeX); soubor=None ho neuloží.
    """
    import matplotlib.pyplot as plt
    s = summarize_curves(lc)
    modely = list(dict.fromkeys(s["model"]))
    rows_ = (len(modely) + 1) // 2
    fig, axes = plt.subplots(rows_, 2, figsize=(11, 4.1 * rows_))
    for axis_ in axes.ravel()[len(modely):]:
        axis_.axis("off")  # lichý počet modelů: prázdné pole vpravo dole
    for axis_, nazev in zip(axes.ravel(), modely):
        sm = s[s["model"] == nazev]
        choice_, best_one = _fastest_above_threshold(sm, podil)
        hr = _pareto_front(sm)
        outside = sm.drop(hr.index)
        axis_.scatter(outside["čas [s]"], outside["PR-AUC validace"], s=22, color="#b4b2a9",
                    label="kombinace, která se nevyplatí", zorder=2)
        axis_.plot(hr["čas [s]"], hr["PR-AUC validace"], "-o", color="#2a78d6", ms=5, lw=1.5,
                 label="hranice nejlepších kompromisů", zorder=3)
        axis_.axhline(podil * best_one["PR-AUC validace"], color="#1D9E75", ls="--", lw=1.2,
                    label=f"{fmt_percent(podil, 0)} nejlepšího PR-AUC", zorder=1)
        axis_.scatter([choice_["čas [s]"]], [choice_["PR-AUC validace"]], s=170, facecolors="none",
                    edgecolors="#1D9E75", linewidths=2, label="zvolená kombinace", zorder=4)
        popis = lambda r: (f"{fmt_number(int(r['velikost']))} zák." if nazev == "logistická regrese"
                           else f"{'síť' if nazev == 'neuronová síť' else 'hloubka'} {r['hloubka']}, {fmt_number(int(r['velikost']))} zák.")
        axis_.annotate(popis(choice_), (choice_["čas [s]"], choice_["PR-AUC validace"]), xytext=(10, -16),
                     textcoords="offset points", fontsize=9, color="#0F6E56")
        axis_.scatter([best_one["čas [s]"]], [best_one["PR-AUC validace"]], marker="*", s=160, color="#333",
                    label="nejvyšší PR-AUC modelu", zorder=5)
        axis_.margins(y=0.08)
        axis_.set_xscale("log")
        axis_.set_title(nazev, fontsize=12)
        axis_.set_xlabel("čas trénování [s] (logaritmická osa)")
        axis_.set_ylabel("PR-AUC na validaci")
        axis_.grid(alpha=0.3)
        axis_.spines[["top", "right"]].set_visible(False)
    by_hand, captions = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(by_hand, captions, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    if file_:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / file_, bbox_inches="tight")
        print(f"Graf uložen do souboru {(FIGURES_DIR / file_).relative_to(PROJECT_DIR)}.")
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
        self._chosen_depth = {m: h[0] for m, h in self.hloubky.items()}
        self._share_solution = None
        lowest_ = min(lc["PR-AUC validace"].min(), lc["PR-AUC trénink"].min())
        self._y_min = max(0.0, np.floor(lowest_ * 10) / 10)

    # --- data ---

    def _curve_of(self, model, hloubka):
        k = self.s[(self.s["model"] == model) & (self.s["hloubka"] == hloubka)]
        return k.sort_values("velikost")

    def _runs_of(self, model, hloubka):
        return self.lc[(self.lc["model"] == model) & (self.lc["hloubka"] == hloubka)]

    def _best_pr_auc(self, model):
        return self.s.loc[self.s["model"] == model, "PR-AUC validace"].max()

    # --- SVG ---

    def _svg(self, model, hloubka, n, others_):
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
        if others_:
            for m in self.modely:
                if m == model:
                    continue
                k = self._curve_of(m, self._chosen_depth[m])
                body = " ".join(f"{X(v):.1f},{Y(p):.1f}" for v, p in zip(k["velikost"], k["PR-AUC validace"]))
                c.append(f"<polyline points='{body}' fill='none' stroke='#9c9a92' stroke-width='1.5' "
                         f"stroke-dasharray='{OTHER_MODELS_DASHES[m]}'/>")
        if self._share_solution:
            hranice = self._share_solution * self._best_pr_auc(model)
            c.append(f"<line x1='{x0}' x2='{x1}' y1='{Y(hranice):.1f}' y2='{Y(hranice):.1f}' stroke='#1D9E75' "
                     f"stroke-width='1.5' stroke-dasharray='6 4'/>"
                     f"<text x='{x0 + 6}' y='{Y(hranice) - 6:.1f}' fill='#0F6E56'>"
                     f"{fmt_percent(self._share_solution, 0)} nejlepšího PR-AUC modelu ({_c(hranice)})</text>")
        c.append(f"<line x1='{X(n):.1f}' x2='{X(n):.1f}' y1='{y0}' y2='{y1}' stroke='#888' stroke-dasharray='4 4'/>")
        k = self._curve_of(model, hloubka)
        for column, colour in (("PR-AUC trénink", "#eb6834"), ("PR-AUC validace", "#2a78d6")):
            body = " ".join(f"{X(v):.1f},{Y(p):.1f}" for v, p in zip(k["velikost"], k[column]))
            c.append(f"<polyline points='{body}' fill='none' stroke='{colour}' stroke-width='2'/>")
        for _, b in self._runs_of(model, hloubka).iterrows():
            r = 3 if b["velikost"] == n else 2.2
            c.append(f"<circle cx='{X(b['velikost']):.1f}' cy='{Y(b['PR-AUC trénink']):.1f}' r='{r}' "
                     f"fill='#eb6834' fill-opacity='.45'/>"
                     f"<circle cx='{X(b['velikost']):.1f}' cy='{Y(b['PR-AUC validace']):.1f}' r='{r}' "
                     f"fill='#2a78d6' fill-opacity='.45'/>")
        for _, b in k.iterrows():
            r = 6 if b["velikost"] == n else 3.5
            for column, colour in (("PR-AUC trénink", "#eb6834"), ("PR-AUC validace", "#2a78d6")):
                c.append(f"<circle cx='{X(b['velikost']):.1f}' cy='{Y(b[column]):.1f}' r='{r}' fill='{colour}' "
                         f"stroke='white' stroke-width='1.5'/>")
        c.append("</svg>")
        return "".join(c)

    def _legend_others(self, model):
        """Popis šedých křivek ostatních modelů (typ čáry odlišuje model)."""
        items_ = []
        for m in self.modely:
            if m == model:
                continue
            h = self._chosen_depth[m]
            popis = (m if m == "logistická regrese" else f"{m} ({h})" if m == "neuronová síť"
                     else f"{m} (hloubka {h})")
            items_.append(f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:16px'>"
                           f"<svg width='26' height='6'><line x1='0' y1='3' x2='26' y2='3' stroke='#9c9a92' "
                           f"stroke-width='1.5' stroke-dasharray='{OTHER_MODELS_DASHES[m]}'/></svg>{popis}</span>")
        return ("<div style='font-size:85%;opacity:.85;margin:0 0 6px'>šedě, validace ostatních modelů: "
                + "".join(items_) + "</div>")

    @staticmethod
    def _legend():
        item = lambda sign_, text: (f"<span style='display:inline-flex;align-items:center;gap:5px;"
                                      f"margin-right:16px'>{sign_}{text}</span>")
        line_style = lambda b: f"<span style='display:inline-block;width:16px;height:3px;background:{b}'></span>"
        dot = lambda b, r, o: (f"<span style='display:inline-block;width:{r}px;height:{r}px;border-radius:50%;"
                                 f"background:{b};opacity:{o}'></span>")
        return ("<div style='font-size:85%;opacity:.85;margin:2px 0 6px'>" +
                item(line_style("#eb6834"), "trénink (zákazníci, na kterých se model učil)") +
                item(line_style("#2a78d6"), "validace (noví zákazníci)") +
                item(dot("#2a78d6", 6, .45), f"jedno z {PRECOMPUTE_REPEATS} opakování") +
                item(dot("#2a78d6", 10, 1), "průměr opakování") + "</div>")

    def _tiles(self, model, hloubka, n):
        b = self._curve_of(model, hloubka)
        b = b[b["velikost"] == n].iloc[0]
        settings_ = ("Logistická regrese hloubku nemá." if model == "logistická regrese"
                     else f"Velikost sítě: {hloubka} (skryté vrstvy × neurony)." if model == "neuronová síť"
                     else f"Hloubka stromu: {hloubka}.")
        items_ = [
            ("velikost vzorku", fmt_number(int(n)), f"Počet trénovacích zákazníků (posuvník). {settings_}"),
            ("PR-AUC validace", _c(b["PR-AUC validace"]), "Jak dobře předpovídá nové zákazníky. Tohle číslo nás zajímá."),
            ("z nejlepšího PR-AUC", _share_text(b["PR-AUC validace"] / self._best_pr_auc(model)),
             "PR-AUC validace jako podíl nejlepšího PR-AUC tohoto modelu (ze všech hloubek a velikostí)."),
            ("čas trénování", _time_text(b["čas [s]"]), "Jak dlouho trvá jedno natrénování modelu."),
            ("PR-AUC trénink", _c(b["PR-AUC trénink"]), "Jak dobře model předpovídá zákazníky, na kterých se učil."),
            ("mezera", _c(b["mezera"]), "Trénink minus validace. Čím větší, tím víc se model učí nazpaměť (přeučení)."),
            ("rozptyl opakování", _c(b["rozptyl opakování"]),
             f"Rozdíl mezi nejlepším a nejhorším z {PRECOMPUTE_REPEATS} opakování na validaci. "
             "Čím menší, tím spolehlivější výsledek."),
        ]
        cell_styles = "".join(
            f"<div style='border:1px solid rgba(128,128,128,.35);border-radius:6px;padding:6px 10px'>"
            f"<div style='font-weight:600'>{heading}</div>"
            f"<div style='font-size:130%;font-weight:600;margin:2px 0'>{value_}</div>"
            f"<div style='font-size:85%;opacity:.75'>{popis}</div></div>"
            for heading, value_, popis in items_)
        return f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:4px 0'>{cell_styles}</div>"

    # --- okno ---

    def show(self):
        import ipywidgets as w
        default_model = "gradient boosting" if "gradient boosting" in self.modely else self.modely[-1]
        self._model = w.ToggleButtons(options=self.modely, value=default_model, description="model:")
        self._depth_of = w.ToggleButtons(options=self.hloubky[default_model],
                                        value=self._chosen_depth[default_model], description="hloubka:",
                                        style={"description_width": "initial"})
        captions = [fmt_number(int(v)) for v in self.velikosti]
        self._size_of = w.SelectionSlider(options=captions, value=fmt_number(50_000) if fmt_number(50_000) in captions
                                           else captions[len(captions) // 2], description="velikost vzorku:",
                                           continuous_update=True, layout=w.Layout(width="680px"),
                                           style={"description_width": "initial"})
        self._others_html = w.Checkbox(value=False, description="ukázat validační křivky ostatních modelů", indent=False,
                                       layout=w.Layout(width="auto"))
        self._graf, self._numbers_html = w.HTML(), w.HTML()
        self._model_changes = False

        def with_error(actions):
            """VS Code chyby z tlačítek a posuvníků nezobrazuje, vypíšeme je proto přímo do pomůcky."""
            def wrapper_box(*args):
                try:
                    actions(*args)
                except Exception as chyba:
                    import traceback
                    self._numbers_html.value = (f"<pre style='color:#c0392b;white-space:pre-wrap'>Chyba v pomůcce: "
                                         f"{type(chyba).__name__}: {chyba}\n\n{traceback.format_exc()}</pre>")
            return wrapper_box

        @with_error
        def model_change(_=None):
            m = self._model.value
            self._model_changes = True
            self._depth_of.options = self.hloubky[m]
            self._depth_of.value = self._chosen_depth[m]
            self._model_changes = False
            self._depth_of.layout.display = "none" if m == "logistická regrese" else None
            self._depth_of.description = "velikost sítě:" if m == "neuronová síť" else "hloubka:"
            self._redraw()

        @with_error
        def depth_change(_=None):
            if self._model_changes or self._depth_of.value is None:
                return
            self._chosen_depth[self._model.value] = self._depth_of.value
            self._redraw()

        @with_error
        def change_(_=None):
            self._redraw()

        self._model.observe(model_change, names="value")
        self._depth_of.observe(depth_change, names="value")
        self._size_of.observe(change_, names="value")
        self._others_html.observe(change_, names="value")
        model_change()
        display(w.VBox([self._model, self._depth_of, self._size_of, self._others_html, self._graf, self._numbers_html]))

    def _redraw(self):
        if not hasattr(self, "_graf"):
            return
        m = self._model.value
        h = self._chosen_depth[m]
        n = int(self._size_of.value.replace(" ", ""))
        self._graf.value = (self._svg(m, h, n, self._others_html.value) + self._legend() +
                            (self._legend_others(m) if self._others_html.value else ""))
        self._numbers_html.value = self._tiles(m, h, n)

    def solution(self, podil=OPTIMUM_SHARE):
        """Řešení: pro každý model nejrychlejší kombinace s aspoň 95 % nejlepšího PR-AUC.
        V pomůcce se zároveň objeví čára 95 %."""
        self._share_solution = podil
        self._redraw()
        return optimal_settings(self.lc, podil)


def show_learning_curve_tool(path_=LEARNING_CURVES_FILE):
    """Načte předpočet learning curves a zobrazí interaktivní pomůcku 3.4.A (kapitola 4.3)."""
    lc = load_learning_curves(path_)
    meta = lc.attrs["meta"]
    print(f"Načteno: {len(lc)} natrénování ({len(summarize_curves(lc))} kombinací modelu, hloubky a velikosti, "
          f"každá {meta['opakovani']}×), předpočet ze dne {meta.get('vytvoreno', '?')}.")
    tool = LearningCurveTool(lc)
    try:
        tool.show()
    except ImportError:
        print("Pro interaktivní pomůcku nainstalujte knihovnu ipywidgets (pip install ipywidgets).")
    return tool


def evaluate_settings(data, solution, printout=True):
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
            threshold_, _ = best_campaign_profit(data.y_va, model.predict_proba(data.X_va)[:, 1])
            p = model.predict_proba(data.X_te)[:, 1]
            radky.append({"model": nazev, "varianta": varianta, "hloubka": hloubka, "velikost vzorku": int(n),
                          "PR-AUC test": average_precision_score(data.y_te, p),
                          "ROC-AUC test": roc_auc_score(data.y_te, p), "čas trénování [s]": cas,
                          "zisk na testu [Kč]": round(profit_at_threshold(data.y_te, p, threshold_))})
        if printout:
            print(f"{nazev}: hotovo", flush=True)
    surova = pd.DataFrame(radky).set_index(["model", "varianta"])
    cas = lambda s: f"{s:.2f}".replace(".", ",")
    printout = []
    for nazev in surova.index.get_level_values("model").unique():
        z, n = surova.loc[(nazev, "zvolená kombinace")], surova.loc[(nazev, "nejlepší kombinace")]
        loss = n["zisk na testu [Kč]"] - z["zisk na testu [Kč]"]
        printout.append({
            "model": nazev,
            "velikost vzorku zvolená / nejlepší": f"{fmt_number(int(z['velikost vzorku']))} / {fmt_number(int(n['velikost vzorku']))}",
            "PR-AUC zvolená / nejlepší": f"{_c(z['PR-AUC test'])} / {_c(n['PR-AUC test'])}",
            "ROC-AUC zvolená / nejlepší": f"{_c(z['ROC-AUC test'])} / {_c(n['ROC-AUC test'])}",
            "čas trénování zvolená / nejlepší": f"{cas(z['čas trénování [s]'])} / {cas(n['čas trénování [s]'])} s",
            "zisk zvolená / nejlepší": f"{fmt_number(int(z['zisk na testu [Kč]']))} / {fmt_number(int(n['zisk na testu [Kč]']))} Kč",
            "zisk zvolené proti nejlepší": (f"o {fmt_number(int(loss))} Kč méně ({fmt_percent(loss / n['zisk na testu [Kč]'])})"
                                            if loss >= 0 else f"o {fmt_number(int(-loss))} Kč více"),
        })
    tabulka = pd.DataFrame(printout).set_index("model")
    tabulka.index.name = None
    tabulka.attrs["surova"] = surova     # nezformátovaná čísla, kdyby je bylo potřeba dál počítat
    return tabulka


def task_test_cost(data, solution, modely=("gradient boosting", "neuronová síť")):
    """Kapitola 5: student natrénuje zvolenou a nejlepší kombinaci gradient boostingu a neuronové sítě vlastním
    kódem a zadá, o kolik je PR-AUC zvolené kombinace na testu nižší. Všech pět modelů se mezitím trénuje
    na pozadí (vlákno): z nich je správná odpověď i tabulka, která se ukáže po správné odpovědi."""
    import threading
    state_ = {"tabulka": None}
    CEKANI = ("<p style='margin-top:12px'><i>Tabulka se ještě počítá na pozadí, za chvíli se objeví.</i></p>")

    # Výsledky jsou při stejném nastavení pokaždé stejné (pevné semínko), proto se po prvním výpočtu uloží
    # a při dalším spuštění se jen načtou. Soubor platí, jen dokud se nezmění zvolené a nejlepší kombinace.
    file_ = RESULTS_DIR / "test_check.json"
    # podpis = všechno, na čem výsledek závisí: kombinace, sada atributů, data, rozdělení (semínko) a verze knihovny
    import sklearn
    podpis = {"kombinace": {m: [str(r["hloubka"]), int(r["velikost vzorku"]), str(r["nejlepší: hloubka"]),
                                int(r["nejlepší: velikost"])] for m, r in solution.iterrows()},
              "atributy": list(data.atributy), "zakazniku": int(len(data.y)), "odchazejicich": int(data.y.sum()),
              "seed": SEED, "scikit-learn": sklearn.__version__}

    def read_():
        try:
            saved = json.loads(file_.read_text(encoding="utf-8"))
            if saved["podpis"] == podpis:
                return pd.DataFrame(saved["radky"]).set_index(["model", "varianta"])
        except (OSError, ValueError, KeyError):
            pass
        return None

    def in_background():
        # nejdřív modely z úlohy, aby šla odpověď zkontrolovat co nejdřív; vlákno nic nevypisuje
        # evaluate_settings() vrací zformátovanou tabulku, čísla jsou v attrs["surova"]; PR-AUC zaokrouhlíme
        # na tři místa jako výpis studentova kódu, aby rozdíl seděl přesně
        surova = lambda s: evaluate_settings(data, s, printout=False).attrs["surova"].round({"PR-AUC test": 3})
        prvni = surova(solution.loc[list(modely)])
        state_["prvni"] = prvni   # odpověď už jde zkontrolovat, tabulka se ještě dopočítává
        rest = surova(solution.drop(index=list(modely)))
        all_ = pd.concat([rest, prvni])
        all_ = all_.loc[[m for m in solution.index if m in all_.index.get_level_values(0)]]
        state_["tabulka"] = all_
        try:
            file_.write_text(json.dumps({"podpis": podpis, "radky": all_.reset_index().to_dict(orient="records")},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass
        if task_._revealed.value == CEKANI:
            task_._revealed.value = tabulka()

    def values_(m, hloubka):
        if m == "neuronová síť":
            vrstvy, neurons = (int(x) for x in str(hloubka).split("×"))
            return "(" + ", ".join([str(neurons)] * vrstvy) + ("," if vrstvy == 1 else "") + ")"
        return str(complexity_value(hloubka))

    def encoder_(m, fill_in):
        """Kód pro jeden model: smyčka přes zvolenou a nejlepší kombinaci. `doplnit=False` = místo hodnot ___."""
        r = solution.loc[m]
        if fill_in:
            pair_list = (f"({values_(m, r['hloubka'])}, {int(r['velikost vzorku']):_}), "
                       f"({values_(m, r['nejlepší: hloubka'])}, {int(r['nejlepší: velikost']):_})")
        else:
            pair_list = "(___, ___), (___, ___)"
        if m == "neuronová síť":
            row_ = ("    model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=sit, "
                     "early_stopping=True, random_state=SEED))")
            variable, caption = "sit", "síť {sit}"
        else:
            row_ = "    model = HistGradientBoostingClassifier(max_depth=hloubka, early_stopping=True, random_state=SEED)"
            variable, caption = "hloubka", "hloubka {hloubka}"
        if m == "neuronová síť":
            guide = "  # (velikost sítě, velikost vzorku): nejdřív zvolená, pak nejlepší kombinace, síť 2 × 16 se zapíše jako (16, 16)"
        else:
            guide = "  # (hloubka stromu, velikost vzorku): nejdřív zvolená, pak nejlepší kombinace, hloubka bez omezení = None"
        return (f"# {m}: zvolená a nejlepší kombinace\n"
                + f"for {variable}, velikost in [{pair_list}]:" + (guide if not fill_in else "") + "\n"
                "    X_train, y_train = sample_matrix(data, training_sample(data, velikost))\n"
                f"{row_}\n"
                "    model.fit(X_train, y_train)\n"
                "    p_test = model.predict_proba(data.X_te)[:, 1]\n"
                f'    print(f"{caption}, {{velikost}} zákazníků: PR-AUC na testu '
                '{average_precision_score(data.y_te, p_test):.3f}")')

    ready_code = "\n\n".join(encoder_(m, True) for m in modely)
    from helpers_common import code_block as pre   # import až tady: autoreload pak nové jméno vždy najde

    def popis(m, hloubka, n):
        nazev = "hidden_layer_sizes" if m == "neuronová síť" else "max_depth"
        return f"<code>{nazev}={values_(m, hloubka)}</code> a {fmt_number(int(n))} zákazníků"

    hint = ("Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte hloubku (u sítě velikost) a velikost "
            "vzorku a spusťte ho." + pre("\n\n".join(encoder_(m, False) for m in modely))
            + "<br>".join(f"{m.capitalize()}: zvolená kombinace má {popis(m, solution.loc[m, 'hloubka'], solution.loc[m, 'velikost vzorku'])}, "
                          f"nejlepší {popis(m, solution.loc[m, 'nejlepší: hloubka'], solution.loc[m, 'nejlepší: velikost'])}."
                          for m in modely)
            + "<br>Pak u každého modelu odečtěte PR-AUC zvolené kombinace od nejlepší.")

    class CostTask(NumbersTask):
        def _evaluate(self, value):
            if any(v is None for v in value):
                return "chybí"
            if state_.get("prvni") is None:
                return "počítá"
            t = state_["prvni"]["PR-AUC test"]
            self.answer = tuple(t[(m, "nejlepší kombinace")] - t[(m, "zvolená kombinace")] for m in modely)
            self._states = []
            texts = getattr(self, "_texty", None) or [None] * len(value)
            for v, a, text in zip(value, self.answer, texts):
                presnost = _precision_message(v, text, a, 3)
                if presnost:
                    self._states.append(("skoro", presnost))
                elif abs(v - a) <= 0.0011:
                    self._states.append(("ok", ""))
                elif abs(v + a) <= 0.0011:
                    self._states.append(("skoro", "Vyšlo vám záporné číslo. Od PR-AUC nejlepší kombinace odečtěte "
                                                 "PR-AUC zvolené kombinace."))
                else:
                    self._states.append(("vedle", ""))
            kinds = {d for d, _ in self._states}
            return "správně" if kinds == {"ok"} else "špatně" if "vedle" in kinds else "pobídka"

        def _message(self, verdict):
            if verdict == "počítá":
                # dokud pozadí nedoběhne, odpověď nejde ověřit; pokusy se ale počítají, aby student dostal kód
                self.wrong += 1
                message_ = ("<b style='color:#b7791f'>Úloha si správnou odpověď ještě počítá na pozadí</b> (trénuje "
                          "stejné modely jako vy). Zkuste to za chvíli znovu.")
                if self.wrong >= 2:
                    message_ += (" Mezitím tady je hotový kód pro obě kombinace obou modelů. Zkopírujte ho do nové "
                               "buňky pod úlohou, spusťte ho a u každého modelu odečtěte PR-AUC zvolené kombinace "
                               "od nejlepší." + pre(ready_code))
                return message_
            if verdict == "správně":
                t = state_["prvni"]
                casti = "".join(
                    f"<li><b>{m}:</b> PR-AUC na testu kleslo z {_c(t.loc[(m, 'nejlepší kombinace'), 'PR-AUC test'])} na "
                    f"{_c(t.loc[(m, 'zvolená kombinace'), 'PR-AUC test'])}, tedy o <b>{_c(a)}</b>.</li>"
                    for m, a in zip(modely, self.answer))
                return ("<b style='color:#1b7f4c'>Správně.</b><ul style='margin:4px 0'>" + casti + "</ul>"
                        "Zvolená kombinace je tedy jen o pár setin horší. Co za to získáme, ukazuje sloupec s časem "
                        "trénování v tabulce.")
            if verdict == "špatně":
                self.wrong += 1
                if self.wrong >= 2:
                    return ("<b style='color:#c0392b'>Zatím ne.</b> Tady je hotový kód pro obě kombinace obou modelů. "
                            "Zkopírujte ho do nové buňky pod úlohou, spusťte ho a u každého modelu odečtěte "
                            "PR-AUC zvolené kombinace od nejlepší." + pre(ready_code))
                self.wrong -= 1
            return super()._message(verdict)

    def tabulka():
        evaluation = state_["tabulka"]
        if evaluation is None:
            return CEKANI
        radky = []
        for m in evaluation.index.get_level_values(0).unique():
            zv, best_ = evaluation.loc[(m, "zvolená kombinace")], evaluation.loc[(m, "nejlepší kombinace")]
            loss = best_["zisk na testu [Kč]"] - zv["zisk na testu [Kč]"]
            radky.append(f"<tr><td style='text-align:left'>{m}</td>"
                         f"<td>{fmt_number(int(zv['velikost vzorku']))} / {fmt_number(int(best_['velikost vzorku']))}</td>"
                         f"<td>{_time_text(zv['čas trénování [s]'])} / {_time_text(best_['čas trénování [s]'])}</td>"
                         f"<td>{_c(zv['PR-AUC test'])} / {_c(best_['PR-AUC test'])}</td>"
                         f"<td>{fmt_number(int(zv['zisk na testu [Kč]']))} / {fmt_number(int(best_['zisk na testu [Kč]']))} Kč</td>"
                         f"<td>o {fmt_number(int(loss))} Kč ({fmt_percent(loss / best_['zisk na testu [Kč]'], 1)})</td></tr>")
        zv = evaluation.xs("zvolená kombinace", level=1)
        best_ = evaluation.xs("nejlepší kombinace", level=1)
        pr = best_["PR-AUC test"] - zv["PR-AUC test"]
        zisk = 1 - zv["zisk na testu [Kč]"] / best_["zisk na testu [Kč]"]
        speedup = best_["čas trénování [s]"] / zv["čas trénování [s]"]
        header_html = "".join(f"<th>{h}</th>" for h in ("model", "velikost vzorku", "čas trénování", "PR-AUC test",
                                                      "zisk na testu", "zisk zvolené nižší"))
        return ("<div style='margin-top:12px;font-weight:bold'>Všechny modely na testovacím vzorku "
                "(zvolená / nejlepší kombinace)</div>"
                f"<table style='text-align:right'><tr>{header_html}</tr>{''.join(radky)}</table>"
                f"<p style='margin-top:8px'>U všech pěti modelů stojí zvolená kombinace {_c(pr.min())} až "
                f"{_c(pr.max())} PR-AUC a nejvýš {fmt_percent(zisk.max(), 1)} zisku kampaně ({zisk.idxmax()}). "
                f"U modelů, kde trénování trvá znatelně dlouho, se zvolená kombinace trénuje "
                f"{round(speedup.drop('logistická regrese', errors='ignore').min())}× až "
                f"{round(speedup.drop('logistická regrese', errors='ignore').max())}× rychleji. Ztráty PR-AUC na testu "
                "odpovídají tomu, co ukázal validační vzorek v kapitole 4.3, takže volba podle validace nebyla přehnaně "
                "optimistická. Časy v tabulce jsou z prvního spuštění úlohy (uložené v results/test_check.json), na vašem "
                "počítači budou jiné.</p>")

    task_ = CostTask((0.0, 0.0), [m for m in modely], hint=hint, reveal=tabulka, decimals=(3, 3))
    task_.question = ("O kolik je PR-AUC zvolené kombinace na testovacím vzorku nižší než PR-AUC nejlepší kombinace? "
                     "Odpověď zadejte pro každý model zvlášť, například 0,015.")
    state_["tabulka"] = state_["prvni"] = read_()
    task_.show()
    if state_["tabulka"] is None:
        threading.Thread(target=in_background, daemon=True).start()


def task_imbalance(table):
    """Úloha 3.b: je model s vahami tříd lepší, když má při prahu 0,5 vyšší recall? (rozhoduje PR-AUC)"""
    without, weights_ = table.loc["bez úprav"], table.loc["váhy tříd"]
    under, over, smote = table.loc["undersampling"], table.loc["oversampling"], table.loc["SMOTE"]
    adjustments = table.drop(index="bez úprav")
    discarded = 1 - under["zákazníků v tréninku"] / without["zákazníků v tréninku"]
    options_ = ["Ano: najde skoro dvakrát víc odcházejících zákazníků než model bez úprav.",
                "Ne: zákazníky seřadí hůř, jen posunul jejich pravděpodobnosti odchodu nahoru.",
                "Ano: má vyšší F1, takže vyvažuje precision a recall lépe než model bez úprav.",
                "Nedá se to říct: oba modely se učily na jiném vzorku trénovacích zákazníků."]
    return ChoiceTask(options_[1], options_, shuffle_seed="7",
                      feedback={options_[0]: "Recall i precision závisí na prahu 0,5. Podívejte se na sloupec, který "
                                             "na prahu nezávisí."},
                      hint="Který sloupec tabulky hodnotí pořadí zákazníků bez ohledu na práh?",
                      solution=f"Ne. PR-AUC, které na prahu nezávisí, má model bez úprav vyšší ({_c(without['PR-AUC'])} proti "
                               f"{_c(weights_['PR-AUC'])}), takže zákazníky seřadí lépe. Model s vahami tříd má recall "
                               f"{_c(weights_['recall'])} místo {_c(without['recall'])} jen proto, že posunul pravděpodobnosti "
                               f"nahoru, a přes práh 0,5 tak projde víc zákazníků. F1 má "
                               + ("dokonce nižší" if weights_["F1"] < without["F1"] else "skoro stejné")
                               + f" ({_c(weights_['F1'])} proti {_c(without['F1'])}).<br><br>"
                               f"Stejně dopadly i ostatní úpravy. Oversampling má PR-AUC {_c(over['PR-AUC'])}, SMOTE "
                               f"{_c(smote['PR-AUC'])} a undersampling {_c(under['PR-AUC'])}. Undersampling navíc zahodí "
                               f"{fmt_percent(discarded, 0)} trénovacích dat a model se učí jen z "
                               f"{fmt_number(int(under['zákazníků v tréninku']))} zákazníků. SMOTE data nezahazuje, ale "
                               "tam, kde se odcházející a zůstávající překrývají, přidává šum (úloha 3.a).<br><br>"
                               "Posun předpovědí má jednoduchou příčinu. Model s úpravami se učil na datech, kde odcházela "
                               "polovina zákazníků, a proto „si myslí“, že jich odchází mnohem víc (průměrná předpověď "
                               f"{_c(adjustments['průměrná předpověď'].min(), 2)} až {_c(adjustments['průměrná předpověď'].max(), 2)} "
                               f"místo {_c(without['průměrná předpověď'], 2)}). Za vyšší recall navíc platí nižší "
                               f"<b>precision</b>: klesla z {_c(without['precision'])} na {_c(adjustments['precision'].min(), 2)} až "
                               f"{_c(adjustments['precision'].max(), 2)}"
                               + (", takže víc než polovina označených zákazníků ve skutečnosti neodejde. "
                                  if adjustments["precision"].max() < 0.5 else ". ")
                               + "Gradient boosting se tedy úpravami nezlepšil, jen se jinak nastavil. To se dalo čekat, "
                               "protože silné modely jsou vůči nevyváženým třídám odolné (Elor a Averbuch-Elor, 2022). "
                               "Pomohly by úpravy jednoduššímu modelu? To zjistíte v další úloze.").show()


# ---------------------------------------------------------------------------------------------------------------
# Kapitola 3: SMOTE na vymyšlených zákaznících se dvěma atributy (pomůcka 3.3.A a úloha 3.a)
# ---------------------------------------------------------------------------------------------------------------

SMOTE_TOY_CHURNED = [(4, 150), (2, 165), (9, 140), (7, 170), (6, 128), (12, 130), (3, 195), (8, 190), (11, 185),
                     (13, 160), (5, 180), (10, 155), (1, 140), (6, 150), (9, 200), (3, 130),
                     (24, 115)]   # (dny poslechu za poslední měsíc, měsíční cena); poslední stojí sám mezi zůstávajícími
SMOTE_TOY_SCALE = (30, 100)   # vzdálenost měříme po vydělení dnů 30 a ceny 100, aby odpovídala tomu, co je vidět v grafu
SMOTE_TOY_K = 5               # z kolika nejbližších odcházejících sousedů SMOTE vybírá


def _smote_dist(a, b):
    return float(np.hypot((a[0] - b[0]) / SMOTE_TOY_SCALE[0], (a[1] - b[1]) / SMOTE_TOY_SCALE[1]))


def _smote_toy_stayed():
    """Zůstávající zákazníci pomůcky 3.3.A: 55 náhodných bodů vpravo (pevné semínko), žádný těsně u osamělého
    odcházejícího, aby byl dobře vidět."""
    rng = np.random.RandomState(9)
    body = []
    while len(body) < 55:
        days_values, price = 17 + rng.rand() * 13, 100 + rng.rand() * 105
        if _smote_dist((days_values, price), SMOTE_TOY_CHURNED[-1]) < 0.06:
            continue
        body.append((round(float(days_values), 1), round(float(price), 1)))
    return body


def _smote_neighbors(a):
    return sorted((q for q in SMOTE_TOY_CHURNED if q != a), key=lambda q: _smote_dist(a, q))[:SMOTE_TOY_K]


def _smote_can_create(p, tol=0.006):
    """Může zákazníka p vytvořit SMOTE? Musí ležet na úsečce mezi odcházejícím a jedním z jeho 5 nejbližších
    odcházejících sousedů (tolerance pokryje zaokrouhlení na dvě desetinná místa v tabulce pomůcky)."""
    sx, sy = SMOTE_TOY_SCALE
    for a in SMOTE_TOY_CHURNED:
        for b in _smote_neighbors(a):
            dx, dy = (b[0] - a[0]) / sx, (b[1] - a[1]) / sy
            px, py = (p[0] - a[0]) / sx, (p[1] - a[1]) / sy
            lam = (px * dx + py * dy) / (dx * dx + dy * dy)
            if 0.01 <= lam <= 0.99 and np.hypot(px - lam * dx, py - lam * dy) < tol:
                return True
    return False


def _smote_stayers_around(p, stayed, k=7):
    """Kolik ze 7 nejbližších skutečných zákazníků bodu p zůstalo: nejvýš 2 = zapadne mezi odcházející,
    aspoň 5 = šum, 3 až 4 = leží na hranici."""
    everyone = [(q, 1) for q in SMOTE_TOY_CHURNED] + [(q, 0) for q in stayed]
    closest = sorted(everyone, key=lambda t: _smote_dist(p, t[0]))[:k]
    return sum(1 for _, left_ in closest if not left_)


_SMOTE_TOOL_HTML = r"""
<div id="__ID__" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;font-size:14px;
     color:#222;background:#fff;padding:10px 14px;border-radius:8px;border:1px solid #ddd;max-width:740px">
  <div class="smote-msg" style="min-height:40px;margin:2px 0 6px;color:#444;line-height:1.45"></div>
  <svg viewBox="0 0 680 390" width="100%" style="display:block;max-width:710px" role="img"></svg>
  <div style="font-size:12px;color:#666">šedá = zůstal, oranžová = odešel, žlutý kosočtverec = nový zákazník ze SMOTE</div>
  <button class="smote-reset" style="margin-top:8px;font-size:13px;padding:3px 10px;cursor:pointer">Začít znovu</button>
  <div class="smote-tab"></div>
</div>
<script>
(function () {
  const D = __DATA__, root = document.getElementById("__ID__");
  if (!root) return;
  const sv = root.querySelector("svg"), msgEl = root.querySelector(".smote-msg"), tabEl = root.querySelector(".smote-tab");
  const NS = "http://www.w3.org/2000/svg";
  const L = 60, R = 650, T = 18, B = 345, X = d => L + (d / 30) * (R - L), Y = c => B - ((c - 95) / 115) * (B - T);
  const churn = D.churn, stay = D.stay, sx = D.scale[0], sy = D.scale[1];
  const dist = (a, b) => Math.hypot((a[0] - b[0]) / sx, (a[1] - b[1]) / sy);
  const neighbors = a => churn.filter(q => q !== a).sort((p, q) => dist(a, p) - dist(a, q)).slice(0, D.k);
  const el = (t, attrs) => { const e = document.createElementNS(NS, t); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  const txt = (x, y, s, anchor) => { const t = el("text", {x: x, y: y, "text-anchor": anchor || "start", "font-size": 12, fill: "#555"}); t.textContent = s; return t; };
  const f = v => (Math.round(v * 100) / 100).toFixed(2).replace(".", ",");
  let A = null, Bp = null, nbr = [], created = [];
  const msg = s => { msgEl.innerHTML = s; };

  function draw() {
    while (sv.firstChild) sv.removeChild(sv.firstChild);
    sv.appendChild(el("line", {x1: L, y1: B, x2: R, y2: B, stroke: "#888", "stroke-width": 0.7}));
    sv.appendChild(el("line", {x1: L, y1: B, x2: L, y2: T, stroke: "#888", "stroke-width": 0.7}));
    for (let d = 0; d <= 30; d += 5) sv.appendChild(txt(X(d), B + 16, d, "middle"));
    for (let c = 100; c <= 200; c += 25) sv.appendChild(txt(L - 8, Y(c) + 4, c, "end"));
    sv.appendChild(txt((L + R) / 2, B + 36, "dny poslechu za poslední měsíc", "middle"));
    sv.appendChild(txt(L + 6, T + 2, "měsíční cena (Kč)"));
    stay.forEach(p => sv.appendChild(el("circle", {cx: X(p[0]), cy: Y(p[1]), r: 4.5, fill: "#B4B2A9", stroke: "#5F5E5A", "stroke-width": 0.5})));
    if (A) nbr.forEach(n => sv.appendChild(el("line", {x1: X(A[0]), y1: Y(A[1]), x2: X(n[0]), y2: Y(n[1]), stroke: "#D85A30", "stroke-width": 0.8, "stroke-dasharray": "3 3"})));
    if (A && Bp) sv.appendChild(el("line", {x1: X(A[0]), y1: Y(A[1]), x2: X(Bp[0]), y2: Y(Bp[1]), stroke: "#D85A30", "stroke-width": 2}));
    churn.forEach(p => {
      const isA = p === A, isB = p === Bp, isN = nbr.includes(p);
      const c = el("circle", {cx: X(p[0]), cy: Y(p[1]), r: isA || isB ? 8 : 6, fill: isA || isB ? "#D85A30" : "#F0997B",
                              stroke: isN && !isB ? "#712B13" : "#993C1D", "stroke-width": isN ? 2 : 0.5, style: "cursor:pointer"});
      c.addEventListener("click", () => clickChurned(p));
      sv.appendChild(c);
    });
    created.forEach((n, i) => {
      sv.appendChild(el("rect", {x: X(n[0]) - 6, y: Y(n[1]) - 6, width: 12, height: 12, transform: "rotate(45 " + X(n[0]) + " " + Y(n[1]) + ")",
                                 fill: "#FAC775", stroke: "#854F0B", "stroke-width": 1.2}));
      sv.appendChild(txt(X(n[0]) + 9, Y(n[1]) + 14, "N" + (i + 1)));
    });
    if (A && Bp) for (let i = 1; i < 20; i++) {
      const lam = i / 20, x = A[0] + lam * (Bp[0] - A[0]), y = A[1] + lam * (Bp[1] - A[1]);
      const h = el("circle", {cx: X(x), cy: Y(y), r: 6, fill: "transparent", style: "cursor:pointer"});
      h.addEventListener("mouseenter", () => { h.setAttribute("fill", "#FAC775");
        msg("Číslo " + f(lam) + ": nový zákazník by měl " + f(x) + " dní poslechu a cenu " + f(y) + " Kč. Kliknutím ho vytvoříte."); });
      h.addEventListener("mouseleave", () => h.setAttribute("fill", "transparent"));
      h.addEventListener("click", () => create(x, y));
      sv.appendChild(h);
    }
  }
  function clickChurned(p) {
    if (A && nbr.includes(p)) { Bp = p; draw(); msg("Najeďte myší na úsečku a klikněte tam, kde má vzniknout nový zákazník."); return; }
    if (p === A) return;
    A = p; Bp = null; nbr = neighbors(p); draw();
    msg("Od tohoto zákazníka SMOTE začne. Čárkovaně je jeho 5 nejbližších odcházejících sousedů, klikněte na jednoho z nich. " +
        "Kliknutím na jiného odcházejícího změníte výchozího zákazníka.");
  }
  function create(x, y) {
    created.push([x, y]); draw(); table();
    msg("Vytvořili jste zákazníka N" + created.length + ". Můžete kliknout na jiné místo úsečky, na jiného souseda, nebo začít od jiného odcházejícího.");
  }
  function table() {
    tabEl.innerHTML = created.length ? "<table style='border-collapse:collapse;font-size:13px;margin-top:8px'>" +
      "<tr><th style='border:1px solid #ccc;padding:3px 10px;text-align:left'>nový zákazník</th><th style='border:1px solid #ccc;padding:3px 10px'>dny poslechu</th>" +
      "<th style='border:1px solid #ccc;padding:3px 10px'>cena (Kč)</th></tr>" +
      created.map((n, i) => "<tr><td style='border:1px solid #ccc;padding:3px 10px'>N" + (i + 1) + "</td><td style='border:1px solid #ccc;padding:3px 10px;text-align:right'>" +
        f(n[0]) + "</td><td style='border:1px solid #ccc;padding:3px 10px;text-align:right'>" + f(n[1]) + "</td></tr>").join("") + "</table>" : "";
  }
  function reset() { created = []; A = null; Bp = null; nbr = []; table(); draw(); msg("Klikněte na odcházejícího zákazníka (oranžový bod), od kterého má SMOTE začít."); }
  root.querySelector(".smote-reset").addEventListener("click", reset);
  reset();
})();
</script>
"""


def smote_tool():
    """Pomůcka 3.3.A: SMOTE krok za krokem na vymyšlených zákaznících. Student kliká přímo do grafu, proto je pomůcka
    napsaná v JavaScriptu: běží ve výstupu buňky a na Python ani na ipywidgets nečeká."""
    import uuid
    data = json.dumps({"churn": SMOTE_TOY_CHURNED, "stay": _smote_toy_stayed(), "scale": SMOTE_TOY_SCALE,
                       "k": SMOTE_TOY_K})
    display(HTML(_SMOTE_TOOL_HTML.replace("__ID__", "smote" + uuid.uuid4().hex[:8]).replace("__DATA__", data)))


def task_smote_points():
    """Úloha 3.a: student v pomůcce 3.3.A vytvoří jednoho zákazníka, který zapadne mezi odcházející, a jednoho, který
    bude šum. Každý se hodnotí zvlášť: SMOTE ho musí umět vytvořit a podle 7 nejbližších skutečných zákazníků musí
    ležet mezi odcházejícími (nejvýš 2 zůstávající), nebo mezi zůstávajícími (aspoň 5). Zákazník na hranici a
    prohozená políčka dostanou radu a nepočítají se jako nesprávný pokus."""
    from helpers_common import MultiTask, _number_from_text   # import až tady: autoreload pak jména vždy najde
    staying = _smote_toy_stayed()
    ZELENA, CERVENA, ORANZOVA = "#1b7f4c", "#c0392b", "#b7791f"
    KRATKE = ["zapadne mezi odcházející", "šum"]   # krátké názvy políček do odrážek ve zprávě
    explanations = ["Leží mezi ostatními odcházejícími, takže je to pro model věrohodný příklad odcházejícího zákazníka.",
                  "Leží mezi zůstávajícími. Model by se z něj učil, že takhle vypadá odcházející zákazník, i když "
                  "zákazníci kolem něj zůstali."]
    prohozeno = ["Zkuste se v grafu podívat, kde tenhle zákazník leží. Zapadá opravdu mezi ostatní odcházející, nebo "
                 "se spíš ztrácí mezi zůstávajícími?",
                 "Zkuste se v grafu podívat, kde tenhle zákazník leží. Ztrácí se opravdu mezi zůstávajícími, nebo spíš "
                 "zapadá mezi ostatní odcházející?"]
    hranice = ("Tenhle zákazník leží zrovna na hranici mezi odcházejícími a zůstávajícími. Zkuste vybrat takového, "
               "u kterého je to v grafu jasnější.")
    conclusion = ("SMOTE funguje dobře, když odcházející tvoří souvislou skupinu. Osamělý odcházející mezi zůstávajícími "
             "má nejbližší odcházející sousedy daleko, úsečka k nim vede přes zůstávající zákazníky a noví "
             "„odcházející“ na ní padnou mezi ně. Tam, kde se odcházející a zůstávající překrývají, proto SMOTE "
             "přidává šum.")
    procedure = ("Zákazníky si vytvořte v pomůcce 3.3.A nad úlohou a jejich atributy opište z tabulky pod grafem. Pro první "
              "políčko začněte od odcházejícího uprostřed oranžové skupiny. Pro šum začněte od odcházejícího, který "
              "stojí sám mezi zůstávajícími.")

    class SmoteTask(MultiTask):
        def _inputs(self, w):
            fields = [(w.Text(value="", placeholder="dny poslechu", layout=w.Layout(width="14ch")),
                     w.Text(value="", placeholder="cena (Kč)", layout=w.Layout(width="14ch"))) for _ in self.labels]
            return ([w.HBox([d, c]) for d, c in fields],
                    lambda: tuple((_number_from_text(d.value), _number_from_text(c.value)) for d, c in fields))

        def _evaluate(self, value):
            if any(v is None for pair_list in value for v in pair_list):
                return "chybí"
            self._states = []
            for i, p in enumerate(value):
                if not _smote_can_create(p):
                    self._states.append(("vedle", ""))
                    continue
                s = _smote_stayers_around(p, staying)
                kind_ = "šum" if s >= 5 else "zapadne" if s <= 2 else "hranice"
                if kind_ == ("zapadne", "šum")[i]:
                    self._states.append(("ok", ""))
                elif kind_ == "hranice":
                    self._states.append(("skoro", hranice))
                else:
                    self._states.append(("prohozeno", prohozeno[i]))
            kinds = {d for d, _ in self._states}
            return "správně" if kinds == {"ok"} else "špatně" if "vedle" in kinds else "pobídka"

        def _bullets_state(self):
            items_ = []
            for caption, (kind_, message_) in zip(KRATKE, self._states):
                if kind_ == "ok":
                    items_.append(f"<li><b>{caption}:</b> <span style='color:{ZELENA}'>správně.</span></li>")
                elif kind_ == "skoro":
                    items_.append(f"<li><b>{caption}:</b> {message_}</li>")
                elif kind_ == "prohozeno":
                    items_.append(f"<li style='color:{CERVENA}'><b>{caption}:</b> {message_}</li>")
            return f"<ul style='margin:4px 0'>{''.join(items_)}</ul>" if items_ else ""

        def _message(self, verdict):
            if verdict == "chybí":
                return f"<b style='color:{CERVENA}'>Nejdřív vyplňte všechna čtyři políčka.</b>"
            if verdict == "správně":
                bullets = "".join(f"<li><b>{p}:</b> <span style='color:{ZELENA}'>správně.</span> {v}</li>"
                                  for p, v in zip(KRATKE, explanations))
                return (f"<b style='color:{ZELENA}'>Správně.</b><ul style='margin:4px 0'>{bullets}</ul>"
                        f"<div style='margin-top:4px'>{conclusion}</div>")
            if verdict == "pobídka":
                return f"<b style='color:{ORANZOVA}'>Skoro.</b>" + self._bullets_state()
            self.wrong += 1
            if self.wrong >= 2:
                return f"<b style='color:{CERVENA}'>Zatím ne.</b> {procedure}" + self._bullets_state()
            return (f"<b style='color:{CERVENA}'>Zatím ne, zkuste to znovu.</b> Aspoň jednoho z těch zákazníků SMOTE "
                    "vytvořit nemůže, protože neleží na úsečce mezi odcházejícím a některým z jeho 5 nejbližších "
                    "odcházejících sousedů." + self._bullets_state())

    task_ = SmoteTask("smote", None, ["vytvořte zákazníka, který zapadne mezi odcházející",
                                     "vytvořte zákazníka, který bude šum, tedy padne mezi zůstávající"],
                     hint="Zákazníky si vytvořte v pomůcce 3.3.A nad úlohou a jejich atributy opište z tabulky pod grafem. "
                          "Šum vznikne, když SMOTE začne u odcházejícího, který je daleko od ostatních odcházejících.")
    task_.question = "V pomůcce 3.3.A vytvořte dva nové zákazníky a jejich atributy zadejte do políček níže."
    return task_.show()


def task_simple_models(data, X_train, y_train, under_idx, over_idx, X_smote, y_smote, X_va_scaled):
    """Úloha 3.c: pomohly úpravy tříd jednodušším modelům (logistická regrese, strom s hloubkou 6)? Student modely
    natrénuje sám kódem z nápovědy. Úloha si stejné modely natrénuje až po správné odpovědi a čísla dá do řešení."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from helpers_common import code_block as pre   # import až tady: autoreload pak nové jméno vždy najde

    def encoder_(hloubka):
        return ('variants = [("bez úprav", X_train, y_train, None, data.X_va),\n'
                '            ("váhy tříd", X_train, y_train, "balanced", data.X_va),\n'
                '            ("undersampling", X_train.iloc[under_idx], y_train[under_idx], None, data.X_va),\n'
                '            ("oversampling", X_train.iloc[over_idx], y_train[over_idx], None, data.X_va),\n'
                '            ("SMOTE", X_smote, y_smote, None, X_va_scaled)]\n'
                'for name, X_fit, y_fit, weights, X_val in variants:\n'
                f'    tree = DecisionTreeClassifier(max_depth={hloubka}, min_samples_leaf=20, class_weight=weights, '
                'random_state=SEED).fit(X_fit, y_fit)\n'
                '    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=weights)).fit(X_fit, y_fit)\n'
                '    pr_tree = average_precision_score(data.y_va, tree.predict_proba(X_val)[:, 1])\n'
                '    pr_logreg = average_precision_score(data.y_va, logreg.predict_proba(X_val)[:, 1])\n'
                '    print(f"{name:14} strom {pr_tree:.3f}   regrese {pr_logreg:.3f}")')

    KOSTRA = ('variants = [("bez úprav", X_train, y_train, None, data.X_va),\n'
              '            ("váhy tříd", ___),\n'
              '            ("undersampling", ___),\n'
              '            ("oversampling", ___),\n'
              '            ("SMOTE", ___)]\n'
              'for name, X_fit, y_fit, weights, X_val in variants:\n'
              '    tree = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight=weights, '
              'random_state=SEED).fit(X_fit, y_fit)\n'
              '    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=weights)).fit(X_fit, y_fit)\n'
              '    pr_tree = average_precision_score(data.y_va, tree.predict_proba(X_val)[:, 1])\n'
              '    pr_logreg = average_precision_score(data.y_va, logreg.predict_proba(X_val)[:, 1])\n'
              '    print(f"{name:14} strom {pr_tree:.3f}   regrese {pr_logreg:.3f}")')

    variants = [("bez úprav", X_train, y_train, None, data.X_va), ("váhy tříd", X_train, y_train, "balanced", data.X_va),
                ("undersampling", X_train.iloc[under_idx], y_train[under_idx], None, data.X_va),
                ("oversampling", X_train.iloc[over_idx], y_train[over_idx], None, data.X_va),
                ("SMOTE", X_smote, y_smote, None, X_va_scaled)]   # SMOTE běží na standardizovaných datech
    S_KYM = {"váhy tříd": "s vahami tříd", "undersampling": "s undersamplingem", "oversampling": "s oversamplingem",
             "SMOTE": "se SMOTE"}
    state_ = {}

    def vysledky():
        """PR-AUC stromu a regrese pro všech pět variant, zaokrouhlené jako výpis studentova kódu."""
        if not state_:
            for nazev, X, y, weights_, X_val in variants:
                tree_ = DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight=weights_,
                                               random_state=SEED).fit(X, y)
                logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=weights_)).fit(X, y)
                state_[nazev] = (round(average_precision_score(data.y_va, tree_.predict_proba(X_val)[:, 1]), 3),
                               round(average_precision_score(data.y_va, logreg.predict_proba(X_val)[:, 1]), 3))
            gb = HistGradientBoostingClassifier(early_stopping=True, random_state=SEED).fit(X_train, y_train)
            state_["gb"] = round(average_precision_score(data.y_va, gb.predict_proba(data.X_va)[:, 1]), 3)
        return state_

    def join_with_and(casti):
        return casti[0] if len(casti) == 1 else ", ".join(casti[:-1]) + " a " + casti[-1]

    def solution_():
        r = vysledky()
        adjustments = [v[0] for v in variants[1:]]
        tree0, logreg0 = r["bez úprav"]
        logreg_adjusted = [r[v][1] for v in adjustments]
        if max(logreg_adjusted) < logreg0:
            t_logreg = (f"Logistické regresi všechny úpravy PR-AUC snížily, z {_c(logreg0)} bez úprav na "
                         f"{_c(min(logreg_adjusted))} až {_c(max(logreg_adjusted))}.")
        else:
            t_logreg = (f"Logistická regrese měla bez úprav PR-AUC {_c(logreg0)}, s úpravami "
                         f"{_c(min(logreg_adjusted))} až {_c(max(logreg_adjusted))}.")
        better = [(v, r[v][0] - tree0) for v in adjustments if r[v][0] > tree0]
        worse = [v for v in adjustments if r[v][0] < tree0]
        casti = []
        if better:
            casti.append("Rozhodovací strom si polepšil " + join_with_and([f"{S_KYM[v]} o {_c(d)}" for v, d in better]))
        if worse:
            casti.append((join_with_and([S_KYM[v] for v in worse]) + " si pohoršil") if better
                         else "Rozhodovací strom si pohoršil " + join_with_and([S_KYM[v] for v in worse]))
        t_tree = (", ".join(casti) + f" (bez úprav měl {_c(tree0)}). I s nejlepší úpravou má PR-AUC jen "
                   f"{_c(max(r[v][0] for v in adjustments))}, zatímco gradient boosting bez úprav {_c(r['gb'])}.")
        return (f"<ul style='margin:4px 0'><li>{t_logreg}</li><li>{t_tree}</li></ul>"
                "<b>Proč úpravy nepomohly ani jednodušším modelům?</b> Úpravy tříd skoro nemění, jak model zákazníky "
                "seřadí, hlavně posunou jeho pravděpodobnosti nahoru. PR-AUC hodnotí právě pořadí, a práh si navíc "
                f"volíme sami (kapitola 5). Ve vzorku 50 000 trénovacích zákazníků je {fmt_number(int(np.sum(y_train)))} "
                "odcházejících, a to stačí, aby se je model naučil poznat i bez pomoci. Ke stejnému závěru došla "
                "simulační studie: úpravy tříd nezlepšily, jak model řadí případy, a pravděpodobnosti nadhodnotily "
                "(van den Goorbergh et al., 2022).<br><br>"
                "Úpravy tříd se naopak hodí, když"
                "<ul style='margin:4px 0'>"
                "<li>práh nejde posunout, protože systém pracuje jen s rozhodnutím „ano, nebo ne“, nebo model "
                "nedává pravděpodobnosti (Elor a Averbuch-Elor, 2022),</li>"
                "<li>menšinových případů je absolutně málo, třeba jen desítky, a model nemá z čeho hranici mezi "
                "třídami naučit (H. He a Garcia, 2009),</li>"
                "<li>je dat tolik, že trénovat na všech je zbytečně drahé. Undersampling pak data zmenší skoro bez "
                "ztráty výkonu, jak to dělají například systémy, které předpovídají kliknutí na reklamy "
                "(Seiffert et al., 2010; X. He et al., 2014).</li></ul>")

    options_ = ["Ano: oběma modelům úpravy pomohly a nejvíc jim pomohl SMOTE.",
                "Ne: regresi úpravy PR-AUC snížily a strom si polepšil jen asi o setinu.",
                "Ano, ale jen regresi: strom si s nevyváženými třídami poradí sám.",
                "Nedá se říct: oba modely mají tak nízké PR-AUC, že na rozdílech nezáleží."]

    class SimpleModelsTask(ChoiceTask):
        def _message(self, verdict):
            if verdict == "správně":
                return "<b style='color:#1b7f4c'>Správně.</b><div style='margin-top:4px'>" + solution_() + "</div>"
            if verdict in ("špatně", "blízko"):
                self.wrong += 1
                if self.wrong >= 2:
                    return ("<b style='color:#c0392b'>Zatím ne.</b> Tady je hotový kód. Zkopírujte ho do nové buňky "
                            "pod úlohou, spusťte ho a porovnejte každý řádek s řádkem „bez úprav“." + pre(encoder_(6)))
                return "<b style='color:#c0392b'>Zatím ne, zkuste to znovu.</b>"
            return super()._message(verdict)

    return SimpleModelsTask(options_[1], options_,
                            feedback={options_[0]: "Podívejte se u obou modelů na řádek SMOTE. Je opravdu nad řádkem "
                                                   "„bez úprav“?",
                                      options_[3]: "Hodnoty se liší jen v setinách, ale porovnat je jde. Je některý "
                                                   "řádek výrazně nad řádkem „bez úprav“?"},
                            hint="Kód na trénování a hodnocení je hotový, doplňte jen seznam variant. Každá varianta "
                                 "má pět položek: název, trénovací atributy, trénovací churn, váhy tříd (jdou do "
                                 "<code>class_weight</code>) a validační atributy. Úpravy připravila buňka s porovnáním "
                                 "úprav výše."
                                 "<ul style='margin:4px 0'>"
                                 "<li><b>váhy tříd</b>: stejná data jako bez úprav, mění se jen váhy,</li>"
                                 "<li><b>undersampling a oversampling</b>: z <code>X_train</code> a <code>y_train</code> "
                                 "vyberte řádky na pozicích <code>under_idx</code>, nebo <code>over_idx</code> "
                                 "(u tabulky pandas přes <code>.iloc[...]</code>),</li>"
                                 "<li><b>SMOTE</b>: data <code>X_smote</code> a <code>y_smote</code>. Vznikla ze "
                                 "standardizovaných atributů, takže i validační atributy musí být standardizované.</li>"
                                 "</ul>" + pre(KOSTRA)).show()


def task_combination(lc, model="gradient boosting"):
    r = optimal_settings(lc).loc[model]
    hloubky = [complexity_label(model, h) for h in COMPLEXITY_OPTIONS[model]]
    velikosti = [fmt_number(n) for n in PRECOMPUTE_SIZES]
    answer_ = (r["hloubka"], fmt_number(r["velikost vzorku"]))
    complexity_name = "velikost sítě" if model == "neuronová síť" else "hloubka"
    # pobídka na složitější kombinaci se stejným vzorkem: PR-AUC o kousek vyšší, ale trénuje se o víc než 10 % déle
    s = summarize_curves(lc)
    s = s[(s["model"] == model) & (s["velikost"] == r["velikost vzorku"])].set_index("hloubka")
    hranice = OPTIMUM_SHARE * r["nejlepší: PR-AUC"]
    feedback = []
    for h, row_ in s.iterrows():
        if h == r["hloubka"] or row_["PR-AUC validace"] < hranice or row_["čas [s]"] <= r["čas [s]"] * (1 + TIME_TOLERANCE):
            continue
        difference = row_["PR-AUC validace"] - r["PR-AUC validace"]
        feedback.append((0, h, f"{complexity_name.capitalize()} {h} má sice "
                               + (f"o {_c(difference)} vyšší PR-AUC" if difference > 0 else "podobné PR-AUC")
                               + f", ale trénuje se o {fmt_percent(row_['čas [s]'] / r['čas [s]'] - 1, 0)} déle. "
                               "Úloha hledá nejrychlejší kombinaci, která 95 % nejlepšího PR-AUC dosáhne, ne tu "
                               "s nejvyšším PR-AUC. Tak malý rozdíl v PR-AUC je navíc jen kolísání měření."))
    return ChoicesTask(answer_, {complexity_name: hloubky, "velikost vzorku": velikosti}, feedback=feedback,
                       parts=[f"<b>{answer_[0]}</b>.",
                              f"<b>{answer_[1]}</b> zákazníků (PR-AUC {_c(r['PR-AUC validace'])}, "
                              f"{_share_text(r['z nejlepšího PR-AUC'])} nejlepšího)."],
                       hint="Nejdřív najděte nejlepší PR-AUC modelu (dlaždice ukáže 100,0 %), potom hledejte "
                            "nejmenší čas mezi kombinacemi s aspoň 95,0 %.",
                       solution=_combination_solution(lc, model, r, complexity_name)).show()


def _combination_solution(lc, model, r, complexity_name):
    """Řešení úlohy 4.3.b: pro každou hloubku nejmenší vzorek, který dosáhne 95 % nejlepšího PR-AUC."""
    s = summarize_curves(lc)
    s = s[s["model"] == model]
    hranice = OPTIMUM_SHARE * r["nejlepší: PR-AUC"]
    groups = {}   # nejmenší dostatečný vzorek → hloubky
    for h, sh in s.groupby("hloubka", sort=False):
        ok = sh[sh["PR-AUC validace"] >= hranice].sort_values("velikost")
        key_ = int(ok.iloc[0]["velikost"]) if len(ok) else None
        groups.setdefault(key_, []).append(str(h))
    join_ = lambda x: x[0] if len(x) == 1 else ", ".join(x[:-1]) + " a " + x[-1]
    instrumental = "velikostí sítě" if complexity_name == "velikost sítě" else "hloubkou"
    casti = []
    for n, hl in sorted(groups.items(), key=lambda x: -(x[0] or 10**9)):
        if n is None:
            casti.append(f"s {instrumental} {join_(hl)} ji nedosáhne vůbec")
        else:
            casti.append(f"s {instrumental} {join_(hl)} {'až' if n > r['velikost vzorku'] else 'už'} při "
                         f"{fmt_number(n)} zákazníků")
    return ("Větší vzorky a hlubší stromy přidají jen tisíciny PR-AUC, ale trénování trvá déle.<br><br>"
            f"Z pomůcky je ale vidět i to, že **kolik dat model potřebuje, závisí na jeho hloubce**. Hranice 95 % "
            f"nejlepšího PR-AUC dosáhne model {join_(casti)}. Mělké stromy zachytí jen jednoduché vztahy, a aby se "
            "k cíli přiblížily, potřebují mnohem víc zákazníků. Hlubší stromy cíle dosáhnou s menším vzorkem, "
            "ale každý strom se trénuje déle. Velikost vzorku proto nejde zvolit bez hloubky a obojí hledáme "
            "společně. Stejné pravidlo pro všechny modely najednou použije buňka pod úlohou.").replace(
        "**kolik dat model potřebuje, závisí na jeho hloubce**", "<b>kolik dat model potřebuje, závisí na jeho hloubce</b>")



SAMPLE_SIZE_DIR = RESULTS_DIR / "sample_size"   # předpočty k odhadu velikosti vzorku (scripts/precompute_sample_size_methods.py)


METHOD_RUNS_FILE = SAMPLE_SIZE_DIR / "method_runs.json"


SANDBOX_RUNS_FILE = SAMPLE_SIZE_DIR / "sandbox_runs.json"


REFERENCE_CURVES_FILE = SAMPLE_SIZE_DIR / "reference_learning_curves.json"


LAB_MODELS = ["gradient boosting", "neuronová síť"]


MAX_N = 700_000


GAIN_LIMIT = 0.05            # hranice zisku progresivního vzorkování (výukové nastavení)


SMOOTH_WINDOW = 1.07         # vyhlazení: průměr velikostí vzorku, které se liší nejvýš o 7 % (na jemné mřížce asi 7 sousedů)


def _read_file(path_, part_value):
    path_ = Path(path_)
    if not path_.exists():
        raise FileNotFoundError(f"Soubor {path_.name} chybí. Spusťte v hlavní složce: "
                                f"python scripts/precompute_sample_size_methods.py {part_value}")
    return json.loads(path_.read_text(encoding="utf-8"))


def load_method_runs(path_=METHOD_RUNS_FILE):
    """Skutečné běhy metod: seznam slovníků (model, metoda, kriterium, beh, kroky)."""
    return _read_file(path_, "metody")["runs"]


def load_sandbox_runs(path_=SANDBOX_RUNS_FILE):
    """Pískoviště: každé nastavení posuvníků proběhlo doopravdy jednou (progresivní vzorkování až do konce dat)."""
    return _read_file(path_, "piskoviste")


def load_reference_curves(path_=REFERENCE_CURVES_FILE):
    """Referenční křivka (klíč): jeden řádek = jeden model natrénovaný na vzorku velikosti n."""
    return pd.DataFrame(_read_file(path_, "reference")["runs"]).rename(columns={"opakovani": "opakování"})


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
    selection = sorted((r for r in runs if r["model"] == model and r["metoda"] == metoda and r["kriterium"] == kriterium),
                   key=lambda r: r["beh"])
    return [r["kroky"] for r in selection]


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
    values_ = curve.to_numpy()
    smooth = pd.Series([values_[np.abs(log_n - x) <= np.log(window)].mean() for x in log_n], index=curve.index)
    return curve, smooth


def _keys_from(d):
    curve, smooth = smooth_curve(d, d["model"].iloc[0])
    best = curve.loc[MAX_N]
    above = smooth >= OPTIMUM_SHARE * best
    below_ = above[~above].index
    opt95 = above[above.index > (below_.max() if len(below_) else 0)].index.min()
    f = lambda n: np.interp(np.log(n), np.log(smooth.index), smooth.to_numpy())
    ns = smooth.index[(smooth.index >= 500) & (smooth.index <= MAX_N / 2)]
    gain = pd.Series([f(2 * n) / f(n) - 1 for n in ns], index=ns)
    above_ = gain[gain >= GAIN_LIMIT].index
    opt_gain = gain[gain.index > (above_.max() if len(above_) else 0)].index.min()
    return float(best), int(opt95), int(opt_gain), gain


def reference_keys(ref, model, boot=200, seed=0):
    """Klíč z referenční křivky a jeho 95% interval z přelosování opakování (bootstrap):

    opt95    nejmenší vzorek, od kterého vyhlazená křivka zůstane nad 95 % PR-AUC na všech datech (klíč pro bisekci),
    opt_gain nejmenší vzorek, od kterého by zdvojnásobení dat přidalo méně než 5 % (klíč pro progresivní vzorkování)."""
    key_ = (id(ref), model, boot)
    if key_ in _CACHE:
        return _CACHE[key_]
    d = ref[ref["model"] == model]
    best, opt95, opt_gain, gain = _keys_from(d)
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in d.groupby("n")]
    samples = []
    for _ in range(boot):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        samples.append(_keys_from(d.loc[idx])[1:3])
    samples = np.array(samples)
    vysledek = {"best": best, "opt95": opt95, "ci95": tuple(int(v) for v in np.percentile(samples[:, 0], [2.5, 97.5]).round()),
                "opt_gain": opt_gain, "ci_gain": tuple(int(v) for v in np.percentile(samples[:, 1], [2.5, 97.5]).round()),
                "gain": gain}
    _CACHE[key_] = vysledek
    return vysledek


def _svg_curve(ref, model, width_=640, height_=270, extra="", keys_=("opt95",), ymin=None):
    """Šedá čára = vyhlazená referenční křivka; svislé čárkované čáry = klíče."""
    curve, smooth = smooth_curve(ref, model)
    keys = reference_keys(ref, model)
    x0, x1 = np.log(180), np.log(800_000)
    y0 = max(0, smooth.min() - 0.03) if ymin is None else ymin
    y1 = smooth.max() + 0.02
    X = lambda n: 50 + (np.log(n) - x0) / (x1 - x0) * (width_ - 70)
    Y = lambda v: 22 + (y1 - min(max(v, y0), y1)) / (y1 - y0) * (height_ - 57)
    body = " ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in smooth.items())
    axes = "".join(f"<line x1='{X(n):.1f}' x2='{X(n):.1f}' y1='15' y2='{height_-35}' stroke='#ddd' stroke-width='0.5'/>"
                  f"<text x='{X(n):.1f}' y='{height_-20}' font-size='11' text-anchor='middle' fill='#777'>{fmt_number(n)}</text>"
                  for n in (200, 1000, 10_000, 100_000, 700_000))
    ytick = "".join(f"<text x='46' y='{Y(v)+4:.1f}' font-size='11' text-anchor='end' fill='#777'>{_num(v, 2)}</text>"
                    f"<line x1='50' x2='{width_-20}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='#eee' stroke-width='0.5'/>"
                    for v in np.linspace(y0, y1, 4))
    captions = {"opt95": "optimum (95 % maxima)", "opt_gain": "zisk ze zdvojnásobení pod 5 %"}
    lines = ""
    for i, k in enumerate(keys_):            # první klíč popíšeme dole, druhý nahoře, aby se popisky nepřekrývaly
        n = keys[k]
        lines += (f"<line x1='{X(n):.1f}' x2='{X(n):.1f}' y1='15' y2='{height_-35}' stroke='#6b6a65' stroke-dasharray='4 3'/>"
                 f"<text x='{X(n)+4:.1f}' y='{height_-42 if i == 0 else 30}' font-size='11' fill='#6b6a65'>{captions[k]}: {fmt_number(n)}</text>")
    return (f"<svg width='{width_}' height='{height_}' style='font-family:sans-serif'>{ytick}{axes}"
            f"<polyline points='{body}' fill='none' stroke='#9c9a92' stroke-width='2'/>{lines}"
            f"<text x='12' y='{(height_-35)/2:.0f}' font-size='11' fill='#555' transform='rotate(-90 12 {(height_-35)/2:.0f})' text-anchor='middle'>PR-AUC</text>"
            f"{extra(X, Y) if callable(extra) else extra}"
            f"<text x='{width_/2}' y='{height_-4}' font-size='11' text-anchor='middle' fill='#555'>počet trénovacích zákazníků (logaritmická osa)</text></svg>")


def show_reference_curve(ref, model="gradient boosting", bisection=None):
    """Referenční křivka: průměr každé velikosti (tečky), vyhlazená křivka (čára), optimum a kde skončila bisekce."""
    curve, smooth = smooth_curve(ref, model)
    keys = reference_keys(ref, model)

    def dots(X, Y):
        out = "".join(f"<circle cx='{X(n):.1f}' cy='{Y(v):.1f}' r='2' fill='#2a78d6' opacity='0.6'/>" for n, v in curve.items())
        if bisection:
            out += (f"<line x1='{X(bisection):.1f}' x2='{X(bisection):.1f}' y1='15' y2='235' stroke='#1baf7a' stroke-width='2'/>"
                    f"<text x='{X(bisection) + 4:.1f}' y='30' font-size='11' fill='#1b7f4c'>bisekce: {fmt_number(bisection)}</text>")
        return out
    sentence = ""
    if bisection:
        sentence = (f" Zelená čára je místo, kde skončila bisekce: {fmt_number(bisection)} zákazníků, tedy "
                f"{_deviation(bisection, keys['opt95'])} od optima.")
    display(HTML(_svg_curve(ref, model, extra=dots, keys_=("opt95",))
                 + f"<div style='font-size:13px;max-width:640px'><b>{model}:</b> tečky jsou průměrné PR-AUC modelů na jednotlivých "
                   "velikostech vzorku, šedá čára je vyhlazená křivka. Čárkovaná čára je optimum: od této velikosti má křivka "
                   f"aspoň 95 % PR-AUC na všech datech ({fmt_number(keys['opt95'])} zákazníků).{sentence}</div>"))


def _deviation(n, key_):
    return f"{100 * (n / key_ - 1):+.0f} %".replace("-", "−")


_KRITERIA_PROG = {"zisk": "zisk při zdvojnásobení dat pod 5 %", "nula": "sklon může být 0 (statisticky)"}


_KRITERIA_BIS = {"cíl": "cíl: 95 % maxima", "t-test": "t-test: rozdíl není významný"}


class RepeatedRunsTool:
    """Pomůcka 3.4.D (kapitola 4.6): přehraje opakované běhy progresivního vzorkování se základním nastavením (jiní zákazníci)."""

    def __init__(self, runs=None, ref=None):
        self.runs, self.ref = _runs(runs), _ref(ref)

    def _html(self, model, kriterium, beh):
        kroky = get_run(self.runs, model, "progresivní", kriterium, beh)
        fits = [lrls(step_models(k), k["n"]) for k in kroky]

        def draw(X, Y):
            out = ""
            for k, f in zip(kroky, fits):
                colour = "#1baf7a" if k["zastavit"] else "#e5484d"
                od, do = min(k["velikosti"]), max(k["velikosti"])
                ys = [f["intercept"] + f["sklon"] * n / 1000 for n in (od, do)]
                out += (f"<line x1='{X(od):.1f}' x2='{X(do):.1f}' y1='{Y(ys[0]):.1f}' y2='{Y(ys[1]):.1f}' "
                        f"stroke='{colour}' stroke-width='3'/>"
                        f"<circle cx='{X(k['n']):.1f}' cy='{Y(f['prumer']):.1f}' r='4' fill='{colour}'/>")
            return out
        stop = kroky[-1]["n"]
        modely, velikosti = trained_count(kroky)
        radky = "".join(
            f"<tr><td>{fmt_number(k['n'])}</td><td>{_num(f['prumer'])}</td>"
            f"<td>{_num(f['low'], 4).replace('-', '−')} až {_num(f['high'], 4).replace('-', '−')}</td>"
            f"<td>{_num(100 * f['zisk'], 1)} %</td>"
            f"<td style='color:{'#1b7f4c' if k['zastavit'] else '#c0392b'}'>{'zastavit' if k['zastavit'] else 'pokračovat'}</td></tr>"
            for k, f in zip(kroky, fits))
        return (_svg_curve(self.ref, model, extra=draw, keys_=())
                + f"<div style='margin:6px 0'>Běh {beh + 1} se zastavil u <b>{fmt_number(stop)}</b> zákazníků. Natrénováno {modely} modelů "
                  f"na {velikosti} velikostech vzorku za {_num(run_time(kroky), 1)} s.</div>"
                + "<table style='font-size:12px'><tr><th>bod řady</th><th>průměrné PR-AUC</th>"
                  "<th>95% interval sklonu (PR-AUC na 1 000 zákazníků)</th><th>zisk při zdvojnásobení</th><th>rozhodnutí</th></tr>"
                  f"{radky}</table>")

    def show(self):
        import ipywidgets as w
        s = {"description_width": "initial"}
        model = w.Dropdown(style=s, options=LAB_MODELS, value=LAB_MODELS[0], description="model:")
        criterion_box = w.Dropdown(style=s, description="kdy zastavit:")
        beh = w.Dropdown(style=s, description="běh:")
        reset = w.Button(description="Výchozí nastavení")
        out = w.HTML()

        def options_(_=None):
            criterion_box.options = [(_KRITERIA_PROG[k], k) for k in _KRITERIA_PROG
                            if get_runs(self.runs, model.value, "progresivní", k)]
            criterion_box.value = criterion_box.options[0][1]
            behy(None)

        def behy(_=None):
            count_ = len(get_runs(self.runs, model.value, "progresivní", criterion_box.value))
            beh.options = [(f"{i + 1} z {count_}", i) for i in range(count_)]
            beh.value = 0
            refresh()

        def refresh(_=None):
            try:
                if beh.value is not None:
                    out.value = self._html(model.value, criterion_box.value, beh.value)
            except Exception as chyba:
                out.value = f"<pre style='color:#c0392b'>Chyba v pomůcce: {type(chyba).__name__}: {chyba}</pre>"

        def to_default(_=None):
            model.value = LAB_MODELS[0]
            options_()
        model.observe(options_, names="value")
        criterion_box.observe(behy, names="value")
        beh.observe(refresh, names="value")
        reset.on_click(to_default)
        options_()
        display(w.VBox([w.HBox([model, criterion_box]), w.HBox([beh, reset]), out]))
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
    return GuidedTask([(*_exact(16_000), "správně", ""),
                       (*_exact(32_000), "blízko", "Jste na dobré cestě, ale o jeden bod řady jste přidali. Sedm bodů by "
                                                     "stálo 7 × 30 = 210 modelů, a to už se do rozpočtu nevejde."),
                       (*_exact(8_000), "blízko", "Jste na dobré cestě, jen vám chybí jeden bod řady. Body 500 až 8 000 "
                                                    "stojí 5 × 30 = 150 modelů a na další bod ještě zbývá. Počítá se i první "
                                                    "bod 500."),
                       (*_exact(6), "blízko", "Šest je počet bodů řady, které se do rozpočtu vejdou. Ptáme se ale na "
                                                "velikost vzorku v posledním z nich."),
                       (5.5, 7, "blízko", "Pozor, bod řady se nedá natrénovat jen zčásti: buď na něj zbude všech 30 modelů, "
                                           "nebo žádný. Kolik celých bodů se vejde a jaký je ten poslední?"),
                       (*_exact(18), "blízko", "Tohle je 180 ÷ 10. Jeden bod řady ale nestojí 10 modelů: v jeho okolí "
                                                 "jsou 3 velikosti vzorku, každá desetkrát.")],
                      unit="zákazníků", label="největší bod řady:",
                      hint="Kolik modelů stojí jeden bod řady (3 velikosti v okolí, každá desetkrát)? Kolik takových bodů "
                           "se vejde do 180 modelů? Pak vypište řadu 500, 1 000, 2 000, … a najděte poslední bod.",
                      solution="Jeden bod řady stojí 3 × 10 = 30 modelů, takže 180 modelů stačí na 180 ÷ 30 = <b>6 bodů</b>: "
                               "500, 1 000, 2 000, 4 000, 8 000 a <b>16 000</b>. Rozpočet tedy dosáhne nejvýš bodu 16 000. "
                               "To ale <b>není odpověď metody</b>, jen strop, který si můžeme dovolit. O tom, kde se metoda zastaví, "
                               "rozhoduje hranice zisku. Základní běh se zastavil právě u 16 000 zákazníků, protože zisk tam "
                               "poprvé klesl pod 5 %, a rozpočet tak vyčerpal přesně. Že se strop a odpověď metody "
                               "shodují, je náhoda: s jinou hranicí nebo jinými zákazníky by se metoda zastavila jinde.").show()


def task_network_runs(runs=None):
    """Nejkratší a nejdelší běh progresivního vzorkování u neuronové sítě."""
    network_ = get_runs(_runs(runs), "neuronová síť", "progresivní", "zisk")
    ends = [estimate(k) for k in network_]
    plateau = ", ".join(f"{_num(100 * k[-1]['zisk'], 1).replace('-', '−')} %" for k in network_ if estimate(k) <= 2_000)
    return NumbersTask((min(ends), max(ends)), ["nejkratší běh skončil u", "nejdelší běh skončil u"], tolerance=0,
                       parts=[f"<b>{fmt_number(min(ends))}</b> zákazníků.",
                              f"<b>{fmt_number(max(ends))}</b> zákazníků, tedy {round(max(ends) / min(ends))}× dál."],
                       hint="Přepněte pomůcku na neuronovou síť a projděte všechny běhy v nabídce „běh“.",
                       solution=f"Běhy skončily u {', '.join(fmt_number(n) for n in ends)} zákazníků. Krátké běhy narazily "
                                f"na falešné plato: zisk v posledním bodu vyšel {plateau}, tedy síť se na pár tisících "
                                "zákazníků „přestala zlepšovat“ jen náhodou. Jeden běh progresivního vzorkování proto "
                                "u nestabilního modelu nestačí. V praxi metodu pustíme víckrát na různých vzorcích "
                                "a vezmeme největší výsledek, nebo po zastavení natrénujeme pár modelů na čtyřnásobku "
                                "dat a ověříme, že už opravdu nejsou lepší.").show()


def task_ttest_why(sb=None):
    """Úloha 4.4.a: proč bisekce s t-testem skončila skoro u všech dat. Řešení pak zavede cíl 95 %."""
    kroky = sandbox_bisection(_sandbox(sb), "gradient boosting", "t-test", 10)   # stejný běh jako v pomůcce 3.4.B
    top = np.mean(kroky[0]["pr_auc"][0])
    differences = [top - np.mean(k["pr_auc"]) for k in kroky[1:] if not k["dost_dobry"]]
    od, do = min(differences), max(differences)
    prvni = kroky[1]
    p_text = np.format_float_positional(prvni["p"], precision=2, fractional=False).replace(".", ",")
    options_ = ["Model se nasytil až na velkých vzorcích, menší vzorky jsou výrazně horší.",
                "Měření je tak přesné, že t-test prokáže i prakticky zanedbatelný rozdíl.",
                "Deset opakování je málo, a t-test proto nemá dost síly rozdíl posoudit.",
                "Jednostranný t-test porovnává největší vzorek vždy sám se sebou."]
    return ChoiceTask(options_[1], options_,
                      feedback={options_[2]: "Je to naopak. Slabý test by rozdíl nepoznal a za dost dobrý by uznal i malý "
                                             "vzorek, takže by bisekce skončila příliš vlevo, ne u maxima. Podívejte se, jak "
                                             "malé jsou p-hodnoty."},
                      hint=f"V tabulce pod grafem porovnejte průměrné PR-AUC středů s maximem {_num(top)}. Jak velké "
                           "jsou rozdíly a jak malé jsou p-hodnoty?",
                      solution=f"Středy označené jako horší mají PR-AUC jen o {_num(od, 4)} až {_num(do, 3)} nižší než "
                               f"maximum, a přesto vyšly p-hodnoty pod 0,05. Například střed {fmt_number(prvni['n'])} je horší "
                               f"o {_num(top - np.mean(prvni['pr_auc']), 3)} a p-hodnota vyšla {p_text}: kdyby byl stejně "
                               "dobrý jako maximum, takový rozdíl by náhoda skoro nikdy nevyrobila. Deset modelů na každé "
                               "velikosti kolísá tak málo, že t-test pozná i nepatrný rozdíl, který pro praxi nic neznamená. "
                               "Statisticky významný tedy neznamená důležitý, jen prokazatelně nenulový. Bisekce proto za "
                               "dost dobrý uzná jen vzorek, který se od všech dat skoro neliší, a ten leží skoro na konci."
                               "<br><br>Statistické kritérium je pro nás proto moc přísné. Rozumnější je říct předem, kolik "
                               "výkonu jsme ochotní obětovat za menší vzorek, tedy zvolit <b>cíl</b>. V praxi se hranice "
                               "volí podle toho, kolik nás stojí data a výpočet a kolik přinese lepší model, například podle "
                               "zisku z kampaně (kapitola 5). Tak postupuje i citovaná studie, která průměr modelů na středu "
                               "porovná s předem zvoleným cílem. My pro výuku zvolíme <b>95 % PR-AUC na všech datech</b>: střed je "
                               f"dost dobrý, když jeho průměrné PR-AUC dosáhne aspoň 0,95 × {_num(top)} = "
                               f"{_num(0.95 * top)}. Ztrátu 5 % PR-AUC tedy přijmeme výměnou za menší vzorek."
                               "<br><br>Pozor i na opačný případ: když t-test rozdíl neprokáže, ještě to neznamená, že je "
                               "střed stejně dobrý. Při malém počtu opakování může testu jen chybět síla.").show()


def task_bisection_target(sb=None, kappa=10):
    """Úloha 4.4.b: kde skončí bisekce s cílem 95 % (pomůcka 3.4.B) a kolik modelů natrénuje.
    Past: krok 0 trénuje ještě maximum a minimum."""
    sb = _sandbox(sb)
    kroky = sandbox_bisection(sb, "gradient boosting", "cíl", kappa)
    midpoints = len(kroky) - 1
    end_, modely = estimate(kroky), (midpoints + 2) * kappa
    ttest = estimate(sandbox_bisection(sb, "gradient boosting", "t-test", kappa))
    method = _method("v pomůcce 3.4.B přepněte „kdy je vzorek dost dobrý“ na cíl, nechte gradient boosting a "
                     f"κ = {kappa} a klikněte na „Do konce“. Pomůcka napíše, kde bisekce skončila a po kolika krocích. "
                     "Každý krok natrénoval κ modelů na jednom středu a krok 0 ještě κ modelů na maximu a κ na minimu.")
    return _MethodNumbersTask(
        (end_, modely), ["bisekce skončí u", "natrénuje modelů"],
        tolerance=0.5, feedback_tol=0.5, decimals=(0, 0), method=method,
        field_feedback=[[(ttest, "To je výsledek s t-testem. Přepněte v pomůcce „kdy je vzorek dost dobrý“ na cíl.")],
                        [(midpoints * kappa, "Zapomněli jste na krok 0. Než bisekce začne půlit, natrénuje modely na "
                                          "největším a nejmenším vzorku."),
                         ((midpoints + 1) * kappa, "V kroku 0 se trénuje největší i nejmenší vzorek, tedy dvě velikosti."),
                         (midpoints, f"To je počet kroků. Na každé velikosti se trénuje κ = {kappa} modelů."),
                         (midpoints + 2, f"To je počet velikostí vzorku. Na každé se trénuje κ = {kappa} modelů.")]],
        parts=[f"Bisekce skončí u <b>{fmt_number(end_)}</b> zákazníků po {midpoints} krocích.",
               f"({midpoints} středů + maximum + minimum) × {kappa} = <b>{modely}</b> modelů."],
        hint="Pomůcka ukáže kroky bisekce. Počet modelů spočítejte z počtu velikostí vzorku a κ.",
        solution=f"Bisekce s cílem tedy použije jen {fmt_percent(end_ / MAX_N, 1)} dat a stojí {modely} modelů. "
                 "Každý krok interval rozpůlí, a proto jí stačí tak málo kroků. Kolik by stála hustá learning curve, "
                 "která najde stejné místo, a jestli se bisekce trefila, porovnáme v další kapitole.").show()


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
    i, alone_ = stop_step(kroky, kriterium, tol)
    return kroky[:i + 1], alone_, max_n


def sandbox_bisection(sb, model, kriterium, kappa):
    for r in sb["bisekce"]:
        if r["model"] == model and r["kriterium"] == kriterium and r["kappa"] == kappa:
            return r["kroky"]
    raise KeyError(f"bisekce {model}, {kriterium}, κ = {kappa} v pískovišti není")


def _choices(sb, model, key_):
    return sorted({r[key_] for r in sb["progresivní"] if r["model"] == model})


class ProgressiveSamplingTool:
    """Pomůcka 3.4.C k progresivnímu vzorkování (kapitola 4.6): posuvníky nastavení, každé nastavení proběhlo doopravdy (soubor sandbox_runs.json)."""

    def __init__(self, sb=None, ref=None):
        self.sb, self.ref = _sandbox(sb), _ref(ref)

    def _html(self, model, n0, nasobek, okoli, kriterium, tol):
        kroky, alone_, max_n = sandbox_progressive(self.sb, model, n0, nasobek, okoli, kriterium, tol)
        fits = [lrls(step_models(k), k["n"]) for k in kroky]

        def draw(X, Y):
            out = ""
            for j, (k, f) in enumerate(zip(kroky, fits)):
                colour = "#1baf7a" if (j == len(kroky) - 1 and alone_) else "#e5484d"
                od, do = min(k["velikosti"]), max(k["velikosti"])
                ys = [f["intercept"] + f["sklon"] * n / 1000 for n in (od, do)]
                out += (f"<line x1='{X(od):.1f}' x2='{X(do):.1f}' y1='{Y(ys[0]):.1f}' y2='{Y(ys[1]):.1f}' "
                        f"stroke='{colour}' stroke-width='3'/>"
                        f"<circle cx='{X(k['n']):.1f}' cy='{Y(f['prumer']):.1f}' r='4' fill='{colour}'/>")
            return out
        stop = kroky[-1]["n"]
        modely, velikosti = trained_count(kroky)
        if alone_:
            sentence = f"Metoda se zastavila u <b>{fmt_number(stop)}</b> zákazníků."
        else:
            sentence = (f"Metoda se <b>nezastavila</b> a došla na konec dat ({fmt_number(stop)} zákazníků je poslední bod řady, "
                    f"další by přesáhl {fmt_number(max_n)}).")
        radky = "".join(
            f"<tr><td>{fmt_number(k['n'])}</td><td>{_num(f['prumer'])}</td>"
            f"<td>{_num(f['low'], 4).replace('-', '−')} až {_num(f['high'], 4).replace('-', '−')}</td>"
            f"<td>{_num(100 * f['zisk'], 1).replace('-', '−')} %</td>"
            f"<td style='color:{'#1b7f4c' if (j == len(kroky) - 1 and alone_) else '#c0392b'}'>"
            f"{'zastavit' if (j == len(kroky) - 1 and alone_) else 'pokračovat'}</td></tr>"
            for j, (k, f) in enumerate(zip(kroky, fits)))
        return (_svg_curve(self.ref, model, extra=draw, keys_=())
                + f"<div style='margin:6px 0'>{sentence} Natrénováno {modely} modelů na {velikosti} velikostech vzorku "
                  f"za {_num(run_time(kroky), 1)} s.</div>"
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
        criterion_box = w.Dropdown(style=s, options=[("zisk při zdvojnásobení pod hranicí", "zisk"),
                                            ("sklon může být 0 (statisticky)", "nula")], value=d["kriterium"],
                          description="kdy zastavit:")
        tol = w.Dropdown(style=s, options=TOL_OPTIONS, value=d["tol"], description="hranice zisku:")
        reset = w.Button(description="Výchozí nastavení")
        out = w.HTML()
        state_ = {"ticho": False}

        def options_(_=None):
            state_["ticho"] = True
            n0.options = [(fmt_number(v), v) for v in _choices(self.sb, model.value, "n0")]
            nasobek.options = [(str(v).replace(".", ","), v) for v in _choices(self.sb, model.value, "nasobek")]
            okoli.options = [(f"±{round((v - 1) * 100)} %", v) for v in _choices(self.sb, model.value, "okoli")]
            for c, v in ((n0, d["n0"]), (nasobek, d["nasobek"]), (okoli, d["okoli"])):
                c.value = v if v in [o[1] for o in c.options] else c.options[0][1]
            only_one = len(nasobek.options) == 1
            nasobek.disabled = okoli.disabled = only_one
            state_["ticho"] = False
            refresh()

        def refresh(_=None):
            if state_["ticho"]:
                return
            tol.disabled = criterion_box.value != "zisk"
            try:
                out.value = self._html(model.value, n0.value, nasobek.value, okoli.value, criterion_box.value, tol.value)
            except Exception as chyba:
                out.value = f"<pre style='color:#c0392b'>Chyba v pomůcce: {type(chyba).__name__}: {chyba}</pre>"

        def to_default(_=None):
            state_["ticho"] = True
            model.value, criterion_box.value, tol.value = d["model"], d["kriterium"], d["tol"]
            state_["ticho"] = False
            options_()
        model.observe(options_, names="value")
        for c in (n0, nasobek, okoli, criterion_box, tol):
            c.observe(refresh, names="value")
        reset.on_click(to_default)
        options_()
        display(w.VBox([w.HBox([model, n0]), w.HBox([nasobek, okoli]), w.HBox([criterion_box, tol]), reset, out]))
        return self


class BisectionTool:
    """Pomůcka 3.4.B k bisekci (kapitola 4.4): krok za krokem, každé nastavení (kritérium, κ) proběhlo doopravdy."""

    def __init__(self, sb=None, ref=None):
        self.sb, self.ref = _sandbox(sb), _ref(ref)

    def _html(self, model, kriterium, kappa, shown):
        kroky = sandbox_bisection(self.sb, model, kriterium, kappa)
        keys = reference_keys(self.ref, model)
        visible = kroky[:shown + 1]
        k = visible[-1]
        top = float(np.mean(kroky[0]["pr_auc"][0]))

        def draw(X, Y):
            out = (f"<rect x='{X(k['lo']):.1f}' width='{max(X(k['hi']) - X(k['lo']), 2):.1f}' y='15' height='220' "
                   f"fill='#2a78d6' opacity='0.12'/>")
            for j in visible[1:]:
                colour = "#1baf7a" if j["dost_dobry"] else "#e5484d"
                out += f"<circle cx='{X(j['n']):.1f}' cy='{Y(np.mean(j['pr_auc'])):.1f}' r='5' fill='{colour}'/>"
            out += f"<circle cx='{X(MAX_N):.1f}' cy='{Y(top):.1f}' r='5' fill='#2a78d6'/>"
            return out
        hotovo = shown >= len(kroky) - 1
        radky = "".join(
            f"<tr><td>{j['krok']}</td><td>{fmt_number(j['n'])}</td><td>{_num(np.mean(j['pr_auc']))}</td>"
            f"<td>{'' if j.get('p') is None else _num(j['p'])}</td>"
            f"<td>{'dost dobrý → horní mez' if j['dost_dobry'] else 'horší → dolní mez'}</td>"
            f"<td>{fmt_number(j['lo'])} až {fmt_number(j['hi'])}</td></tr>" for j in visible[1:])
        if hotovo:
            conclusion = (f"<div style='margin:6px 0'><b>Hotovo:</b> bisekce skončila u <b>{fmt_number(estimate(kroky))}</b> "
                     f"zákazníků po {len(kroky) - 1} krocích. Optimum z referenční křivky (95 % maxima): "
                     f"{fmt_number(keys['opt95'])}, odchylka {_deviation(estimate(kroky), keys['opt95'])}.</div>")
        else:
            conclusion = (f"<div style='margin:6px 0'>Krok {shown} z {len(kroky) - 1}. Na maximu (700 000 zákazníků) má model "
                     f"průměrné PR-AUC {_num(top)}. Modrá plocha je interval, ve kterém hledáme.</div>")
        return (_svg_curve(self.ref, model, extra=draw, keys_=("opt95",)) + conclusion
                + "<table style='font-size:12px'><tr><th>krok</th><th>střed n</th><th>průměrné PR-AUC</th><th>p-hodnota</th>"
                  f"<th>rozhodnutí</th><th>nový interval</th></tr>{radky}</table>")

    def show(self):
        import ipywidgets as w
        s = {"description_width": "initial"}
        model = w.Dropdown(style=s, options=LAB_MODELS, value=LAB_MODELS[0], description="model:")
        criterion_box = w.Dropdown(style=s, description="kdy je vzorek dost dobrý:")
        kappa = w.Dropdown(style=s, description="opakování κ:")
        next_button, end_, again = w.Button(description="Další krok"), w.Button(description="Do konce"), w.Button(description="Od začátku")
        reset = w.Button(description="Výchozí nastavení")
        out = w.HTML()
        state_ = {"krok": 0, "ticho": False}

        def refresh(_=None):
            if state_["ticho"] or kappa.value is None:
                return
            try:
                n_steps = len(sandbox_bisection(self.sb, model.value, criterion_box.value, kappa.value)) - 1
                state_["krok"] = min(state_["krok"], n_steps)
                out.value = self._html(model.value, criterion_box.value, kappa.value, state_["krok"])
            except Exception as chyba:
                out.value = f"<pre style='color:#c0392b'>Chyba v pomůcce: {type(chyba).__name__}: {chyba}</pre>"

        def from_start(_=None):
            state_["krok"] = 0
            refresh()

        def options_(_=None):
            state_["ticho"] = True
            criteria = sorted({r["kriterium"] for r in self.sb["bisekce"] if r["model"] == model.value}, key=lambda k: k != "t-test")
            criterion_box.options = [(_KRITERIA_BIS[k], k) for k in criteria]
            criterion_box.value = criteria[0]
            state_["ticho"] = False
            kappa_options()

        def kappa_options(_=None):
            if state_["ticho"]:
                return
            state_["ticho"] = True
            values_ = sorted(r["kappa"] for r in self.sb["bisekce"] if r["model"] == model.value and r["kriterium"] == criterion_box.value)
            kappa.options = [(str(v), v) for v in values_]
            kappa.value = 10 if 10 in values_ else values_[0]
            state_["ticho"] = False
            from_start()

        def krok(_):
            state_["krok"] += 1
            refresh()

        def run_to_end(_):
            state_["krok"] = 99
            refresh()

        def to_default(_=None):
            state_["ticho"] = True
            model.value = LAB_MODELS[0]
            state_["ticho"] = False
            options_()
        next_button.on_click(krok)
        end_.on_click(run_to_end)
        again.on_click(from_start)
        reset.on_click(to_default)
        model.observe(options_, names="value")
        criterion_box.observe(kappa_options, names="value")
        kappa.observe(from_start, names="value")
        options_()
        display(w.VBox([w.HBox([model, criterion_box]), kappa, w.HBox([next_button, end_, again, reset]), out]))
        return self


def show_progressive_sampling_tool(sb=None, ref=None):
    return ProgressiveSamplingTool(sb, ref).show()


def show_bisection_tool(sb=None, ref=None):
    return BisectionTool(sb, ref).show()


def task_network_start(sb=None, ref=None):
    sb = _sandbox(sb)
    kroky, _, _ = sandbox_progressive(sb, "neuronová síť", 200, 2, 1.25, "zisk")
    elsewhere = {n0: sandbox_progressive(sb, "neuronová síť", n0, 2, 1.25, "zisk")[0][-1]["n"] for n0 in (500, 1000, 2000)}
    return Task("number", kroky[-1]["n"], tolerance=0, near=0.5, relative=True, unit="zákazníků", label="zastaví se u:",
                hint="Přepněte model na neuronovou síť a začátek řady na 200, ostatní nastavení nechte výchozí.",
                solution=f"Metoda se zastaví hned v prvním bodu, u <b>{fmt_number(kroky[-1]['n'])}</b> zákazníků: zisk tam vyšel "
                         f"{_num(100 * kroky[-1]['zisk'], 1).replace('-', '−')} %, PR-AUC kolem bodu dokonce klesalo. "
                         "Šedá referenční křivka přitom v tom místě strmě stoupá. Síť se na malých vzorcích učí nevyrovnaně "
                         "a jeden nešťastný úsek stačí, aby metoda uvěřila, že je hotovo. Vyšší začátek past spolehlivě neodstraní: "
                         + ", ".join(
                             "se začátkem " + " a ".join(fmt_number(n0) for n0 in elsewhere if elsewhere[n0] == n)
                             + (" se síť zastaví u " if i == 0 else " u ") + fmt_number(n)
                             for i, n in enumerate(dict.fromkeys(elsewhere.values())))
                         + " zákazníků, a referenční křivka přitom roste ještě dál. U nestabilních modelů je proto potřeba "
                         "odhad ověřit pár modely na několikanásobku dat (shrnutí kapitoly 4.6).").show()


def task_factor_three(sb=None):
    """Kde se progresivní vzorkování zastaví s násobkem 3 (ostatní výchozí)."""
    a3, _, _ = sandbox_progressive(_sandbox(sb), "gradient boosting", 500, 3, 1.25, "zisk")
    a2, _, _ = sandbox_progressive(_sandbox(sb), "gradient boosting", 500, 2, 1.25, "zisk")
    series = lambda kroky: ", ".join(fmt_number(k["n"]) for k in kroky[:-1]) + " a " + fmt_number(kroky[-1]["n"])
    return GuidedTask([(*_exact(a3[-1]["n"]), "správně", ""),
                       (*_exact(a2[-1]["n"]), "blízko", "To je výsledek s násobkem 2. Přepněte v pomůcce násobek na 3."),
                       (*_exact(4500), "blízko", "V bodu 4 500 je zisk ještě nad 5 %, metoda pokračuje k dalšímu bodu řady.")],
                      unit="zákazníků", label="zastaví se u:",
                      hint="V pomůcce nechte výchozí nastavení a změňte jen násobek a na 3. Odpověď najdete pod grafem.",
                      solution=f"Metoda se zastaví u <b>{fmt_number(a3[-1]['n'])}</b> zákazníků, tedy "
                               + ("později" if a3[-1]["n"] > a2[-1]["n"] else "dřív")
                               + f" než s násobkem 2. S násobkem 2 prochází body {series(a2)}. V bodu "
                               f"{fmt_number(a2[-1]['n'])} je zisk poprvé pod 5 % ({_num(100 * a2[-1]['zisk'], 1)} %). "
                               f"S násobkem 3 prochází body {series(a3)}. V bodu {fmt_number(a3[-2]['n'])} je zisk ještě "
                               f"{_num(100 * a3[-2]['zisk'], 1)} %, takže metoda pokračuje, a další bod řady je až "
                               f"{fmt_number(a3[-1]['n'])}. Větší násobek znamená méně bodů řady, a tedy méně modelů, ale "
                               "metoda může místo, kde se data přestanou vyplácet, minout až o celý krok řady.").show()


# ===================================================================================================
# Verze 2: nové a upravené úlohy (student si postup projde sám, pojem přijde v řešení)
# ===================================================================================================

from helpers_tasks import (  # noqa: E402
    _CodeGuided, _MethodGuided, _MethodNumbersTask, _method, _near, _pre,
)

__all__ += [
    "task_stratified_rounding",
    "task_epv_two_sets",
    "task_lc_enough",
    "task_offer_pays",
    "task_test_profit_code",
]


def task_stratified_rounding(data, n_small=391, n=2_000):
    """Úloha 2.a: kolik odcházejících má stratifikovaný vzorek 2 000 zákazníků (past: podíl zaokrouhlený na 9 %)."""
    small = round(n_small * data.podil)
    answer = round(n * data.podil)
    rounded = round(n * 0.09)
    whole_ratio = small * (n // n_small)
    method = _method(f"stratifikovaný vzorek má stejný podíl odcházejících jako vzorek {n_small} zákazníků, tedy "
                     f"{small} ÷ {n_small}. Ten podíl nezaokrouhlujte, vynásobte jím {fmt_number(n)} a výsledek "
                     f"zaokrouhlete na celé zákazníky.")
    return _MethodGuided(
        [(*_near(answer, 0.5), "správně", ""),
         (*_near(rounded, 0.5), "blízko", f"Podíl jste zaokrouhlili na 9 %. Přesně je {small} ÷ {n_small} = "
                                          f"{fmt_percent(small / n_small, 2)} a u {fmt_number(n)} zákazníků se "
                                          f"rozdíl projeví."),
         (*_near(whole_ratio, 0.5), "blízko", f"{fmt_number(n)} ÷ {n_small} není celé číslo. Vzorek je o něco víc "
                                              f"než {n // n_small}× větší."),
         (*_near(100 * small / n_small, 0.05), "blízko", "To je podíl v procentech. Ptáme se na počet zákazníků."),
         (*_near(small, 0.5), "blízko", f"To je počet ve vzorku {n_small} zákazníků. Vzorek je teď větší.")],
        label="odcházejících ve vzorku 2 000:", decimals=0, method=method,
        hint="Ve stratifikovaném vzorku je podíl odcházejících stejný jako v celém datasetu.",
        solution=f"{small} ÷ {n_small} = {fmt_percent(small / n_small, 2)}, tedy {fmt_number(n)} × "
                 f"{_c(small / n_small, 4)} = {_c(n * small / n_small, 1)} odcházejících, "
                 f"zaokrouhleno <b>{answer}</b>. Stejně vyjde i s podílem celého datasetu "
                 f"({fmt_percent(data.podil, 2)}). Kdyby se podíl zaokrouhlil na 9 %, vyšlo by {rounded}: "
                 f"zaokrouhlení podílu se u většího vzorku projeví víc. Funkce <code>train_test_split()</code> "
                 f"zaokrouhluje stejně. Stratifikovaný vzorek jich má vždy tolik, náhodný vzorek stejné velikosti "
                 f"by jich mohl mít o desítky víc nebo méně.").show()


def task_epv_two_sets(n_features, churn_share, n_all=27, epv=200):
    """Úloha 4.2.a: odhad pro random forest s naší sadou a se všemi 27 atributy (výběr atributů šetří data)."""
    ours = epv * n_features / churn_share
    alls = epv * n_all / churn_share
    r = lambda x: int(round(x, -2))
    method = _method(f"nejdřív spočítejte potřebný počet odcházejících: {epv} × počet atributů. Pak ho vydělte "
                     f"podílem odcházejících {_c(churn_share, 4)}, protože odcházející jsou jen tato část všech "
                     f"zákazníků.")
    return _MethodNumbersTask(
        (r(ours), r(alls)), [f"s {n_features} atributy z notebooku 2", f"se všemi {n_all} atributy"],
        tolerance=150, feedback_tol=150, decimals=(0, 0), method=method,
        field_feedback=[[(epv * n_features, "To je počet odcházejících, které potřebujeme. Kolik zákazníků celkem "
                                            "to je, když odchází jen 8,95 %?"),
                         (epv * n_features * churn_share, "Násobili jste podílem odcházejících. Odcházejících je "
                                                          "menšina, celkový počet zákazníků musí být větší, tedy "
                                                          "dělit.")],
                        [(epv * n_all, "To je počet odcházejících, které potřebujeme. Kolik zákazníků celkem to je?"),
                         (epv * n_all * churn_share, "Násobili jste podílem odcházejících. Celkový počet zákazníků "
                                                     "musí být větší, tedy dělit.")]],
        parts=[f"{epv} × {n_features} = {fmt_number(epv * n_features)} odcházejících, tedy asi "
               f"<b>{fmt_number(r(ours))}</b> zákazníků.",
               f"{epv} × {n_all} = {fmt_number(epv * n_all)} odcházejících, tedy asi <b>{fmt_number(r(alls))}</b> "
               f"zákazníků."],
        hint=f"Pravidlo říká {epv} odcházejících na každý atribut.",
        solution=f"Výběr atributů v notebooku 2 tedy snížil potřebná data {_c(alls / ours, 1)}×. Stejný odhad platí "
                 f"pro neuronovou síť, která má podle studie stejné pravidlo. Jestli odhad sedí, ověříme v kapitole "
                 f"4.3.").show()


def task_lc_enough(lc, model="neuronová síť", hloubka="3 × 64", rule=17_900):
    """Úloha 4.3.a: od jaké velikosti vzorku dosáhne síť 3 × 64 aspoň 95 % nejlepšího PR-AUC sítě."""
    s = summarize_curves(lc)
    k = s[s["model"] == model]
    best = k["PR-AUC validace"].max()
    kk = k[k["hloubka"] == hloubka].sort_values("velikost")
    share = 100 * kk["PR-AUC validace"].to_numpy() / best
    sizes = kk["velikost"].to_numpy()
    answer = int(next(n for n, p in zip(sizes, share) if p >= 100 * OPTIMUM_SHARE))
    below = int(sizes[list(sizes).index(answer) - 1])
    share_below = share[list(sizes).index(answer) - 1]
    share_ans = share[list(sizes).index(answer)]
    nearest = int(next(n for n in sizes if n >= rule))
    share_near = share[list(sizes).index(nearest)]
    skeleton = '''curves = lc.groupby(["model", "hloubka", "velikost"])["PR-AUC validace"].mean().reset_index()
network = curves[curves["model"] == "neuronová síť"]
best = ___                                            # nejlepší PR-AUC sítě ze všech velikostí sítě
big = network[network["hloubka"] == "3 × 64"]
big[big["PR-AUC validace"] >= ___]["velikost"].min()   # nejmenší vzorek s aspoň 95 % nejlepšího'''
    full = '''curves = lc.groupby(["model", "hloubka", "velikost"])["PR-AUC validace"].mean().reset_index()
network = curves[curves["model"] == "neuronová síť"]
best = network["PR-AUC validace"].max()               # nejlepší PR-AUC sítě ze všech velikostí sítě
big = network[network["hloubka"] == "3 × 64"]
big[big["PR-AUC validace"] >= 0.95 * best]["velikost"].min()   # nejmenší vzorek s aspoň 95 % nejlepšího'''
    task = _CodeGuided(
        [(answer - 0.5, answer + 0.5, "správně", ""),
         (nearest - 0.5, nearest + 0.5, "blízko", f"Při {fmt_number(nearest)} zákaznících má síť jen "
                                                  f"{_c(share_near, 1)} % nejlepšího PR-AUC. Hranice je 95 %."),
         (rule - 0.5, rule + 0.5, "blízko", "To je odhad z pravidla. Ptáme se, co ukázala learning curve."),
         (max(sizes) - 0.5, max(sizes) + 0.5, "blízko", "To je největší vzorek. Hledáme nejmenší, který stačí.")],
        label="nejmenší dost velký vzorek:", decimals=0,
        hint="V pomůcce 3.4.A vyberte neuronovou síť 3 × 64 a posouvejte velikost vzorku, dokud dlaždice "
             "„z nejlepšího PR-AUC“ neukáže aspoň 95 %. Nebo to spočítejte kódem z tabulky <code>lc</code>: "
             "zkopírujte ho do nové buňky pod úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
        solution=f"Síť 3 × 64 potřebuje <b>{fmt_number(answer)}</b> zákazníků ({_c(share_ans, 1)} % nejlepšího "
                 f"PR-AUC), při {fmt_number(below)} zákaznících má jen {_c(share_below, 1)} %. Odhad z pravidla "
                 f"({fmt_number(rule)}) jí tedy nestačí. Pravidlo pochází z jiných (medicínských) dat a nebere ohled "
                 f"na to, jak silný signál naše atributy nesou a jak nestabilně se model učí. Hodí se jako hrubý "
                 f"odhad, kolik dat sehnat, ještě než začneme trénovat. Jak daleko je odhad od skutečnosti "
                 f"u ostatních modelů, ukáže tabulka pod úlohou.")
    task.full_code = full
    return task.show()


def task_offer_pays(cost=OFFER_COST, value=CUSTOMER_VALUE, success=CAMPAIGN_SUCCESS / 100, p=0.25):
    """Úloha 5.2.a: očekávaný zisk z nabídky zákazníkovi s rizikem p a pravděpodobnost, od které se vyplatí."""
    gain = p * success * value - cost
    threshold = cost / (success * value)
    method = _method(f"nabídka stojí {cost} Kč vždy. Vydělá jen tehdy, když by zákazník opravdu odešel "
                     f"(pravděpodobnost p) a nabídka zabere ({_c(100 * success, 0)} %), a pak přinese {fmt_number(value)} "
                     f"Kč. V průměru tedy přinese p × {_c(success, 1)} × {fmt_number(value)} Kč. Zisk je tenhle "
                     f"výnos minus cena. Vyplatí se, když je zisk kladný.")
    class _OfferTask(_MethodNumbersTask):
        def _is_correct(self, i, v):
            if i == 0:
                return abs(v - gain) <= 0.5
            # práh jde zadat jako pravděpodobnost (0,33), nebo v procentech (33,33)
            return abs(v - threshold) <= 0.005 or abs(v - 100 * threshold) <= 0.5

    return _OfferTask(
        (round(gain), round(threshold, 2)), [f"očekávaný zisk při p = {_c(p, 2)} (Kč)", "vyplatí se od p ="],
        tolerance=0.5, feedback_tol=0.5, decimals=(0, 2), method=method,
        field_feedback=[[(round(p * value - cost), "Zapomněli jste, že nabídka zabere jen u 30 % oslovených."),
                         (round(p * success * value), "To je jen výnos. Odečtěte ještě cenu nabídky."),
                         (round(-gain), "Obrácené znaménko. Zisk je výnos minus cena.")],
                        [((0.09, 0.11), "Takhle by to vyšlo, kdyby nabídka zabrala u každého osloveného. Zabere "
                                        "jen u 30 %."),
                         ((2.9, 3.1), "Dělili jste obráceně. Hledáme p, pro které p × 300 = 100."),
                         ((3.2, 3.4), "Pravděpodobnost 0,33 je 33 %, ne 3,3 %. Zadejte 0,33, nebo 33,33 %."),
                         ((0.24, 0.26), "Při p = 0,25 vyšel zisk záporný, takže práh musí být vyšší. Hledejte p, "
                                        "pro které je zisk přesně nula.")]],
        parts=[f"{_c(p, 2)} × {_c(success, 1)} × {fmt_number(value)} − {cost} = <b>{str(round(gain)).replace('-', '−')} Kč</b>. Takovému "
               f"zákazníkovi se nabídka v průměru nevyplatí.",
               f"p × {_c(success, 1)} × {fmt_number(value)} > {cost}, tedy p > {cost} ÷ {round(success * value)} "
               f"= <b>{_c(threshold, 2)}</b>."],
        hint="Kolik nabídka v průměru přinese, záleží na tom, jestli by zákazník opravdu odešel a jestli nabídka "
             "zabere.",
        solution="Právě jste spočítali <b>teoretický práh</b>: cena nabídky ÷ (úspěšnost × hodnota udrženého "
                 "zákazníka). O každém zákazníkovi se dá rozhodnout zvlášť, a nabídku proto dostane každý, jehož "
                 "pravděpodobnost odchodu práh přesáhne. Vzorec ale platí jen tehdy, když pravděpodobnostem modelu "
                 "můžeme věřit, tedy u kalibrovaného modelu: ze zákazníků s rizikem 0,33 musí opravdu odejít "
                 "zhruba třetina.").show()


def task_test_profit_code(model, data, threshold=0.33, cost=OFFER_COST, value=CUSTOMER_VALUE,
                          success=CAMPAIGN_SUCCESS / 100):
    """Úloha 5.2.b: zisk kampaně na testovacím vzorku při prahu zvoleném na validaci (kód)."""
    def profit(y, p, t):
        contacted = p >= t
        leaving = contacted & (np.asarray(y) == 1)
        return leaving.sum() * success * value - contacted.sum() * cost
    p_te = model.predict_proba(data.X_te)[:, 1]
    p_va = model.predict_proba(data.X_va)[:, 1]
    answer = profit(data.y_te, p_te, threshold)
    val = profit(data.y_va, p_va, threshold)
    test05 = profit(data.y_te, p_te, 0.5)
    leaving = (p_te >= threshold) & (np.asarray(data.y_te) == 1)
    no_success = leaving.sum() * value - (p_te >= threshold).sum() * cost
    skeleton = '''p_test = models["bez úprav"].predict_proba(___)[:, 1]   # pravděpodobnosti odchodu na testovacím vzorku
contacted = p_test >= 0.33
leaving = contacted & (data.y_te == 1)
profit = ___                                    # stejný vzorec jako u validačního vzorku výše
profit'''
    full = '''p_test = models["bez úprav"].predict_proba(data.X_te)[:, 1]   # pravděpodobnosti odchodu na testovacím vzorku
contacted = p_test >= 0.33
leaving = contacted & (data.y_te == 1)
profit = leaving.sum() * success * customer_value - contacted.sum() * offer_cost
profit'''
    ok = lambda x: (x - 0.005 * abs(x), x + 0.005 * abs(x))
    task = _CodeGuided(
        [(*ok(answer), "správně", ""),
         (*ok(val), "blízko", "To je zisk na validačním vzorku. Spočítejte ho s pravděpodobnostmi pro testovací "
                              "vzorek (<code>data.X_te</code>, <code>data.y_te</code>)."),
         (*ok(test05), "blízko", "To je zisk na testu při prahu 0,5. Použijte práh 0,33."),
         (*ok(no_success), "blízko", "Zapomněli jste na úspěšnost kampaně: udrží jen 30 % oslovených "
                                     "odcházejících.")],
        label="zisk na testovacím vzorku (Kč):", decimals=0,
        hint="Postup je stejný jako v buňce se zisky výše, jen místo validačního vzorku použijte testovací. "
             "Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
        solution=f"Při prahu 0,33 vydělá kampaň na testovacím vzorku <b>{fmt_number(round(answer))} Kč</b>, "
                 f"o {fmt_percent(1 - answer / val, 1)} méně, než sliboval validační vzorek "
                 f"({fmt_number(round(val))} Kč). Odhad z validace je mírně optimistický, protože jsme podle něj "
                 f"práh vybrali: ze všech prahů jsme vzali ten, kterému se na validačním vzorku dařilo nejlépe. "
                 f"Proti výchozímu prahu 0,5 ({fmt_number(round(test05))} Kč na testu) přinese ekonomicky zvolený "
                 f"práh asi o {fmt_percent(answer / test05 - 1, 0)} víc. Práh ale ladíme jen na validačním vzorku. "
                 f"Kdybychom ho ladili podle testu, přestal by test být nezávislou kontrolou.")
    task.full_code = full
    return task.show()
