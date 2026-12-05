"""Pomůcky k notebooku 04_explainability.ipynb (vysvětlitelnost modelu, SHAP).

Grafy hodnot SHAP, výběr ukázkových zákazníků a úlohy notebooku 4. Společné funkce jsou
v helpers_common.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from helpers_common import (
    MODEL_SETTINGS_FILE,
    NumbersTask,
    Task,
)

__all__ = [
    "load_model_settings",
    "plot_shap_summary",
    "pick_example_customers",
    "plot_shap_customer",
    "task_shap_top",
    "task_shapley_by_hand",
]


def load_model_settings(cesta=MODEL_SETTINGS_FILE):
    """Nastavení modelů z notebooku 3: {model: {"velikost": …, "hloubka": …}}.

    Starší soubor ve tvaru {model: velikost} se převede (hloubka = bez omezení).
    """
    nastaveni = json.loads(Path(cesta).read_text(encoding="utf-8"))
    return {m: v if isinstance(v, dict) else {"velikost": int(v), "hloubka": None} for m, v in nastaveni.items()}


def plot_shap_summary(shap_hodnoty, max_atributu=12):
    """SHAP summary plot (beeswarm): každá tečka je jeden zákazník."""
    import shap
    shap.plots.beeswarm(shap_hodnoty, max_display=max_atributu)


def pick_example_customers(model, data):
    """Několik zákazníků z testovacího vzorku, na kterých je vysvětlování zajímavé."""
    p = model.predict_proba(data.X_te)[:, 1]
    y = data.y_te
    poradi = np.argsort(p)
    vyber = {
        "vysoké riziko, odešel": int(poradi[-200]),
        "hraniční (≈ 50 %)": int(np.argmin(np.abs(p - 0.5))),
        "nízké riziko, zůstal": int(poradi[len(p) // 2]),
        "model se spletl: odešel, ale riziko nízké": int(np.where((y == 1) & (p < 0.1))[0][0]),
    }
    tabulka = pd.DataFrame([{"zákazník": k, "pravděpodobnost odchodu": round(float(p[i]), 3),
                             "skutečně odešel": bool(y[i])} for k, i in vyber.items()]).set_index("zákazník")
    return vyber, tabulka


def plot_shap_customer(shap_hodnoty, i, max_atributu=10):
    """SHAP waterfall: jak jednotlivé atributy posunuly předpověď jednoho zákazníka od průměru."""
    import shap
    shap.plots.waterfall(shap_hodnoty[i], max_display=max_atributu)


def task_shap_top(shap_values, i, features):
    hodnoty = pd.Series(np.asarray(shap_values.values)[i], index=features)
    odpoved = hodnoty.idxmax()
    sila = f"{hodnoty.max():+.2f}".replace(".", ",").replace("-", "−")
    return Task("choice", odpoved, options=list(features),
                hint="V grafu waterfall hledejte nejdelší červený pruh.",
                solution=f"Riziko nejvíc zvýšil atribut <b>{odpoved}</b> (SHAP hodnota {sila} v log-odds). V grafu "
                         "waterfall má nejdelší červený pruh. Ze SHAP hodnot ho najde i "
                         "<code>pd.Series(shap_customers.values[0], index=X_explain.columns).idxmax()</code>. "
                         "Takový atribut je dobrý první tip, na co se v retenční nabídce zaměřit. Vysvětlení ale "
                         "popisuje, podle čeho rozhoduje model, ne proč zákazník opravdu odešel.").show()


def task_shapley_by_hand():
    """Úkol: spočítat Shapleyho hodnoty dvou hráčů ručně (Adam 300 Kč sám, Bára 100 Kč sama, spolu 600 Kč)."""
    pomer = ("To je rozdělení výhry v poměru samostatných výher 3 : 1. Shapleyho hodnota ale průměruje přírůstky "
             "v obou pořadích.")
    return NumbersTask((400, 200), ["Adam (Kč)", "Bára (Kč)"], tolerance=0.5,
                       field_feedback=[[(300, "To je Adamův přírůstek jen v pořadí Adam, pak Bára (nebo jeho výhra, kdyby "
                                              "soutěžil sám). Zprůměrujte ho s pořadím Bára, pak Adam."),
                                        (500, "To je Adamův přírůstek jen v pořadí Bára, pak Adam. Zprůměrujte ho "
                                              "s pořadím Adam, pak Bára."),
                                        (450, pomer)],
                                       [(100, "To je Bářin přírůstek jen v pořadí Bára, pak Adam (nebo její výhra, kdyby "
                                              "soutěžila sama). Zprůměrujte ho s pořadím Adam, pak Bára."),
                                        (300, "To je Bářin přírůstek jen v pořadí Adam, pak Bára. Zprůměrujte ho "
                                              "s pořadím Bára, pak Adam."),
                                        (150, pomer)]],
                       parts=["V pořadí Adam, pak Bára přidá 300 Kč, v pořadí Bára, pak Adam 600 − 100 = 500 Kč. "
                              "Průměr (300 + 500) ÷ 2 = <b>400 Kč</b>.",
                              "V pořadí Adam, pak Bára přidá 600 − 300 = 300 Kč, v pořadí Bára, pak Adam 100 Kč. "
                              "Průměr (300 + 100) ÷ 2 = <b>200 Kč</b>."],
                       hint="V pořadí Adam, pak Bára přidá Adam 300 Kč (z 0 na 300). Kolik přidá Bára? A kolik "
                            "přidá každý v opačném pořadí?",
                       solution="Dohromady dostanou přesně celých 600 Kč. Spolupráce přinesla 200 Kč navíc (600 proti "
                                "300 + 100) a Shapleyho hodnota ji rozdělila rovným dílem. SHAP dělá totéž s atributy "
                                "zákazníka: místo výhry rozděluje rozdíl mezi předpovědí pro zákazníka a průměrnou "
                                "předpovědí modelu.").show()
