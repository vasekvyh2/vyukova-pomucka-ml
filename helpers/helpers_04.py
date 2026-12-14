"""Pomůcky k notebooku 04_explainability.ipynb (vysvětlitelnost modelu, SHAP).

Přesný výpočet Shapleyho hodnot pro jednoho zákazníka (přes všech 256 týmů atributů), pomůcky 4.3.A a 4.5.A
a úlohy notebooku 4. Společné funkce jsou v helpers_common.py.

Přesný výpočet dává stejné hodnoty jako knihovna shap s pozadím (shap.TreeExplainer(model, data=background)),
jen pomaleji: pro jednoho zákazníka s 8 atributy 256 × 100 předpovědí. Pomůcky a úlohy ho používají, aby
nezávisely na verzi knihovny shap a aby šlo ukázat i mezikroky (hodnoty týmů, přírůstky v pořadí).
"""
import itertools
import json
import math
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

from helpers_common import (
    CAMPAIGN_THRESHOLD,
    MODEL_SETTINGS_FILE,
    SEED,
    ChoiceTask,
    ChoicesTask,
    GuidedTask,
    NumbersTask,
    Task,
    _c,
    _number_from_text,
    fmt_number,
    fmt_percent,
)

__all__ = [
    "load_model_settings",
    "pick_example_customers",
    "shap_order_tool",
    "customer_builder",
    "task_shapley_null_player",
    "task_count_orders",
    "task_typical_customer",
    "task_first_increment",
    "task_attribute_before",
    "task_directions",
    "task_price_effect",
    "task_price_interaction",
    "task_drop_feature",
    "task_threshold_gap",
    "task_low_risk_red_bar",
    "task_offer_changes",
    "task_interaction_customer",
    "task_missed_flip",
    "task_campaign_reasons",
    "task_blind_spot",
    "task_blind_spot_data",
    "task_noise_check",
    "task_leak_check",
]

THRESHOLD_OFFER = round(CAMPAIGN_THRESHOLD, 2)   # práh kampaně: cena nabídky ÷ (úspěšnost × hodnota zákazníka) = 0,33
RED, BLUE = "#ff0051", "#008bfb"   # barvy knihovny shap: červená zvyšuje riziko, modrá snižuje
OK, NEAR, BAD = "#1b7f4c", "#b7791f", "#c0392b"


# ---------------------------------------------------------------------------------------------------
# Přesný výpočet Shapleyho hodnot
# ---------------------------------------------------------------------------------------------------

def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    return float(np.log(p / (1 - p)))


def _all_teams(n):
    """Všech 2^n týmů atributů jako pole True/False (řádek = tým, sloupec = atribut)."""
    return np.array(list(itertools.product([False, True], repeat=n)), dtype=bool)


def team_values(model, x, background):
    """Hodnota každého týmu atributů pro zákazníka x.

    Hodnota týmu = průměrná předpověď modelu (log-odds, decision_function) přes zákazníky pozadí, kterým
    atributy týmu nastavíme na hodnoty zákazníka x. Ostatní atributy zůstanou zákazníkům pozadí.
    Vrací (týmy, hodnoty); první tým je prázdný, poslední obsahuje všechny atributy.
    """
    columns = list(background.columns)
    n = len(columns)
    teams = _all_teams(n)
    bg = background.to_numpy(dtype=np.float64)
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    rows = np.where(teams[:, None, :], xv[None, None, :], bg[None, :, :]).reshape(-1, n)
    before_ = model.decision_function(pd.DataFrame(rows, columns=columns))
    return teams, before_.reshape(len(teams), len(bg)).mean(axis=1)


def shapley_from_values(teams, values):
    """Shapleyho hodnoty z hodnot týmů: vážený průměr přírůstků k!(n−k−1)!/n! přes týmy bez atributu."""
    n = teams.shape[1]
    index = {tuple(t): i for i, t in enumerate(teams)}
    sizes = teams.sum(axis=1)
    weights = [math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)]
    phi = np.zeros(n)
    for i in range(n):
        for j in np.where(~teams[:, i])[0]:
            with_i = teams[j].copy()
            with_i[i] = True
            phi[i] += weights[sizes[j]] * (values[index[tuple(with_i)]] - values[j])
    return phi


def exact_shap(model, x, background):
    """(SHAP hodnoty, průměrná předpověď pozadí E[f(X)], předpověď pro zákazníka f(x)), vše v log-odds."""
    teams, values = team_values(model, x, background)
    return shapley_from_values(teams, values), float(values[0]), float(values[-1])


class _Game:
    """Hodnoty všech týmů pro jednoho zákazníka, aby šlo rychle počítat přírůstky v libovolném pořadí."""

    def __init__(self, model, x, background):
        self.columns = list(background.columns)
        self.teams, self.values = team_values(model, x, background)
        self.index = {tuple(t): i for i, t in enumerate(self.teams)}
        self.phi = shapley_from_values(self.teams, self.values)

    def value(self, members):
        team = np.zeros(len(self.columns), dtype=bool)
        team[[self.columns.index(m) for m in members]] = True
        return float(self.values[self.index[tuple(team)]])

    def increments(self, order):
        """Přírůstky atributů v daném pořadí: [(atribut, přírůstek)]."""
        out, team = [], []
        for a in order:
            before = self.value(team)
            team = team + [a]
            out.append((a, self.value(team) - before))
        return out


class _Background:
    """Výpočet na pozadí: úloha si správnou odpověď počítá, zatímco student píše kód."""

    def __init__(self, fn):
        self.result, self.error = None, None
        threading.Thread(target=self._run, args=(fn,), daemon=True).start()

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as e:   # chybu ukážeme až ve widgetu úlohy
            self.error = e

    def ready(self):
        return self.result is not None or self.error is not None

    def get(self):
        if self.error is not None:
            raise self.error
        return self.result


# ---------------------------------------------------------------------------------------------------
# Nastavení a ukázkoví zákazníci
# ---------------------------------------------------------------------------------------------------

def load_model_settings(path_=MODEL_SETTINGS_FILE):
    """Nastavení modelů z notebooku 3: {model: {"velikost": …, "hloubka": …}}.

    Starší soubor ve tvaru {model: velikost} se převede (hloubka = bez omezení).
    """
    settings = json.loads(Path(path_).read_text(encoding="utf-8"))
    return {m: v if isinstance(v, dict) else {"velikost": int(v), "hloubka": None} for m, v in settings.items()}


CUSTOMER_KEYS = ["vysoké riziko, odešel", "nejistý (≈ 50 %)", "nízké riziko, zůstal",
                 "model se spletl: odešel, ale riziko nízké"]


def pick_example_customers(model, data):
    """Čtyři zákazníci z testovacího vzorku, na kterých je vysvětlování zajímavé.
    Vrací ({popis: pořadí zákazníka v data.X_te}, tabulku)."""
    p = model.predict_proba(data.X_te)[:, 1]
    y = data.y_te
    order = np.argsort(p)
    chosen = {
        CUSTOMER_KEYS[0]: int(order[-200]),
        CUSTOMER_KEYS[1]: int(np.argmin(np.abs(p - 0.5))),
        CUSTOMER_KEYS[2]: int(order[len(p) // 2]),
        CUSTOMER_KEYS[3]: int(np.where((y == 1) & (p < 0.1))[0][0]),
    }
    rows = []
    for k, i in chosen.items():
        row = {"zákazník": k, "pravděpodobnost odchodu": round(float(p[i]), 3), "skutečně odešel": bool(y[i])}
        row.update(data.X_te.iloc[i].to_dict())
        rows.append(row)
    table = pd.DataFrame(rows).set_index("zákazník")
    return chosen, table


def _value_text(attribute, v):
    """Hodnota atributu do popisku: celá čísla bez desetin, trend na dvě desetinná místa."""
    v = float(v)
    if attribute == "trend":
        return _c(v, 2)
    return fmt_number(int(round(v))) if abs(v - round(v)) < 1e-6 else _c(v, 2)


# ---------------------------------------------------------------------------------------------------
# Graf waterfall jako SVG (pomůcky 4.3.A a 4.5.A)
# ---------------------------------------------------------------------------------------------------

def _nice_ticks(lo, hi, count=7):
    step = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(step))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= step), default=10 * mag)
    start = math.ceil(lo / step) * step
    return [start + i * step for i in range(int((hi - start) / step) + 1)]


def _waterfall_svg(base, steps, title, final_label="f(x)", notes=None, threshold=None, width=780, right_col=120):
    """Waterfall jako v knihovně shap: dole začíná průměrná předpověď E[f(X)], každý krok ji posune
    (červeně nahoru, modře dolů) a nahoře skončí předpověď pro zákazníka.

    steps = [(popisek, posun)] v pořadí, v jakém se přičítají (první krok je dole).
    notes = texty do pravého sloupce u jednotlivých kroků (např. „původně +2,54“).
    threshold = práh v log-odds, nakreslí se svislou čarou."""
    notes = notes or [""] * len(steps)
    left, top, row_h = 270, 58, 27
    plot_w = width - left - right_col
    cum = [base]
    for _, d in steps:
        cum.append(cum[-1] + d)
    points = cum + ([threshold] if threshold is not None else [])
    lo, hi = min(points), max(points)
    pad = max(0.35, 0.08 * (hi - lo))
    lo, hi = lo - pad, hi + pad
    X = lambda v: left + (v - lo) / (hi - lo) * plot_w
    n = len(steps)
    height = top + n * row_h + 78
    final = cum[-1]
    s = [f"<svg width='{width}' height='{height}' style='font-family:sans-serif;font-size:12.5px;background:white'>",
         f"<text x='8' y='20' font-size='15' font-weight='bold'>{title}</text>",
         f"<text x='{X(final):.1f}' y='{top - 12}' text-anchor='middle' font-size='12.5'>"
         f"{final_label} = {_c(final, 2)} (pravděpodobnost {fmt_percent(_sigmoid(final), 1)})</text>",
         f"<line x1='{X(final):.1f}' x2='{X(final):.1f}' y1='{top - 6}' y2='{top + n * row_h}' stroke='#999' "
         f"stroke-dasharray='3,3'/>"]
    y_axis = top + n * row_h + 6
    for t in _nice_ticks(lo, hi):
        s.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{top - 4}' y2='{y_axis}' stroke='#f0f0f0'/>"
                 f"<text x='{X(t):.1f}' y='{y_axis + 14}' text-anchor='middle' fill='#555'>{_c(t, 1)}</text>"
                 f"<text x='{X(t):.1f}' y='{y_axis + 28}' text-anchor='middle' fill='#999' font-size='11'>"
                 f"{fmt_percent(_sigmoid(t), 1 if _sigmoid(t) < 0.995 else 2)}</text>")
    s.append(f"<text x='{left - 8}' y='{y_axis + 14}' text-anchor='end' fill='#555'>log-odds</text>"
             f"<text x='{left - 8}' y='{y_axis + 28}' text-anchor='end' fill='#999' font-size='11'>"
             f"pravděpodobnost</text>")
    if threshold is not None:
        s.append(f"<line x1='{X(threshold):.1f}' x2='{X(threshold):.1f}' y1='{top - 4}' y2='{y_axis}' "
                 f"stroke='#e67e22' stroke-width='2'/>"
                 f"<text x='{X(threshold) + 4:.1f}' y='{y_axis - 4}' fill='#e67e22' font-size='11.5'>"
                 f"práh {_c(_sigmoid(threshold), 2)}</text>")
    for k, ((label, d), note) in enumerate(zip(steps, notes)):
        y = top + (n - 1 - k) * row_h        # první krok dole
        a, b = cum[k], cum[k + 1]
        x0, x1 = X(min(a, b)), X(max(a, b))
        color = RED if d >= 0 else BLUE
        w_bar = max(x1 - x0, 1.5)
        s.append(f"<text x='{left - 8}' y='{y + 17}' text-anchor='end'>{label}</text>"
                 f"<rect x='{x0:.1f}' y='{y + 4}' width='{w_bar:.1f}' height='{row_h - 8}' fill='{color}' rx='2'/>")
        text = ("+" if d >= 0 else "") + _c(d, 2)
        inside = w_bar > 46
        tx = (x0 + x1) / 2 if inside else (x1 + 4 if d >= 0 else x0 - 4)
        anchor = "middle" if inside else ("start" if d >= 0 else "end")
        s.append(f"<text x='{tx:.1f}' y='{y + 17}' text-anchor='{anchor}' fill='{'white' if inside else color}' "
                 f"font-weight='bold'>{text}</text>")
        if k + 1 < n:   # spojnice ke kroku nad ním
            s.append(f"<line x1='{X(b):.1f}' x2='{X(b):.1f}' y1='{y + 4}' y2='{y - 4}' stroke='#bbb'/>")
        if note:
            s.append(f"<text x='{width - right_col + 8}' y='{y + 17}' fill='#888' font-size='11.5'>{note}</text>")
    s.append(f"<text x='{X(base):.1f}' y='{height - 8}' text-anchor='middle' font-size='12.5'>"
             f"E[f(X)] = {_c(base, 3)} (pravděpodobnost {fmt_percent(_sigmoid(base), 1)})</text>"
             f"<line x1='{X(base):.1f}' x2='{X(base):.1f}' y1='{top + n * row_h - 4}' y2='{y_axis}' stroke='#999' "
             f"stroke-dasharray='3,3'/></svg>")
    return "".join(s)


def _table_html(header, rows, align=None):
    align = align or ["left"] + ["right"] * (len(header) - 1)
    th = "".join(f"<th style='text-align:{a};padding:3px 10px;border-bottom:1px solid #ccc'>{h}</th>"
                 for h, a in zip(header, align))
    body = "".join("<tr>" + "".join(f"<td style='text-align:{a};padding:2px 10px'>{v}</td>" for v, a in zip(r, align))
                   + "</tr>" for r in rows)
    return f"<table style='border-collapse:collapse;font-size:13px'><tr>{th}</tr>{body}</table>"


def _signed(v, d=2):
    return ("+" if v >= 0.5 * 10 ** -d else "") + _c(v, d)


# ---------------------------------------------------------------------------------------------------
# Pomůcka 4.3.A: SHAP krok za krokem
# ---------------------------------------------------------------------------------------------------

def shap_order_tool(model, data, customers, background):
    """Pomůcka 4.3.A: student skládá pořadí, ve kterém atributy přicházejí do týmu, a sleduje přírůstky.

    Pro zvoleného zákazníka se jednou spočítají hodnoty všech 256 týmů (256 × 100 předpovědí modelu).
    Každé dokončené pořadí se přidá do průměru přírůstků; tlačítko Všechna pořadí ukáže přesný průměr
    přes všech 40 320 pořadí, tedy SHAP hodnoty."""
    import ipywidgets as w
    columns = list(background.columns)
    games = {}
    state = {"order": [], "history": {a: [] for a in columns}, "exact": False}

    def game():
        key = pick.value
        if key not in games:
            games[key] = _Game(model, data.X_te.iloc[customers[key]].to_numpy(), background)
        return games[key]

    pick = w.Dropdown(options=list(customers), value=list(customers)[0], description="zákazník:",
                      style={"description_width": "initial"}, layout=w.Layout(width="440px"))
    attr_buttons = {a: w.Button(description=a, layout=w.Layout(width="190px")) for a in columns}
    b_random = w.Button(description="Náhodné pořadí", button_style="info")
    b_hundred = w.Button(description="100 náhodných pořadí", button_style="info")
    b_all = w.Button(description="Všechna pořadí", button_style="warning")
    b_reset = w.Button(description="Začít znovu")
    chart, table, info = w.HTML(""), w.HTML(""), w.HTML("")
    rng = np.random.RandomState(SEED)

    def customer_label(a, x):
        return f"{a} = {_value_text(a, x[columns.index(a)])}"

    def redraw():
        g = game()
        x = data.X_te.iloc[customers[pick.value]].to_numpy()
        order = state["order"]
        inc = g.increments(order)
        title = ("Přírůstky v pořadí, které jste složili" if order else
                 "Prázdná skupina: zatím žádný atribut zákazníka, jen průměr pozadí")
        missing = [a for a in columns if a not in order]
        steps = [(customer_label(a, x), d) for a, d in inc]
        notes = [""] * len(steps)
        final_label = "všechny atributy, f(x)" if not missing else "hodnota skupiny"
        chart.value = _waterfall_svg(g.values[0], steps, title, final_label=final_label, notes=notes)
        for a, b in attr_buttons.items():
            b.disabled = a in order
            b.button_style = "success" if a in order else ""
        rows = []
        for a in columns:
            now = dict(inc).get(a)
            hist = state["history"][a]
            row = [a, _value_text(a, x[columns.index(a)]), _signed(now) if now is not None else "",
                   _signed(np.mean(hist)) if hist else ""]
            if state["exact"]:
                row.append(f"<b>{_signed(g.phi[columns.index(a)])}</b>")
            rows.append(row)
        n_done = len(state["history"][columns[0]])
        header = ["atribut", "hodnota zákazníka", "přírůstek v tomto pořadí",
                  f"průměr z {fmt_number(n_done)} pořadí" if n_done else "průměr z dokončených pořadí"]
        if state["exact"]:
            header.append("průměr ze všech 40 320 pořadí")
        table.value = _table_html(header, rows)
        if missing:
            info.value = (f"<span style='color:#555'>Hodnota skupiny teď: {_c(g.value(order), 2)}. Klikněte na další "
                          f"atribut, zbývá jich {len(missing)}.</span>")
        else:
            info.value = (f"<span style='color:#555'>Pořadí je hotové. Přírůstky se sečetly na "
                          f"{_c(g.values[-1] - g.values[0], 2)}, tedy na rozdíl f(x) − E[f(X)].</span>")

    def finish_order():
        for a, d in game().increments(state["order"]):
            state["history"][a].append(d)

    def add(a):
        def click(_):
            if a in state["order"]:
                return
            state["order"].append(a)
            if len(state["order"]) == len(columns):
                finish_order()
            redraw()
        return click

    def random_order(_=None, redraw_after=True):
        state["order"] = [str(a) for a in rng.permutation(columns)]
        finish_order()
        if redraw_after:
            redraw()

    def hundred(_):
        for _i in range(100):
            random_order(redraw_after=False)
        redraw()

    def show_all(_):
        state["exact"] = True
        redraw()

    def reset(_=None):
        state["order"] = []
        state["history"] = {a: [] for a in columns}
        state["exact"] = False
        redraw()

    for a, b in attr_buttons.items():
        b.on_click(add(a))
    b_random.on_click(random_order)
    b_hundred.on_click(hundred)
    b_all.on_click(show_all)
    b_reset.on_click(reset)
    pick.observe(lambda ch: reset(), names="value")
    redraw()
    grid = w.GridBox(list(attr_buttons.values()), layout=w.Layout(grid_template_columns="repeat(4, 195px)",
                                                                  grid_gap="4px"))
    display(w.VBox([pick, w.HTML("<b>Pořadí, ve kterém atributy přicházejí do skupiny</b> (klikejte postupně):"),
                    grid, w.HBox([b_random, b_hundred, b_all, b_reset]), info, chart, table]))


# ---------------------------------------------------------------------------------------------------
# Pomůcka 4.5.A: Vymyslete si zákazníka
# ---------------------------------------------------------------------------------------------------

def customer_builder(model, data, customers, background, X_train):
    """Pomůcka 4.5.A: student mění hodnoty atributů zákazníka a sleduje, jak se změní waterfall,
    pravděpodobnost odchodu a rozhodnutí kampaně při prahu 0,33. Hodnoty SHAP se počítají přesně."""
    import ipywidgets as w
    columns = list(background.columns)
    threshold = _logit(THRESHOLD_OFFER)

    def common_values(a, min_share=0.005):
        share = X_train[a].round(2).value_counts(normalize=True)
        return sorted(float(v) for v in share[share >= min_share].index)

    controls = {}
    for a in columns:
        lo, hi = float(X_train[a].min()), float(X_train[a].max())
        if a == "auto_renew":
            controls[a] = w.ToggleButtons(options=[("0 = vypnuté", 0.0), ("1 = zapnuté", 1.0)], value=0.0)
        elif a in ("monthly_price", "last_plan_days"):
            vals = common_values(a, 0.005 if a == "monthly_price" else 0.0008)
            controls[a] = w.Dropdown(options=[(_value_text(a, v), v) for v in vals], value=vals[0],
                                     layout=w.Layout(width="140px"))
        elif a == "trend":
            lo, hi = (float(v) for v in X_train[a].quantile([0.01, 0.99]))
            controls[a] = w.FloatSlider(min=round(lo, 2), max=round(hi, 2), step=0.01, value=0.0,
                                        continuous_update=False, readout_format=".2f")
        else:
            controls[a] = w.IntSlider(min=int(lo), max=int(hi), step=1, value=int(lo), continuous_update=False)

    pick = w.Dropdown(options=list(customers), value=list(customers)[1], description="výchozí zákazník:",
                      style={"description_width": "initial"}, layout=w.Layout(width="460px"))
    b_reset = w.Button(description="Vrátit výchozí hodnoty")
    chart, verdict = w.HTML(""), w.HTML("")
    state = {"start": None, "start_phi": None, "start_p": None, "busy": False}

    def set_value(a, v):
        c = controls[a]
        if isinstance(c, w.Dropdown):
            values = [o[1] for o in c.options]
            if v not in values:   # neobvyklá hodnota výchozího zákazníka: přidáme ji do seznamu
                c.options = sorted(list(c.options) + [(_value_text(a, v), v)], key=lambda o: o[1])
            c.value = v
        elif isinstance(c, w.ToggleButtons):
            c.value = float(v)
        elif isinstance(c, w.IntSlider):
            c.value = int(round(min(max(v, c.min), c.max)))
        else:
            c.value = float(min(max(v, c.min), c.max))

    def current():
        return np.array([float(controls[a].value) for a in columns])

    def redraw(*_):
        if state["busy"]:
            return
        x = current()
        phi, base, f = exact_shap(model, x, background)
        order = np.argsort(np.abs(state["start_phi"]))   # nejmenší dole, pořadí řádků podle výchozího zákazníka
        steps = [(f"{columns[i]} = {_value_text(columns[i], x[i])}", phi[i]) for i in order]
        notes = []
        for i in order:
            changed = abs(x[i] - state["start"][i]) > 1e-9
            notes.append(("<tspan fill='#c0392b'>změněno, </tspan>" if changed else "")
                         + f"původně {_signed(state['start_phi'][i])}")
        chart.value = _waterfall_svg(base, steps, "Waterfall vymyšleného zákazníka", notes=notes,
                                     threshold=threshold, width=900, right_col=190)
        p = float(_sigmoid(f))
        offer = p >= THRESHOLD_OFFER
        verdict.value = (f"<div style='font-size:15px;margin:6px 0'>Pravděpodobnost odchodu "
                         f"<b>{fmt_percent(p, 1)}</b> (výchozí zákazník {fmt_percent(state['start_p'], 1)}). "
                         f"Při prahu {_c(THRESHOLD_OFFER, 2)} zákazník <b style='color:{OK if offer else BAD}'>"
                         f"{'dostane nabídku' if offer else 'nabídku nedostane'}</b>.</div>")

    def load(*_):
        state["busy"] = True
        x = data.X_te.iloc[customers[pick.value]].to_numpy().astype(float)
        for a, v in zip(columns, x):
            set_value(a, float(v))
        state["start"] = current()
        state["start_phi"], _, f0 = exact_shap(model, state["start"], background)
        state["start_p"] = float(_sigmoid(f0))
        state["busy"] = False
        redraw()

    for c in controls.values():
        c.observe(redraw, names="value")
    pick.observe(load, names="value")
    b_reset.on_click(load)
    load()
    labels = [w.HTML(f"<code>{a}</code>") for a in columns]
    grid = w.GridBox([x for pair in zip(labels, controls.values()) for x in pair],
                     layout=w.Layout(grid_template_columns="max-content max-content max-content max-content",
                                     grid_gap="6px 14px", align_items="center"))
    display(w.VBox([w.HBox([pick, b_reset]), grid, verdict, chart]))


# ---------------------------------------------------------------------------------------------------
# Úlohy: pomocné třídy
# ---------------------------------------------------------------------------------------------------

def _pattern(decimal_places):
    from helpers_common import _number_pattern
    return _number_pattern(decimal_places)


def _pre(text):
    from helpers_common import code_block   # import až tady: autoreload pak nové jméno vždy najde
    return code_block(text)


class _CodeMixin:
    """Úloha, ke které student píše kód: po dvou nesprávných pokusech dostane hotový kód (ne odpověď)."""
    full_code = ""
    code_intro = ("Tady je hotový kód. Zkopírujte ho do nové buňky pod úlohou, spusťte ho a odpověď vyčtěte "
                  "z výstupu.")

    def _message(self, verdict):
        if verdict == "špatně":
            self.wrong += 1
            extra = getattr(self, "_zprava", "")
            extra = f"<div style='margin-top:4px'>{extra}</div>" if extra else ""
            if self.wrong >= 2:
                return f"<b style='color:{BAD}'>Zatím ne.</b>{extra} {self.code_intro}" + _pre(self.full_code)
            return f"<b style='color:{BAD}'>Zatím ne, zkuste to znovu.</b>{extra}"
        return super()._message(verdict)


class _CodeNumbers(_CodeMixin, NumbersTask):
    pass


class _CodeGuided(_CodeMixin, GuidedTask):
    pass


class _CodeChoice(_CodeMixin, ChoiceTask):
    pass


class _CodeChoices(_CodeMixin, ChoicesTask):
    pass


def _near(x, tol):
    return (x - tol, x + tol)


def _pct(v, d=1):
    return fmt_percent(v, d)


# ---------------------------------------------------------------------------------------------------
# Kapitola 2: Jak spravedlivě rozdělit výhru
# ---------------------------------------------------------------------------------------------------

_SHAPLEY_DEF = ("Právě jste spočítali <b>Shapleyho hodnotu</b> (Shapley, 1953): podíl každého hráče je jeho "
                "<b>průměrný přírůstek přes všechna pořadí</b>, ve kterých mohou hráči přicházet. ")


_THREE_PLAYERS_METHOD = (
    "<div style='margin-top:6px'>Spočítejte to po situacích. U každého hráče záleží jen na tom, kdo už je v týmu "
    "před ním, a každá situace nastane v jiném počtu ze šesti pořadí. Když je Adam první, můžou po něm Bára "
    "a Cyril přijít dvěma způsoby, a když je poslední, mohli před ním přijít taky dvěma způsoby. Proto se tyto "
    "dvě situace počítají dvakrát.</div>"
    "<table style='border-collapse:collapse;margin:6px 0;font-size:13px'><tr><th style='text-align:left;padding:3px 10px;border-bottom:1px solid #ccc'>kdo je před Adamem</th><th style='text-align:right;padding:3px 10px;border-bottom:1px solid #ccc'>v kolika pořadích</th><th style='text-align:left;padding:3px 10px;border-bottom:1px solid #ccc'>která pořadí to jsou</th></tr><tr><td style='text-align:left;padding:3px 10px'>nikdo</td><td style='text-align:right;padding:3px 10px'>2</td><td style='text-align:left;padding:3px 10px'><b>Adam</b>, Bára, Cyril<br><b>Adam</b>, Cyril, Bára</td></tr><tr><td style='text-align:left;padding:3px 10px'>jen Bára</td><td style='text-align:right;padding:3px 10px'>1</td><td style='text-align:left;padding:3px 10px'>Bára, <b>Adam</b>, Cyril</td></tr><tr><td style='text-align:left;padding:3px 10px'>jen Cyril</td><td style='text-align:right;padding:3px 10px'>1</td><td style='text-align:left;padding:3px 10px'>Cyril, <b>Adam</b>, Bára</td></tr><tr><td style='text-align:left;padding:3px 10px'>Bára i Cyril</td><td style='text-align:right;padding:3px 10px'>2</td><td style='text-align:left;padding:3px 10px'>Bára, Cyril, <b>Adam</b><br>Cyril, Bára, <b>Adam</b></td></tr></table>"
    "<div>Podíl Adama (značíme <i>φ</i><sub>Adam</sub>) je tedy</div>"
    "<div style=\"margin:8px 0 8px 14px;display:flex;align-items:center;gap:8px;"
    "font-family:'Times New Roman',serif;font-size:17px\">"
    "<span><i>φ</i><sub>Adam</sub> =</span>"
    "<span style='display:inline-flex;flex-direction:column;align-items:center'>"
    "<span style='padding:0 4px 3px'>2 · <i>p</i><sub>nikdo</sub> + 1 · <i>p</i><sub>Bára</sub> + 1 · "
    "<i>p</i><sub>Cyril</sub> + 2 · <i>p</i><sub>Bára, Cyril</sub></span>"
    "<span style='border-top:1px solid currentColor;width:100%;text-align:center;padding-top:3px'>6</span>"
    "</span></div>"
    "<div>kde <i>p</i> je přírůstek Adama a dolní index říká, kdo už je v týmu před ním. Přírůstek je výhra týmu "
    "s Adamem minus výhra týmu, který byl v týmu před ním. U Báry a Cyrila je to stejné, jen si v tabulce "
    "prohodíte jména. Dosaďte čísla z tabulky výher a zkuste to znovu.</div>")


class _MethodMultiMixin:
    """Úloha s několika políčky, která po dvou nesprávných pokusech místo výsledku ukáže postup (`method`).
    Stejná typická chyba zadaná podruhé se už počítá jako nesprávný pokus (pobídku student viděl)."""

    method = ""

    def __init__(self, *args, method="", **kw):
        super().__init__(*args, **kw)
        self._seen_hints = set()
        if method:
            self.method = method

    def _evaluate(self, value):
        verdict = super()._evaluate(value)
        if verdict == "pobídka":
            key = tuple(message_ for _, message_ in self._states)
            if key in self._seen_hints:
                verdict = "špatně"
            self._seen_hints.add(key)
        return verdict

    def _message(self, verdict):
        if verdict == "špatně":
            self.wrong += 1
            if self.wrong >= 2:
                return f"<b style='color:{BAD}'>Zatím ne.</b>" + self._bullets(False, False) + self.method
            return f"<b style='color:{BAD}'>Zatím ne, zkuste to znovu.</b>" + self._bullets(False, False)
        return super()._message(verdict)


class _MethodNumbersTask(_MethodMultiMixin, NumbersTask):
    pass


class _MethodChoicesTask(_MethodMultiMixin, ChoicesTask):
    pass


class _MethodSingleMixin:
    """Úloha s jednou odpovědí (výběr, číslo, množina), která po dvou nesprávných pokusech místo řešení ukáže
    postup (`method`). Stejná pobídka zadaná podruhé se počítá jako nesprávný pokus."""

    method = ""

    def __init__(self, *args, method="", **kw):
        super().__init__(*args, **kw)
        self._seen_hints = set()
        if method:
            self.method = method

    def _hint_text(self, verdict):
        if verdict == "pobídka" and hasattr(self, "feedback") and getattr(self, "_volba", None) in self.feedback:
            return self.feedback[self._volba]
        return getattr(self, "_zprava", "") or getattr(self, "_pobidka", "")

    def _message(self, verdict):
        repeated = False
        if verdict in ("pobídka", "blízko"):
            text = self._hint_text(verdict)
            key = (verdict, text)
            repeated = key in self._seen_hints
            self._seen_hints.add(key)
            if not repeated:
                return super()._message(verdict)
        if verdict == "špatně" or repeated:
            self.wrong += 1
            text = self._hint_text(verdict) if repeated else getattr(self, "_zprava", "")
            extra = f"<div style='margin-top:4px'>{text}</div>" if text else ""
            if self.wrong >= 2:
                return f"<b style='color:{BAD}'>Zatím ne.</b>{extra}" + self.method
            return f"<b style='color:{BAD}'>Zatím ne, zkuste to znovu.</b>{extra}"
        return super()._message(verdict)


class _MethodChoice(_MethodSingleMixin, ChoiceTask):
    pass


class _MethodGuided(_MethodSingleMixin, GuidedTask):
    pass


def _method(text):
    return f"<div style='margin-top:6px'><b>Jak na to:</b> {text}</div>"


def task_shapley_null_player():
    """Úloha 2.a [B]: tři hráči, Cyril nic nepřidá (A 300, B 100, C 0, AB 600, AC 300, BC 100, ABC 600).
    Po dvou nesprávných pokusech ukáže postup (situace a jejich váhy), výsledek ne."""
    return _MethodNumbersTask((400, 200, 0), ["Adam (Kč)", "Bára (Kč)", "Cyril (Kč)"], tolerance=0.5, decimals=(0, 0, 0),
                              method=_THREE_PLAYERS_METHOD,
                       field_feedback=[[(1300 / 3, "Jste na dobré cestě, jednotlivé přírůstky máte nejspíš správně. "
                                                   "Průměr ale počítejte přes všech šest pořadí, ve kterých do týmu "
                                                   "přijdou všichni tři hráči. Nevynechali jste pořadí, kde je před "
                                                   "Adamem jen Cyril? A situace, kdy před Adamem nikdo není nebo jsou "
                                                   "před ním Bára i Cyril, nastanou každá ve dvou pořadích. Pro "
                                                   "kontrolu: podíly všech tří se musí sečíst na 600 Kč."),
                                        (300, "To je Adamův přírůstek jen v pořadích, kde přijde před Bárou. Když "
                                              "přijde po ní, přidá víc."),
                                        (200, "Tolik by dostal každý při dělení výhry na třetiny. Spočítejte, co Adam "
                                              "v každém pořadí přidá.")],
                                       [(700 / 3, "Jste na dobré cestě, jednotlivé přírůstky máte nejspíš správně. "
                                                  "Průměr ale počítejte přes všech šest pořadí, ve kterých do týmu "
                                                  "přijdou všichni tři hráči. Nevynechali jste pořadí, kde je před "
                                                  "Bárou jen Cyril? A situace, kdy před Bárou nikdo není nebo jsou "
                                                  "před ní Adam i Cyril, nastanou každá ve dvou pořadích. Pro "
                                                  "kontrolu: podíly všech tří se musí sečíst na 600 Kč."),
                                        (100, "To je Bářin přírůstek jen v pořadích, kde přijde před Adamem.")],
                                       [(200, "Tolik by dostal každý při dělení výhry na třetiny. Kolik ale Cyril "
                                              "přidá, když přijde do jakéhokoli týmu?")]],
                       parts=["Před Adamem nikdo (2 pořadí): 300 Kč, jen Bára (1 pořadí): 600 − 100 = 500 Kč, jen "
                              "Cyril (1 pořadí): 300 − 0 = 300 Kč, Bára i Cyril (2 pořadí): 600 − 100 = 500 Kč. "
                              "Podíl (2 × 300 + 500 + 300 + 2 × 500) ÷ 6 = <b>400 Kč</b>.",
                              "Před Bárou nikdo (2 pořadí): 100 Kč, jen Adam (1 pořadí): 600 − 300 = 300 Kč, jen "
                              "Cyril (1 pořadí): 100 − 0 = 100 Kč, Adam i Cyril (2 pořadí): 600 − 300 = 300 Kč. "
                              "Podíl (2 × 100 + 300 + 100 + 2 × 300) ÷ 6 = <b>200 Kč</b>.",
                              "Cyril v žádné situaci nic nepřidá (Adam s Cyrilem vyhrají 300 Kč jako Adam sám), "
                              "takže jeho podíl je <b>0 Kč</b>."],
                       hint="Pořadí jsou tři hráči šesti způsoby. Začněte Cyrilem: o kolik se změní výhra "
                            "kteréhokoli týmu, když se k němu Cyril přidá?",
                       solution=_SHAPLEY_DEF + "Místo šesti pořadí jde počítat se situacemi, jen každá má svou "
                                "váhu, tedy kolik pořadí na ni připadá. Obecně, když je před hráčem skupina k hráčů "
                                "z celkových n, je váha k! × (n − k − 1)! ÷ n!. U tří hráčů vyjde 2 ÷ 6, když před "
                                "hráčem nikdo není nebo jsou před ním oba ostatní, a 1 ÷ 6, když je před ním jen "
                                "jeden. Všimněte si také dvou vlastností. Hráč, který nic nepřidá, dostane nulu. "
                                "A Adam s Bárou dostanou stejně jako bez Cyrila, takže zbytečný hráč nikomu nic "
                                "neubere. Podíly se navíc vždy sečtou na celou výhru (400 + 200 + 0 = 600 Kč). U "
                                "atributů to znamená, že atribut, který model nepoužívá, dostane SHAP hodnotu 0.").show()


def task_count_orders(n_features):
    """Úloha 2.b: kolik pořadí a kolik skupin má n atributů (8! = 40 320, 2^8 = 256)."""
    n = int(n_features)
    orders, teams = math.factorial(n), 2 ** n
    method = (f"<div style='margin-top:6px'><b>Pořadí:</b> na první místo může přijít kterýkoli z {n} atributů, "
              f"na druhé už jen jeden z {n - 1} zbylých, na třetí z {n - 2} a tak dál, až na poslední místo zbude "
              f"jediný atribut. Počet pořadí je proto součin {n} × {n - 1} × {n - 2} × … × 1. Takovému součinu se "
              f"říká faktoriál a značí se {n}! (v Pythonu <code>math.factorial({n})</code>).</div>"
              f"<div style='margin-top:6px'><b>Skupiny atributů:</b> u každého atributu jsou jen dvě možnosti, ve skupině buď "
              f"je, nebo není. Pro {n} atributů je to {' × '.join(['2'] * n)}, tedy 2<sup>{n}</sup> (v Pythonu "
              f"<code>2 ** {n}</code>). Počítá se i prázdná skupina a skupina všech {n} atributů.</div>"
              f"<div style='margin-top:6px'>Spočítejte obě čísla a zkuste to znovu.</div>")
    return _MethodNumbersTask((orders, teams), ["pořadí", "skupin atributů"], tolerance=0.5, feedback_tol=0.5,
                              decimals=(0, 0), method=method,
                       field_feedback=[[(n * n, f"To je {n} × {n}. První atribut ale vybíráme z {n}, druhý už jen "
                                                f"ze {n - 1} zbylých…"),
                                        (2 * n, "Počet pořadí roste mnohem rychleji než s dvojnásobkem počtu "
                                                "atributů."),
                                        (teams, "To je počet skupin atributů. Pořadí je mnohem víc, protože stejná "
                                                "skupina může vzniknout v různém pořadí."),
                                        (n, "Tolik je atributů. Pořadí je mnohem víc: už u tří atributů a, b, c "
                                            "jich je šest (abc, acb, bac, bca, cab, cba)."),
                                        (n * 2 * math.factorial(3), "Čtyři hráči mají 24 pořadí (4 × 6), to je správně. "
                                            "S každým dalším hráčem se ale počet pořadí nezdvojnásobí, vynásobí se. "
                                            "Pátý hráč se může v každém z 24 pořadí zařadit na pět různých míst, "
                                            "takže pořadí je 24 × 5 = 120. Šestý hráč má v každém z nich šest míst, "
                                            "a tak dál až k osmému."),
                                        (math.factorial(n - 1), "To jsou pořadí, ve kterých je jeden konkrétní atribut "
                                            "na prvním místě. Na první místo ale může přijít kterýkoli z "
                                            f"{n} atributů."),
                                        (n ** n, "Takhle by to vyšlo, kdyby se atributy v pořadí mohly opakovat. Vznikla "
                                            "by tak i pořadí jako a, a, b, c, … Každý atribut ale přijde do skupiny "
                                            "jen jednou, takže na každé další místo vybíráte už jen ze zbylých.")],
                                       [(orders, "To je počet pořadí. Skupina je jen množina atributů, na pořadí "
                                                 "v ní nezáleží."),
                                        (n * n, f"Každý atribut ve skupině buď je, nebo není. Kolik je to možností pro "
                                                f"{n} atributů?"),
                                        (teams - 1, "Počítejte i prázdnou skupinu bez jediného atributu."),
                                        (n, f"Tolik je atributů. Skupina ale může mít libovolný počet atributů, třeba "
                                            f"jen jeden, dva, všech {n}, nebo žádný."),
                                        (2 ** (n - 1), "To jsou skupiny bez jednoho konkrétního atributu, tedy ty, které "
                                            "mohou přijít před ním. Úloha se ptá na všechny skupiny, včetně "
                                            "těch, ve kterých ten atribut je.")]],
                       parts=[f"Pořadí je {n}! = {n} × {n - 1} × … × 1 = <b>{fmt_number(orders)}</b> "
                              f"(<code>math.factorial({n})</code>).",
                              f"Každý atribut ve skupině buď je, nebo není, skupin je tedy 2<sup>{n}</sup> = "
                              f"<b>{fmt_number(teams)}</b> včetně prázdné a úplné skupiny."],
                       hint="Zkuste to nejdřív pro tři atributy a, b, c. Pořadí jsou abc, acb, bac, bca, cab a cba, "
                            "tedy 6 = 3 × 2 × 1, protože první atribut vybíráte ze tří, druhý ze dvou zbylých a na "
                            "konci zbude jeden. Skupiny jsou {}, {a}, {b}, {c}, {a, b}, {a, c}, {b, c} a {a, b, c}, "
                            "tedy 8 = 2 × 2 × 2, protože každý atribut ve skupině buď je, nebo není. Stejně postupujte "
                            "pro 8 atributů. Pomůže <code>math.factorial()</code> a <code>2 ** n</code>.",
                       solution=f"Přírůstek atributu nezávisí na tom, v jakém pořadí přišli atributy před ním, ale "
                                f"jen na tom, kteří to byli. Průměr přes {fmt_number(orders)} pořadí jde proto "
                                f"spočítat jen z {fmt_number(teams)} hodnot skupin, každou s vahou podle počtu "
                                f"pořadí, ve kterých vznikne. Tak to počítá i funkce v souboru helpers_04.py. "
                                f"Každý další atribut ale počet skupin zdvojnásobí: se 30 atributy by jich byla "
                                f"miliarda. Knihovna shap proto u stromových modelů používá algoritmus TreeSHAP, "
                                f"který stejné hodnoty spočítá přímo z větví stromů (Lundberg et al., 2020).").show()


# ---------------------------------------------------------------------------------------------------
# Kapitola 3: Od hráčů k atributům
# ---------------------------------------------------------------------------------------------------

class _SwapHintMixin:
    """Pozná číslo, které je správné, ale v jiném políčku (odpovědi zapsané v jiném pořadí), a poradí,
    kam patří. Takovou odpověď hodnotí jako „Skoro“, ne jako nesprávný pokus."""

    def _evaluate(self, value):
        verdict = super()._evaluate(value)
        if verdict in ("chybí", "správně"):
            return verdict
        self._swapped = False
        for i, v in enumerate(value):
            if self._states[i][0] == "ok":
                continue
            other = next((j for j in range(len(self.labels)) if j != i and self._is_correct(j, v)), None)
            if other is not None:
                self._states[i] = ("skoro", f"Tohle číslo je správně, ale patří do políčka "
                                           f"„{self.labels[other]}“.")
                self._swapped = True
        kinds = {d for d, _ in self._states}
        return "špatně" if "vedle" in kinds else "pobídka"

    def _message(self, verdict):
        if verdict == "pobídka" and getattr(self, "_swapped", False):
            return ("<b style='color:#b7791f'>Skoro dobře, jen jste čísla trochu promíchali.</b>"
                    + self._bullets(False, False))
        return super()._message(verdict)


class _TypicalCustomerTask(_SwapHintMixin, _CodeNumbers):
    """Úloha 3.a: čtyři políčka, u pravděpodobností uzná desetinné číslo i procenta."""

    tolerances = (0.011, 0.0011, 0.0011, 0.011)
    probability_fields = (1, 2)

    def _is_correct(self, i, v):
        tol = self.tolerances[i]
        if abs(v - self.answer[i]) <= tol:
            return True
        return i in self.probability_fields and abs(v / 100 - self.answer[i]) <= tol


def task_typical_customer(model, customer, background):
    """Úloha 3.a: průměrný zákazník (průměrná předpověď pozadí) v log-odds a jako pravděpodobnost,
    pravděpodobnost našeho zákazníka a jeho rozdíl od průměrného zákazníka v log-odds."""
    empty = float(model.decision_function(background).mean())
    f = float(model.decision_function(customer)[0])
    p_empty, p_customer = float(_sigmoid(empty)), float(_sigmoid(f))
    mean_prob = float(model.predict_proba(background)[:, 1].mean())
    diff = f - empty
    around = lambda x, tol: (x - tol, x + tol)
    skeleton = '''empty_team = model.decision_function(___).mean()       # průměrný zákazník: průměrná předpověď pozadí
customer_prediction = model.decision_function(___)[0]   # náš zákazník (tabulka s jedním řádkem)
p_empty = 1 / (1 + np.exp(-empty_team))                # převod log-odds na pravděpodobnost
p_customer = ___
difference = ___
empty_team, p_empty, p_customer, difference'''
    full = '''empty_team = model.decision_function(background).mean()    # průměrný zákazník: průměrná předpověď pozadí
customer_prediction = model.decision_function(customer)[0]  # náš zákazník (tabulka s jedním řádkem)
p_empty = 1 / (1 + np.exp(-empty_team))                    # převod log-odds na pravděpodobnost
p_customer = 1 / (1 + np.exp(-customer_prediction))
difference = customer_prediction - empty_team
empty_team, p_empty, p_customer, difference'''
    churn_share = ("Takový je podíl odcházejících v datech. Ptáme se, jaké pravděpodobnosti odpovídá průměrná "
                   "předpověď v log-odds z prvního políčka.")
    mean_of_probs = ("To je průměr pravděpodobností zákazníků z pozadí. Převeďte na pravděpodobnost průměr log-odds "
                     "z prvního políčka.")
    task = _TypicalCustomerTask(
        (round(empty, 3), round(p_empty, 3), round(p_customer, 3), round(diff, 2)),
        ["průměrný zákazník (log-odds)", "průměrný zákazník (pravděpodobnost)", "náš zákazník (pravděpodobnost)",
         "náš zákazník minus průměrný (log-odds)"],
        field_feedback=[
            [(around(mean_prob, 0.006), "To je průměrná pravděpodobnost. Ptáme se na log-odds, ty vrací "
                                        "<code>decision_function()</code>."),
             (around(-empty, 0.02), "Obrácené znaménko. Průměrný zákazník má malé riziko, takže jeho log-odds jsou "
                                    "záporné.")],
            [(around(0.0895, 0.005), churn_share), (around(8.95, 0.5), churn_share),
             (around(mean_prob, 0.003), mean_of_probs), (around(100 * mean_prob, 0.3), mean_of_probs),
             (around(empty, 0.02), "To jsou pořád log-odds. Převeďte je na pravděpodobnost vzorcem z textu.")],
            [(around(f, 0.02), "To jsou log-odds našeho zákazníka. Převeďte je na pravděpodobnost.")],
            [(around(f, 0.02), "To je předpověď našeho zákazníka. Ptáme se, o kolik se liší od průměrného zákazníka."),
             (around(-diff, 0.02), "Obrácené znaménko. Odečtěte průměrného zákazníka od našeho, ne naopak."),
             (around(p_customer, 0.006), "To je pravděpodobnost našeho zákazníka. Tady se ptáme na rozdíl "
                                         "v log-odds, tedy log-odds našeho zákazníka minus log-odds průměrného."),
             (around(p_customer - p_empty, 0.02), "To je rozdíl pravděpodobností. Rozdíl počítejte v log-odds, "
                                                  "protože jen ty se dají sčítat.")]],
        parts=[f"Průměrná předpověď sta zákazníků z pozadí je <b>{_c(empty, 3)}</b>.",
               f"To odpovídá pravděpodobnosti <b>{_c(p_empty, 3)}</b>, tedy {_pct(p_empty)}.",
               f"Náš zákazník má log-odds {_c(f, 2)}, tedy pravděpodobnost <b>{_c(p_customer, 3)}</b> "
               f"({_pct(p_customer)}).",
               f"Od průměrného zákazníka se liší o {_c(f, 2)} − ({_c(empty, 3)}) = <b>{_c(diff, 2)}</b>."],
        hint="Všechno potřebné je v textu nad úlohou: <code>model.decision_function()</code> vrátí log-odds "
             "každého řádku tabulky a <code>.mean()</code> je zprůměruje. Zkopírujte kód do nové buňky pod "
             "úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
        solution=f"Proč má průměrný zákazník jen {_pct(p_empty)}, když odchází 8,95 % zákazníků? Protože jsme "
                 f"zprůměrovali log-odds, ne procenta. Je to vidět na třech zákaznících s log-odds −4,1, −3,5 "
                 f"a −1,4, tedy s pravděpodobnostmi 1,6 %, 2,9 % a 19,8 %. Průměr procent je 8,1 %, ale průměr "
                 f"log-odds je −3,0 a to odpovídá jen 4,7 %. Pár velmi rizikových zákazníků zvedne průměr procent "
                 f"víc než průměr log-odds. Model se přitom nemýlí, průměr jeho pravděpodobností u pozadí je "
                 f"{_pct(mean_prob)}. Náš zákazník je od průměrného vzdálený {_c(diff, 2)}. To je výhra, kterou si "
                 f"atributy rozdělí, stejně jako si Adam, Bára a Cyril dělili 600 Kč.")
    task.decimals = (3, 3, 3, 2)
    task.full_code = full
    return task.show()


def task_first_increment(model, customer, background, attribute="auto_renew"):
    """Úloha 3.b: přírůstek atributu, když do skupiny přijde první (o zákazníkovi víme jen tuhle hodnotu)."""
    g = _Game(model, np.asarray(customer, dtype=float).reshape(-1), background)
    empty, alone = g.value([]), g.value([attribute])
    answer = alone - empty
    value = _value_text(attribute, np.asarray(customer[attribute]).reshape(-1)[0])
    skeleton = f'''mixed = background.copy()
mixed[___] = ___                         # všem zákazníkům pozadí hodnotu {attribute} našeho zákazníka
new_prediction = ___                     # průměrná předpověď upravených zákazníků
new_prediction - ___                     # přírůstek: proti čemu ho měříme?'''
    full = f'''mixed = background.copy()
mixed["{attribute}"] = customer["{attribute}"].iloc[0]     # všem zákazníkům pozadí hodnotu našeho zákazníka
new_prediction = model.decision_function(mixed).mean()    # průměrná předpověď upravených zákazníků
new_prediction - model.decision_function(background).mean()   # přírůstek proti průměrnému zákazníkovi'''
    task = _CodeGuided(decimals=2, ranges=[(*_near(answer, 0.011), "správně", ""),
                        (*_near(alone, 0.011), "blízko", "To je průměrná předpověď po změně. Přírůstek je rozdíl "
                                                         "proti průměrnému zákazníkovi z úlohy 3.a."),
                        (*_near(-answer, 0.011), "blízko", "Obrácené znaménko. Odečtěte průměrného zákazníka od nové "
                                                           "předpovědi, ne naopak."),
                        (*_near(g.values[-1] - empty, 0.011), "blízko",
                         f"To je rozdíl všech atributů dohromady. Změňte zákazníkům pozadí jen <code>{attribute}"
                         f"</code>.")],
                       label=f"přírůstek {attribute} (log-odds):",
                       hint="Postup je v textu nad úlohou: zkopírovat pozadí, přepsat v kopii jeden sloupec a "
                            "zprůměrovat předpovědi. Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte, "
                            "co chybí, a spusťte ho." + _pre(skeleton),
                       solution=f"Když všem stovce zákazníků z pozadí nastavíme <code>{attribute}</code> = {value}, "
                                f"průměrná předpověď se posune z {_c(empty, 3)} na {_c(alone, 2)}, tedy o "
                                f"<b>{_signed(answer)}</b>. To je přírůstek <code>{attribute}</code>, když přijde do "
                                f"skupiny první, stejně jako Adamových 300 Kč v pořadí Adam, pak Bára. Je to ale "
                                f"opravdu jeho podíl na rozdílu {_c(g.values[-1] - empty, 2)}? U Adama ne, po Báře "
                                f"přidal 500 Kč. Jak je to u atributů, ukáže pomůcka 4.3.A.")
    task.full_code = full
    return task.show()


def task_attribute_before(model, customer, background, attribute="auto_renew"):
    """Úloha 3.c: po kterém atributu (když přijde před sledovaný atribut) přidá sledovaný atribut nejvíc.
    Student to hledá v pomůcce 4.3.A; odpověď i řešení se počítají z hodnot týmů."""
    g = _Game(model, np.asarray(customer, dtype=float).reshape(-1), background)
    first = g.value([attribute]) - g.value([])
    after = {x: g.value([x, attribute]) - g.value([x]) for x in g.columns if x != attribute}
    order = sorted(after, key=after.get, reverse=True)
    answer, second, lowest = order[0], order[1], order[-1]
    phi = g.phi[g.columns.index(attribute)]
    rows = (f"<tr><td style='text-align:left;padding:2px 10px'>nikdo</td>"
            f"<td style='text-align:right;padding:2px 10px'>{_signed(first)}</td></tr>"
            + "".join(f"<tr><td style='text-align:left;padding:2px 10px'><code>{x}</code></td>"
                      f"<td style='text-align:right;padding:2px 10px'>{'<b>' if x == answer else ''}"
                      f"{_signed(after[x])}{'</b>' if x == answer else ''}</td></tr>" for x in order))
    table = ("<table style='border-collapse:collapse;margin:6px 0;font-size:13px'><tr>"
             f"<th style='text-align:left;padding:2px 10px;border-bottom:1px solid #ccc'>atribut před "
             f"<code>{attribute}</code></th><th style='text-align:right;padding:2px 10px;border-bottom:1px solid "
             f"#ccc'>přírůstek <code>{attribute}</code></th></tr>{rows}</table>")
    why = ""
    if answer == "last_plan_days" and attribute == "auto_renew":
        days = _value_text("last_plan_days", np.asarray(customer["last_plan_days"]).reshape(-1)[0])
        why = (f"Zákazník má poslední tarif na {days} dní. Když k tomu víme, že má vypnuté obnovení, je to silné "
               f"varování, protože dlouhý tarif mu skončí a sám se neprodlouží. ")
    method = _method(f"v pomůcce 4.3.A nechte zákazníka s vysokým rizikem. Klikněte na jeden atribut a hned po něm "
                     f"na <code>{attribute}</code>. V tabulce pod grafem přečtěte přírůstek <code>{attribute}</code> "
                     f"ve sloupci „přírůstek v tomto pořadí“ a tlačítkem Začít znovu začněte další pokus. Takhle "
                     f"vyzkoušejte všech sedm atributů a vyberte ten, po kterém je přírůstek největší.")
    return _MethodChoice(answer, [x for x in g.columns if x != attribute], method=method,
                      feedback={second: f"Po tomhle atributu přidá <code>{attribute}</code> hodně, ale je atribut, "
                                        f"po kterém přidá ještě víc. Vyzkoušeli jste všech sedm?",
                                lowest: f"Po tomhle atributu přidá <code>{attribute}</code> naopak nejméně ze "
                                        f"všech."},
                      hint=f"Před <code>{attribute}</code> dejte vždy jen jeden atribut. Přírůstek najdete v tabulce "
                           f"pod grafem ve sloupci „přírůstek v tomto pořadí“.",
                      solution=f"<b>Na pořadí tedy záleží.</b> Stejný atribut přidá {_signed(first)}, když přijde "
                               f"první, ale {_signed(after[answer])}, když přijde po <code>{answer}</code>. {table}"
                               f"{why}Model atributy kombinuje, a proto stejný atribut přidá různě podle toho, kdo "
                               f"už je ve skupině. Žádné jedno pořadí tedy není to správné a spravedlivý podíl je "
                               f"průměr přes všechna pořadí. Tlačítko Všechna pořadí v pomůcce ukáže "
                               f"{_signed(phi)}. To je <b>SHAP hodnota</b> atributu <code>{attribute}</code> "
                               f"u našeho zákazníka, tedy jeho podíl na rozdílu "
                               f"{_c(g.values[-1] - g.values[0], 2)}.").show()


# ---------------------------------------------------------------------------------------------------
# Kapitola 4: Co model používá celkově
# ---------------------------------------------------------------------------------------------------

UP, DOWN, DEPENDS = "vysoká hodnota riziko zvyšuje", "vysoká hodnota riziko snižuje", "směr závisí na hodnotě"


def _direction(x, s):
    r = np.corrcoef(x, s)[0, 1]
    return UP if r > 0.5 else DOWN if r < -0.5 else DEPENDS


def task_directions(shap_values, X_explain):
    """Úloha 4.a: směr vlivu čtyř atributů z grafu beeswarm."""
    attrs = ["auto_renew", "days_since_last_active", "days_since_canceled", "monthly_price"]
    values = np.asarray(shap_values.values)
    cols = list(X_explain.columns)
    answer = tuple(_direction(X_explain[a].to_numpy(), values[:, cols.index(a)]) for a in attrs)
    options = {f"<code>{a}</code>": [UP, DOWN, DEPENDS] for a in attrs}
    parts = {
        "auto_renew": "Červené tečky (hodnota 1, zapnuté obnovení) jsou vlevo, kdo má obnovení zapnuté, odchází "
                      "málo. Modré tečky (0) jsou daleko vpravo, vypnuté obnovení je nejsilnější varování v datech.",
        "days_since_last_active": "Červené tečky (dlouho neposlouchal) jsou vpravo. Kdo přestal službu používat, "
                                  "spíš odejde.",
        "days_since_canceled": "Červené tečky (hodnota 425 = nikdy nezrušil) jsou vlevo u nuly, modré (nedávné "
                               "zrušení) daleko vpravo. Vysoká hodnota tedy riziko snižuje, i když větší číslo "
                               "zní jako „víc dní“.",
        "monthly_price": "Červené i modré tečky jsou na obou stranách nuly. Vliv ceny nemá jeden směr, podrobněji "
                         "ho rozebereme v další úloze.",
    }
    feedback = [(0, UP, "U auto_renew znamená červená hodnotu 1, tedy zapnuté obnovení. Na které straně nuly jsou "
                        "červené tečky?"),
                (2, UP, "Hodnota 425 znamená, že zákazník předplatné nikdy nezrušil. Kde jsou v grafu jeho červené "
                        "tečky?"),
                (3, UP, "Najdete u monthly_price i červené tečky vlevo od nuly?"),
                (3, DOWN, "Najdete u monthly_price i červené tečky vpravo od nuly?")]
    method = _method("najděte v grafu řádek atributu a dívejte se jen na červené tečky (vysoké hodnoty). Když jsou "
                     "vpravo od nuly, vysoká hodnota riziko zvyšuje. Když jsou vlevo, snižuje. Když jsou červené "
                     "tečky na obou stranách, směr závisí na hodnotě. U <code>auto_renew</code> je vysoká hodnota 1 "
                     "(obnovení zapnuté), u <code>days_since_canceled</code> znamená nejvyšší hodnota 425, že "
                     "zákazník předplatné nikdy nezrušil.")
    return _MethodChoicesTask(answer, options, feedback=feedback, method=method,
                              parts=[parts[a] for a in attrs],
                              hint="V grafu beeswarm je barva hodnota atributu (červená vysoká, modrá nízká) a "
                                   "vodorovná poloha SHAP hodnota. Vpravo od nuly atribut riziko zvyšuje, vlevo "
                                   "snižuje. Sledujte, na které straně jsou červené tečky.",
                              solution="Beeswarm tedy ukáže nejen sílu vlivu, ale i jeho směr, což průměr "
                                       "absolutních hodnot neumí. SHAP ale ukazuje, jak model atribut používá, ne "
                                       "proč zákazníci odcházejí. Vypnuté obnovení dobře prozradí, kdo se chystá "
                                       "odejít, a takové zákazníky má kampaň oslovit. Neznamená to ale, že zákazník "
                                       "zůstane, když si obnovení zase zapne, protože si ho často vypne právě ten, kdo "
                                       "už se rozhodl odejít.").show()


def _price_means(shap_values, X_explain, min_count=10):
    cols = list(X_explain.columns)
    df = pd.DataFrame({"price": X_explain["monthly_price"].round(2).to_numpy(),
                       "shap": np.asarray(shap_values.values)[:, cols.index("monthly_price")],
                       "auto_renew": X_explain["auto_renew"].to_numpy()})
    g = df.groupby("price")["shap"].agg(["count", "mean"])
    return df, g[g["count"] >= min_count]


def task_price_effect(shap_values, X_explain):
    """Úloha 4.b: průměrná SHAP hodnota monthly_price podle ceny (vliv ceny nemá jeden směr)."""
    _, g = _price_means(shap_values, X_explain)
    m = g["mean"]
    ok = m[129] > m[180] > m[99] and m[99] < 0
    options = ["Vliv ceny nemá jeden směr: tarif za 129 zvyšuje riziko víc než nejdražší tarif za 180.",
               "Čím vyšší cena, tím vyšší riziko: nejdražší tarif za 180 zvyšuje riziko nejvíc ze všech.",
               "Čím vyšší cena, tím nižší riziko: zákazníci s dražším tarifem jsou službě věrnější.",
               "Cena riziko skoro neovlivňuje: průměrné SHAP hodnoty všech tarifů jsou blízko nuly."]
    answer = options[0] if ok else None
    skeleton = '''price_effect = pd.DataFrame({"monthly_price": X_explain["monthly_price"],
                             "shap": shap_values[:, "monthly_price"].values})
___                                  # pro každou cenu počet zákazníků a průměrná SHAP hodnota'''
    full = '''price_effect = pd.DataFrame({"monthly_price": X_explain["monthly_price"],
                             "shap": shap_values[:, "monthly_price"].values})
price_effect.groupby("monthly_price")["shap"].agg(["count", "mean"]).round(2)'''
    rows = "".join(f"<li>{_value_text('monthly_price', p)}: {_signed(v)} ({fmt_number(int(c))} zákazníků)</li>"
                   for p, (c, v) in g.iterrows())
    task = _CodeChoice(answer, options,
                       feedback={options[1]: "Porovnejte průměrnou SHAP hodnotu tarifů 129 a 180. Je opravdu "
                                             "nejvyšší u nejdražšího tarifu?",
                                 options[3]: "Tarif za 99 má jiný průměr než tarif za 129. Je rozdíl mezi nimi "
                                             "opravdu blízko nuly?"},
                       hint="Tabulka <code>price_effect</code> má pro každého zákazníka jeho cenu a SHAP hodnotu ceny. "
                            "Seskupte ji podle ceny (<code>groupby()</code>) a pro každou skupinu spočítejte počet "
                            "a průměr (<code>agg([\"count\", \"mean\"])</code>). Tarify, které mají méně než "
                            "10 zákazníků, přeskočte, protože průměr z tak malého počtu zákazníků je hodně náhodný."
                            + _pre(skeleton),
                       solution=f"Průměrné SHAP hodnoty tarifů, které má aspoň 10 zákazníků:<ul style='margin:4px 0'>"
                                f"{rows}</ul>Cena tedy nepůsobí jako „čím víc, tím hůř“. Nejvíc riziko zvyšuje "
                                f"tarif zdarma (0) a tarify kolem 129, snižují ho tarify za 99 a 100. Gradient "
                                f"boosting tyhle skoky zvládne, protože strom dělí cenu na úseky, a ne podle přímky. "
                                f"Celý průběh ukáže graf <code>shap.plots.scatter(shap_values[:, \"monthly_price\"])"
                                f"</code>. Za různými cenami se skrývají různé typy předplatného (třeba roční tarif "
                                f"přepočtený na měsíc), a model proto cenu používá spíš jako označení typu "
                                f"předplatného.")
    task.full_code = full
    return task.show()


def task_price_interaction(shap_values, X_explain):
    """Úloha 4.c: SHAP hodnota ceny 149 podle auto_renew (interakce)."""
    df, _ = _price_means(shap_values, X_explain)
    sub = df[df["price"] == 149].groupby("auto_renew")["shap"].mean()
    off, on = float(sub[0.0]), float(sub[1.0])
    skeleton = '''price_effect = pd.DataFrame({"monthly_price": X_explain["monthly_price"],
                             "auto_renew": X_explain["auto_renew"],
                             "shap": shap_values[:, "monthly_price"].values})
price_149 = ___                       # jen zákazníci s tarifem 149
___                                   # průměrná SHAP hodnota ceny zvlášť pro auto_renew 0 a 1'''
    full = '''price_effect = pd.DataFrame({"monthly_price": X_explain["monthly_price"],
                             "auto_renew": X_explain["auto_renew"],
                             "shap": shap_values[:, "monthly_price"].values})
price_149 = price_effect[price_effect["monthly_price"] == 149]
price_149.groupby("auto_renew")["shap"].mean().round(2)'''
    task = _CodeNumbers((round(off, 2), round(on, 2)), ["auto_renew = 0", "auto_renew = 1"], tolerance=0.011,
                        decimals=(2, 2),
                        feedback_tol=0.006,
                        field_feedback=[[(round(on, 2), "Tohle je průměr skupiny s auto_renew = 1. Nezaměnili jste "
                                                        "řádky?")],
                                        [(round(off, 2), "Tohle je průměr skupiny s auto_renew = 0. Nezaměnili jste "
                                                         "řádky?")]],
                        parts=[f"Při vypnutém obnovení má tarif za 149 průměrnou SHAP hodnotu <b>{_signed(off)}</b>.",
                               f"Při zapnutém obnovení <b>{_signed(on)}</b>."],
                        hint="Vyberte řádky s cenou 149 (filtr <code>price_effect[podmínka]</code>), seskupte je "
                             "podle <code>auto_renew</code> a zprůměrujte sloupec <code>shap</code>. Zkopírujte kód do "
                             "nové buňky pod úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
                        solution="Stejná cena tedy posune předpověď jinak podle toho, jestli má zákazník zapnuté "
                                 "obnovení. Je to stejný jev jako v úloze 3.c, kde <code>auto_renew</code> přidal víc, "
                                 "když už ve skupině byl <code>last_plan_days</code>. Tomu se říká <b>interakce</b>, vliv "
                                 "jednoho atributu závisí na hodnotě jiného. Shapleyho hodnota interakci rozdělí mezi "
                                 "oba atributy, a proto se SHAP hodnota ceny u stejné ceny liší. Interakci ukáže graf "
                                 "<code>shap.plots.scatter(shap_values[:, \"monthly_price\"], "
                                 "color=shap_values[:, \"auto_renew\"])</code>, kde jsou tečky obarvené podle "
                                 "auto_renew.")
    task.full_code = full
    return task.show()


def task_drop_feature(data, X_train, y_train, model, attribute="plan_changes"):
    """Úloha 4.d: PR-AUC modelu bez nejméně důležitého atributu."""
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score
    reduced = clone(model).fit(X_train.drop(columns=attribute), y_train)
    pr_new = float(average_precision_score(data.y_te, reduced.predict_proba(data.X_te.drop(columns=attribute))[:, 1]))
    pr_old = float(average_precision_score(data.y_te, model.predict_proba(data.X_te)[:, 1]))
    skeleton = '''X_train_reduced = ___               # trénovací data bez sloupce plan_changes
X_test_reduced = ___                # testovací data bez stejného sloupce
model_reduced = HistGradientBoostingClassifier(max_depth=settings["hloubka"], early_stopping=True,
                                               random_state=SEED)
model_reduced.fit(___, y_train)
average_precision_score(data.y_te, model_reduced.predict_proba(___)[:, 1])'''
    full = f'''X_train_reduced = X_train.drop(columns="{attribute}")   # trénovací data bez sloupce {attribute}
X_test_reduced = data.X_te.drop(columns="{attribute}")  # testovací data bez stejného sloupce
model_reduced = HistGradientBoostingClassifier(max_depth=settings["hloubka"], early_stopping=True,
                                               random_state=SEED)
model_reduced.fit(X_train_reduced, y_train)
average_precision_score(data.y_te, model_reduced.predict_proba(X_test_reduced)[:, 1])'''
    task = _CodeGuided(decimals=3, ranges=[(*_near(pr_new, 0.0011), "správně", ""),
                        (*_near(pr_old, 0.0006), "blízko", "To je PR-AUC původního modelu se všemi atributy. "
                                                           "Natrénujte nový model bez atributu plan_changes."),
                        (*_near(pr_new - pr_old, 0.0011), "blízko", "To je rozdíl proti původnímu modelu. Úloha se "
                                                                    "ptá na PR-AUC nového modelu.")],
                       label="PR-AUC bez plan_changes:",
                       hint="Sloupec odeberete metodou <code>drop(columns=...)</code>. Atribut musíte odebrat "
                            "z trénovacích i z testovacích dat, jinak model nebude mít stejné sloupce. Zkopírujte "
                            "kód do nové buňky pod úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
                       solution=f"Bez atributu plan_changes má model PR-AUC <b>{_c(pr_new, 3)}</b> proti "
                                f"{_c(pr_old, 3)} se všemi atributy. Rozdíl je v tisícinách, tedy v mezích náhody. "
                                f"Atribut s nejmenší SHAP důležitostí jde odebrat bez ztráty výkonu, a SHAP proto "
                                f"může sloužit i k výběru atributů. Opatrně ale u atributů, které nesou stejnou informaci: "
                                f"ty si důležitost rozdělí a každý zvlášť vypadá méně důležitý, než je. Proto jsme "
                                f"takové dvojice vyřadili už v notebooku 2.")
    task.full_code = full
    return task.show()


# ---------------------------------------------------------------------------------------------------
# Kapitola 5: Proč model rozhodl o jednom zákazníkovi
# ---------------------------------------------------------------------------------------------------

def task_threshold_gap(model, data, customers):
    """Úloha 5.a: o kolik log-odds musí klesnout předpověď nejistého zákazníka, aby nedostal nabídku."""
    x = data.X_te.iloc[[customers[CUSTOMER_KEYS[1]]]]
    f = float(model.decision_function(x)[0])
    p = float(_sigmoid(f))
    t = _logit(THRESHOLD_OFFER)
    answer = f - t
    return _MethodGuided(decimals=2, ranges=[(*_near(answer, 0.02), "správně", ""),
                          (*_near(-answer, 0.02), "blízko", "Správná velikost, ale úloha se ptá, o kolik musí "
                                                            "předpověď klesnout. Zadejte kladné číslo."),
                          (*_near(p - THRESHOLD_OFFER, 0.01), "blízko", "To je rozdíl pravděpodobností. Waterfall ale "
                                                                        "sčítá log-odds. Převeďte nejdřív práh na "
                                                                        "log-odds.")],
                         label="pokles (log-odds):",
                         method=_method("převeďte práh 0,33 na log-odds vzorcem ln(p ÷ (1 − p)), v Pythonu "
                                        "<code>np.log(0.33 / (1 - 0.33))</code>. Předpověď zákazníka v log-odds "
                                        "najdete v grafu waterfall nahoře u f(x). O kolik musí předpověď klesnout, "
                                        "je rozdíl těchto dvou čísel."),
                         hint="Waterfall je v log-odds, práh 0,33 je pravděpodobnost. Převeďte práh do stejných "
                              "jednotek jako graf.",
                         solution=f"Práh 0,33 odpovídá log-odds ln(0,33 ÷ 0,67) = {_c(t, 3)}. Zákazník má "
                                  f"f(x) = {_c(f, 3)}, takže předpověď musí klesnout o <b>{_c(answer, 2)}</b>. V grafu "
                                  f"waterfall to znamená, že modré pruhy musí přibýt nebo červené ubýt aspoň o "
                                  f"{_c(answer, 2)}. Kterou změnou atributu se to dá zařídit, vyzkoušíme v pomůcce "
                                  f"4.5.A.").show()


def task_low_risk_red_bar(model, data, customers, background):
    """Úloha 5.b: jakou pravděpodobnost by měl zákazník s nízkým rizikem jen s červeným pruhem."""
    x = data.X_te.iloc[customers[CUSTOMER_KEYS[2]]].to_numpy()
    phi, base, f = exact_shap(model, x, background)
    cols = list(background.columns)
    i = int(np.argmax(phi))
    top = cols[i]
    answer = float(_sigmoid(base + phi[i]))
    p_f, p_bar = float(_sigmoid(f)), float(_sigmoid(phi[i]))
    pct = lambda v, tol: (100 * v - 100 * tol, 100 * v + 100 * tol)
    ranges = [(*_near(answer, 0.003), "správně", ""), (*pct(answer, 0.003), "správně", ""),
              (*_near(p_f, 0.003), "blízko", "To je výsledná pravděpodobnost zákazníka se všemi pruhy. Ptáme se, "
                                             "kolik by měl, kdyby se k průměrnému zákazníkovi přičetl jen červený pruh."),
              (*pct(p_f, 0.003), "blízko", "To je výsledná pravděpodobnost zákazníka se všemi pruhy. Ptáme se, kolik "
                                           "by měl, kdyby se k průměrnému zákazníkovi přičetl jen červený pruh."),
              (*_near(p_bar, 0.01), "blízko", "Převedli jste na pravděpodobnost samotný pruh. Pruh se ale přičítá "
                                              "k průměrnému zákazníkovi E[f(X)], ne k nule."),
              (*pct(p_bar, 0.01), "blízko", "Převedli jste na pravděpodobnost samotný pruh. Pruh se ale přičítá "
                                            "k průměrnému zákazníkovi E[f(X)], ne k nule."),
              (*_near(base + phi[i], 0.02), "blízko", "To jsou log-odds. Převeďte je na pravděpodobnost."),
              (*_near(phi[i], 0.02), "blízko", "To je velikost pruhu v log-odds, ne pravděpodobnost. Pruh se "
                                               "přičítá k průměrnému zákazníkovi E[f(X)]."),
              (*pct(phi[i], 0.02), "blízko", "Pruh +0,50 neznamená +0,5 % ani 50 %. Graf je v log-odds a pruh se "
                                             "přičítá k průměrnému zákazníkovi E[f(X)].")]
    flipped = float(_sigmoid(-(base + phi[i])))     # správné x, ale e^(+x) místo e^(−x)
    minus_bar = float(_sigmoid(base - phi[i]))      # pruh odečtený místo přičtený
    minus_bar_alone = float(_sigmoid(-phi[i]))      # samotný pruh s opačným znaménkem
    sign_hint = ("Součet E[f(X)] a pruhu máte správně, ale ve vzorci je e<sup>−x</sup>. Když je x záporné, "
                 "exponent je kladný. Zkontrolujte znaménko, pravděpodobnost má vyjít nízká.")
    minus_hint = "Červený pruh riziko zvyšuje, takže se k E[f(X)] přičítá, ne odečítá."
    alone_hint = ("Pruh se přičítá k průměrnému zákazníkovi E[f(X)], ne k nule. A protože je červený, riziko "
                  "zvyšuje, takže se přičítá.")
    ranges += [(*_near(flipped, 0.01), "blízko", sign_hint), (*pct(flipped, 0.01), "blízko", sign_hint),
               (*_near(minus_bar, 0.003), "blízko", minus_hint), (*pct(minus_bar, 0.003), "blízko", minus_hint),
               (*_near(minus_bar_alone, 0.01), "blízko", alone_hint),
               (*pct(minus_bar_alone, 0.01), "blízko", alone_hint)]
    return _MethodGuided(ranges, decimals=3, label="pravděpodobnost jen s červeným pruhem:",
                         method=_method("vezměte E[f(X)] z grafu (dole, průměrný zákazník), přičtěte SHAP hodnotu "
                                        "červeného pruhu a součet převeďte na pravděpodobnost vzorcem "
                                        "1 ÷ (1 + e<sup>−x</sup>), v Pythonu <code>1 / (1 + np.exp(-x))</code>."),
                         hint="Waterfall začíná u průměrného zákazníka E[f(X)]. Co by se stalo, kdyby se k němu přičetl "
                              "jen červený pruh a ostatní pruhy by chyběly?",
                         solution=f"Atribut {top} posune předpověď o {_signed(phi[i])}, ale z výchozí hodnoty "
                                  f"E[f(X)] = {_c(base, 3)}, tedy z rizika {_pct(_sigmoid(base))}. I kdyby ostatní "
                                  f"atributy nic neubraly, měl by zákazník riziko jen <b>{_pct(answer)}</b>. Ostatní "
                                  f"atributy předpověď navíc stáhnou na {_c(f, 2)} ({_pct(p_f)}). Červený pruh tedy "
                                  f"neznamená „rizikový zákazník“, ale jen „tohle riziko trochu zvedá“. Když odchází "
                                  f"zhruba jeden zákazník z jedenácti, musí se pro vysoké riziko sejít několik "
                                  f"varovných signálů najednou.").show()


def _with(x, columns, **changes):
    x = np.array(x, dtype=float).copy()
    for a, v in changes.items():
        x[columns.index(a)] = v
    return x


def _prob(model, x, columns):
    return float(model.predict_proba(pd.DataFrame([x], columns=columns))[:, 1][0])


def task_offer_changes(model, data, customers, X_train):
    """Úloha 5.c: které jednotlivé změny dostanou nejistého zákazníka pod práh 0,33."""
    cols = list(X_train.columns)
    x = data.X_te.iloc[customers[CUSTOMER_KEYS[1]]].to_numpy()
    longest = float(X_train["membership_len"].max())
    changes = [("zapnout automatické obnovení (auto_renew = 1)", {"auto_renew": 1.0}),
               ("poslech dnes (days_since_last_active = 0)", {"days_since_last_active": 0.0}),
               (f"nejdelší členství v datech (membership_len = {_value_text('membership_len', longest)})",
                {"membership_len": longest}),
               ("levnější tarif (monthly_price = 99)", {"monthly_price": 99.0}),
               ("stabilní poslech (trend = 0)", {"trend": 0.0})]
    probs = {label: _prob(model, _with(x, cols, **ch), cols) for label, ch in changes}
    answer = {label for label, p in probs.items() if p < THRESHOLD_OFFER}
    cheap = changes[3][0]

    class OfferTask(Task):
        def _evaluate(self, value):
            self._value = set(value)
            if not value:
                return "chybí"
            if self._value == answer:
                return "správně"
            if self._value - answer == {cheap} and answer <= self._value:
                return "pobídka"
            return "špatně"

        def _message(self, verdict):
            if verdict == "pobídka":
                return (f"<b style='color:{NEAR}'>Skoro.</b><div style='margin-top:4px'>Vyzkoušejte v pomůcce "
                        f"levnější tarif. Opravdu riziko sníží?</div>")
            return super()._message(verdict)

    rows = "".join(f"<li>{label}: {_pct(p)} → {'pod prahem' if p < THRESHOLD_OFFER else 'pořád nad prahem'}</li>"
                   for label, p in probs.items())
    return OfferTask("set", answer, options=[c[0] for c in changes],
                     hint="V pomůcce 4.5.A vyberte nejistého zákazníka a zkoušejte změny po jedné. Po každé změně "
                          "vraťte výchozí hodnoty tlačítkem.",
                     solution=f"Pravděpodobnost po jednotlivých změnách:<ul style='margin:4px 0'>{rows}</ul>"
                              "Pozor na dvě věci. Délku členství kampaň nezmění, takže firmě k ničemu není, i když "
                              "riziko podle modelu sníží. A levnější tarif riziko kupodivu zvýší, protože tarif za "
                              "99 mají v trénovacích datech jen zákazníci se zapnutým obnovením. Zákazníka s tarifem "
                              "za 99 a vypnutým obnovením model nikdy neviděl a jeho předpověď pro něj je jen odhad "
                              "mimo data. Model navíc popisuje souvislosti v datech, ne příčiny. "
                              "Že zákazník se zapnutým obnovením odchází méně, ještě neznamená, že zapnutí obnovení "
                              "odchod zastaví (Molnar, 2022). To ověří až pokus, třeba kampaň jen pro část "
                              "zákazníků.").show()


def task_interaction_customer(model, data, customers, background):
    """Úloha 5.d: u kterého atributu se po zapnutí auto_renew změní SHAP hodnota nejvíc (nejistý zákazník)."""
    cols = list(background.columns)
    x = data.X_te.iloc[customers[CUSTOMER_KEYS[1]]].to_numpy()
    before = exact_shap(model, x, background)[0]
    after = exact_shap(model, _with(x, cols, auto_renew=1.0), background)[0]
    change = {c: after[k] - before[k] for k, c in enumerate(cols) if c != "auto_renew"}
    order = sorted(change, key=lambda c: abs(change[c]), reverse=True)
    answer, second = order[0], order[1]
    rows = "".join(f"<li><code>{c}</code>: {_signed(before[cols.index(c)])} → {_signed(after[cols.index(c)])}</li>"
                   for c in order[:3])
    return _MethodChoice(answer, [c for c in cols if c != "auto_renew"],
                         feedback={second: "Tady se SHAP hodnota změnila hodně, ale je atribut, u kterého se změnila "
                                           "ještě víc. Porovnali jste všechny řádky?"},
                         method=_method("vyberte nejistého zákazníka, přepněte <code>auto_renew</code> na 1 a nic "
                                        "jiného neměňte. U každého řádku porovnejte novou hodnotu pruhu se šedým "
                                        "číslem „původně“ vpravo. Hledáme řádek (kromě <code>auto_renew</code>), kde "
                                        "je rozdíl největší, ať nahoru, nebo dolů."),
                         hint="Po přepnutí auto_renew porovnejte u každého řádku novou hodnotu pruhu se šedým "
                              "„původně“ vpravo. Hodnotu ostatních atributů neměňte.",
                         solution=f"Největší změny:<ul style='margin:4px 0'>{rows}</ul>Hodnota "
                                  f"<code>{answer}</code> zůstala stejná, a přesto se její SHAP hodnota změnila. SHAP "
                                  f"hodnota tedy není vlastnost atributu, ale jeho podíl na předpovědi tohoto "
                                  f"konkrétního zákazníka. Když se změní jiný atribut, změní se i to, co model "
                                  f"s ostatními udělá, protože atributy kombinuje (interakce, jako v úloze 3.c). "
                                  f"Zákazníkovi proto nejde říct „vaše cena přidává tolik a tolik“, příspěvek platí "
                                  f"jen spolu s ostatními hodnotami.").show()


def task_missed_flip(model, data, customers, X_train):
    """Úloha 5.e: která jediná změna by zákazníka „model se spletl“ dostala nad práh 0,33."""
    cols = list(X_train.columns)
    x = data.X_te.iloc[customers[CUSTOMER_KEYS[3]]].to_numpy()
    changes = [("vypnout automatické obnovení (auto_renew = 0)", {"auto_renew": 0.0}),
               ("nedávné zrušení (days_since_canceled = 10)", {"days_since_canceled": 10.0}),
               ("tarif zdarma (monthly_price = 0)", {"monthly_price": 0.0}),
               ("měsíc bez poslechu (days_since_last_active = 30)", {"days_since_last_active": 30.0})]
    probs = {label: _prob(model, _with(x, cols, **ch), cols) for label, ch in changes}
    over = [label for label, p in probs.items() if p >= THRESHOLD_OFFER]
    answer = over[0] if len(over) == 1 else None
    rows = "".join(f"<li>{label}: {_pct(p)}</li>" for label, p in probs.items())
    return _MethodChoice(answer, [c[0] for c in changes],
                         method=_method("v pomůcce 4.5.A vyberte zákazníka „model se spletl“ a vyzkoušejte každou změnu "
                                        "zvlášť. Po každé změně vraťte výchozí hodnoty tlačítkem. Nad prahem je "
                                        "zákazník tehdy, když věta nad grafem říká, že dostane nabídku."),
                         hint="V pomůcce 4.5.A vyberte zákazníka „model se spletl“ a zkoušejte změny po jedné. Po každé "
                              "změně vraťte výchozí hodnoty tlačítkem.",
                         solution=f"Pravděpodobnost po jednotlivých změnách:<ul style='margin:4px 0'>{rows}</ul>"
                                  "Nad práh zákazníka dostane jen vypnuté obnovení. I nedávné zrušení, které u jiných "
                                  "zákazníků dokáže riziko zvednout hodně, tady skoro nic neudělá. U tohoto zákazníka "
                                  "tedy model nemá jiný silný signál než automatické obnovení. Jak velké toto slepé "
                                  "místo je, spočítáme v kapitole 6.2.").show()


# ---------------------------------------------------------------------------------------------------
# Kapitola 6: K čemu SHAP v praxi
# ---------------------------------------------------------------------------------------------------

def _risky_reasons(shap_values, model, X_explain):
    p = model.predict_proba(X_explain)[:, 1]
    risky = p >= THRESHOLD_OFFER
    table = pd.DataFrame(np.asarray(shap_values.values)[risky], columns=X_explain.columns)
    return risky, table.idxmax(axis=1).value_counts()


def task_campaign_reasons(shap_values, model, X_explain):
    """Úloha 6.1.a: kolik zákazníků dostane nabídku, u kolika procent z nich riziko nejvíc zvýšil auto_renew
    a jaká nabídka se pro tuto skupinu hodí."""
    risky, reasons = _risky_reasons(shap_values, model, X_explain)
    n = int(risky.sum())
    share = 100 * reasons.get("auto_renew", 0) / n
    skeleton = '''p_explain = model.predict_proba(X_explain)[:, 1]
risky = ___                                     # True u zákazníků, kteří dostanou nabídku
shap_risky = pd.DataFrame(shap_values.values[risky], columns=X_explain.columns)
top_reason = ___                                # u každého zákazníka atribut s největší SHAP hodnotou
print(risky.sum(), "zákazníků dostane nabídku")
top_reason.value_counts()'''
    full = '''p_explain = model.predict_proba(X_explain)[:, 1]
risky = p_explain >= 0.33                       # True u zákazníků, kteří dostanou nabídku
shap_risky = pd.DataFrame(shap_values.values[risky], columns=X_explain.columns)
top_reason = shap_risky.idxmax(axis=1)          # u každého zákazníka atribut s největší SHAP hodnotou
print(risky.sum(), "zákazníků dostane nabídku")
top_reason.value_counts()'''
    others = ", ".join(f"{a} ({fmt_number(int(c))})" for a, c in reasons.items() if a != "auto_renew")
    offers = ["bonus za zapnutí automatického obnovení", "průzkum, proč předplatné zrušili",
              "upozornění na nové playlisty a novinky", "žádná nabídka podle tohoto atributu"]

    class CampaignTask(_CodeNumbers):
        """Dvě číselná políčka a rozbalovací seznam s nabídkou pro největší skupinu."""

        def _is_correct(self, i, v):
            return v == self.answer[i] if i == 2 else super()._is_correct(i, v)

        def _agreement(self, v, h):
            return v == h if isinstance(h, str) else super()._agreement(v, h)

        def _inputs(self, w):
            numbers = [w.Text(value="", placeholder=_pattern(d), layout=w.Layout(width="14ch")) for d in (0, 2)]
            offer_ = w.Dropdown(options=offers, value=None,
                                 layout=w.Layout(width=f"{max(len(o) for o in offers) + 6}ch"))
            def read_value():
                self._texty = [numbers[0].value, numbers[1].value, None]
                return _number_from_text(numbers[0].value), _number_from_text(numbers[1].value), offer_.value
            return numbers + [offer_], read_value

    task = CampaignTask((n, round(share, 2), offers[0]),
                        ["zákazníků s nabídkou", "z toho auto_renew (%)", "nabídka pro skupinu s auto_renew = 0"],
                        tolerance=0.6,
                        field_feedback=[[(int(((model.predict_proba(X_explain)[:, 1]) >= 0.5).sum()),
                                          "To je počet při prahu 0,5. Kampaň používá práh 0,33.")],
                                        [*[(round(100 * reasons.get("auto_renew", 0) / len(X_explain), d),
                                            "To je podíl ze všech 2 000 zákazníků. Počítejte jen ze zákazníků "
                                            "s nabídkou.") for d in (2, 1)],
                                         (float(reasons.get("auto_renew", 0)), "To je počet zákazníků. Převeďte ho "
                                                                               "na procenta.")],
                                        [(offers[1], "Tahle nabídka se hodí pro zákazníky, kteří předplatné sami "
                                                     "zrušili. S vypnutým obnovením zákazník předplatné nezrušil, jen "
                                                     "ho nechá doběhnout."),
                                         (offers[2], "Tahle nabídka cílí na zákazníky, kteří přestali poslouchat. "
                                                     "Této skupině ale riziko zvedá vypnuté obnovení."),
                                         (offers[3], "Vypnuté obnovení může zákazník změnit jedním kliknutím, takže "
                                                     "tady nabídka smysl má.")]],
                        parts=[f"Při prahu 0,33 dostane nabídku <b>{fmt_number(n)}</b> zákazníků z "
                               f"{fmt_number(len(X_explain))}.",
                               f"U <b>{_c(share, 2)} %</b> z nich riziko nejvíc zvýšilo vypnuté automatické "
                               f"obnovení. Zbytek: {others}.",
                               "Vypnuté obnovení je důvod, který zákazník může změnit jedním kliknutím, a firma ho "
                               "k tomu může motivovat."],
                        hint="Nabídku dostane zákazník s pravděpodobností aspoň 0,33. Atribut s největší hodnotou "
                             "v každém řádku tabulky vrátí <code>idxmax(axis=1)</code>. Zkopírujte kód do nové buňky "
                             "pod úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
                        solution="SHAP tak umí rozdělit kampaň na skupiny podle důvodu rizika. Jestli bonus za "
                                 "zapnutí obnovení zákazníky opravdu udrží, ukáže až kampaň, kterou firma pošle jen "
                                 "části skupiny a porovná se zbytkem, protože obnovení si často vypne právě ten, kdo "
                                 "už se rozhodl odejít. Menší skupina s nedávno zrušeným předplatným potřebuje jiný "
                                 "přístup, nejspíš se zeptat, proč zrušili. Jedna plošná nabídka by u ní nemusela "
                                 "trefit důvod.",
                        decimals=(0, 2, None))
    task.full_code = full
    return task.show()


def task_blind_spot(shap_values, model, X_explain, y_explain):
    """Úloha 6.2.a: kolik odcházejících má riziko pod 10 % a u kolika procent z nich riziko nejvíc snížil auto_renew."""
    p = model.predict_proba(X_explain)[:, 1]
    missed = (np.asarray(y_explain) == 1) & (p < 0.1)
    table = pd.DataFrame(np.asarray(shap_values.values)[missed], columns=X_explain.columns)
    lowest = table.idxmin(axis=1).value_counts()
    n = int(missed.sum())
    share = 100 * lowest.get("auto_renew", 0) / n
    skeleton = '''p_explain = model.predict_proba(X_explain)[:, 1]
y_explain = data.y_te[:2_000]
missed = ___                                   # True u zákazníků, kteří odešli, ale model jim dal riziko pod 10 %
shap_missed = pd.DataFrame(shap_values.values[missed], columns=X_explain.columns)
print(missed.sum(), "přehlédnutých z", (y_explain == 1).sum(), "odcházejících")
___                                            # u každého atribut, který riziko snížil nejvíc, a jak často'''
    full = '''p_explain = model.predict_proba(X_explain)[:, 1]
y_explain = data.y_te[:2_000]
missed = (y_explain == 1) & (p_explain < 0.1)  # True u zákazníků, kteří odešli, ale model jim dal riziko pod 10 %
shap_missed = pd.DataFrame(shap_values.values[missed], columns=X_explain.columns)
print(missed.sum(), "přehlédnutých z", (y_explain == 1).sum(), "odcházejících")
shap_missed.idxmin(axis=1).value_counts()     # u každého atribut, který riziko snížil nejvíc, a jak často'''
    n_churn = int((np.asarray(y_explain) == 1).sum())
    task = _CodeNumbers((n, round(share, 2)), ["přehlédnutých zákazníků", "z toho auto_renew (%)"], tolerance=0.6,
                        decimals=(0, 2),
                        field_feedback=[[(n_churn, "To jsou všichni odcházející. Hledáme jen ty s rizikem pod 10 %.")],
                                        [(float(lowest.get("auto_renew", 0)), "To je počet zákazníků. Převeďte ho na "
                                                                              "procenta.")]],
                        parts=[f"Riziko pod 10 % dostalo <b>{fmt_number(n)}</b> z {fmt_number(n_churn)} "
                               f"odcházejících, tedy {_pct(n / n_churn, 0)}.",
                               f"U <b>{_c(share, 2)} %</b> z nich riziko nejvíc snížilo zapnuté automatické "
                               f"obnovení."],
                        hint="Dvě podmínky spojíte operátorem <code>&amp;</code>, každou v závorce. Atribut "
                             "s nejmenší (nejzápornější) hodnotou v řádku vrátí <code>idxmin(axis=1)</code> a počty "
                             "<code>value_counts()</code>. Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte, "
                             "co chybí, a spusťte ho." + _pre(skeleton),
                        solution="Skoro všechny přehlédnuté zákazníky „zachránilo“ v očích modelu zapnuté "
                                 "obnovení. Pro model je to tak silný signál věrnosti, že ostatní atributy ho skoro "
                                 "nepřebijí. To je slepé místo modelu: zákazníka, který odchází se zapnutým "
                                 "obnovením, nepozná. Pomoct mohou jen nová data, třeba o tom, jak často zákazník "
                                 "v posledních dnech poslouchal, nebo jestli si stěžoval.")
    task.full_code = full
    return task.show()


def task_blind_spot_data(model, X_explain, y_explain):
    """Úloha 6.2.b: podíl zapnutého obnovení u přehlédnutých odcházejících a u zákazníků, kteří zůstali."""
    p = model.predict_proba(X_explain)[:, 1]
    y = np.asarray(y_explain)
    missed = (y == 1) & (p < 0.1)
    s_missed = 100 * float(X_explain["auto_renew"].to_numpy()[missed].mean())
    s_stayed = 100 * float(X_explain["auto_renew"].to_numpy()[y == 0].mean())
    s_churn = 100 * float(X_explain["auto_renew"].to_numpy()[y == 1].mean())
    skeleton = '''p_explain = model.predict_proba(X_explain)[:, 1]
y_explain = data.y_te[:2_000]
missed = ___                                    # odešli, ale model jim dal riziko pod 10 %
stayed = ___                                    # zákazníci, kteří zůstali
print(100 * X_explain.loc[missed, "auto_renew"].mean(), 100 * X_explain.loc[stayed, "auto_renew"].mean())'''
    full = '''p_explain = model.predict_proba(X_explain)[:, 1]
y_explain = data.y_te[:2_000]
missed = (y_explain == 1) & (p_explain < 0.1)   # odešli, ale model jim dal riziko pod 10 %
stayed = y_explain == 0                         # zákazníci, kteří zůstali
print(100 * X_explain.loc[missed, "auto_renew"].mean(), 100 * X_explain.loc[stayed, "auto_renew"].mean())'''
    task = _CodeNumbers((round(s_missed, 2), round(s_stayed, 2)), ["přehlédnutí odcházející (%)", "zůstali (%)"],
                        decimals=(2, 2),
                        tolerance=0.6,
                        field_feedback=[[(round(s_missed / 100, 3), "To je podíl. Převeďte ho na procenta.")],
                                        [(round(s_stayed / 100, 3), "To je podíl. Převeďte ho na procenta."),
                                         (round(s_churn, 2), "To jsou všichni odcházející. Hledáme zákazníky, kteří "
                                                             "zůstali.")]],
                        parts=[f"Zapnuté obnovení má <b>{_c(s_missed, 2)} %</b> přehlédnutých odcházejících.",
                               f"Ze zákazníků, kteří zůstali, ho má <b>{_c(s_stayed, 2)} %</b> (ze všech "
                               f"odcházejících jen {_c(s_churn, 2)} %)."],
                        hint="Zákazník odešel, když <code>y_explain == 1</code>, a zůstal, když <code>y_explain == 0"
                             "</code>. Dvě podmínky spojíte operátorem <code>&amp;</code>, každou v závorce. "
                             "Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte, co chybí, a spusťte ho."
                             + _pre(skeleton),
                        solution="Přehlédnutí odcházející mají zapnuté obnovení dokonce častěji než zákazníci, kteří "
                                 "zůstali. V hodnotách, které model vidí, vypadají věrněji než průměrný věrný "
                                 "zákazník, a model je proto poznat nemůže. Vysvětlení SHAP to jen potvrzuje. Chybu "
                                 "nejde opravit jiným nastavením modelu, ale jen daty, ve kterých se takový odchod "
                                 "projeví.")
    task.full_code = full
    return task.show()


NOISE_CODE = '''rng = np.random.default_rng(SEED)
X_train_noise = X_train.assign(noise=rng.random(len(X_train)))         # atribut z náhodných čísel 0 až 1
X_explain_noise = X_explain.assign(noise=rng.random(len(X_explain)))
model_noise = HistGradientBoostingClassifier(max_depth=settings["hloubka"], early_stopping=True,
                                             random_state=SEED).fit(X_train_noise, y_train)
explainer_noise = shap.TreeExplainer(model_noise, data=X_train_noise.sample(100, random_state=SEED))
shap_noise = explainer_noise(X_explain_noise)
importance_noise = pd.Series(np.abs(shap_noise.values).mean(axis=0), index=X_explain_noise.columns)
importance_noise.sort_values(ascending=False)'''


def task_noise_check(model, X_train, y_train, X_explain):
    """Úloha 6.3.a: na kolikátém místě důležitosti skončí atribut z náhodných čísel.
    Správnou odpověď si úloha spočítá na pozadí stejným postupem (přesné SHAP hodnoty, chvíli to trvá)."""
    from sklearn.base import clone

    def compute():
        rng = np.random.default_rng(SEED)
        Xt = X_train.assign(noise=rng.random(len(X_train)))
        Xe = X_explain.assign(noise=rng.random(len(X_explain)))
        m = clone(model).fit(Xt, y_train)
        bg = Xt.sample(100, random_state=SEED)
        S = np.array([exact_shap(m, Xe.iloc[i].to_numpy(), bg)[0] for i in range(len(Xe))])
        return pd.Series(np.abs(S).mean(axis=0), index=Xe.columns).sort_values(ascending=False)

    job = _Background(compute)
    n_attr = X_train.shape[1] + 1

    class NoiseTask(_CodeGuided):
        def _evaluate(self, value):
            if value is None:
                return "chybí"
            if not job.ready():
                return "počítá"
            imp = job.get()
            rank = list(imp.index).index("noise") + 1
            self.ranges = [(rank - 0.5, rank + 0.5, "správně", ""),
                           (n_attr - rank + 0.5, n_attr - rank + 1.5, "blízko",
                            "Počítáte pořadí odspodu? Úloha se ptá na pořadí od nejdůležitějšího atributu."),
                           (rank - 1.5, rank - 0.5, "blízko", background_hint),
                           (rank + 0.5, rank + 1.5, "blízko", background_hint)]
            self.solution = solution(imp, rank)
            return super()._evaluate(value)

        def _message(self, verdict):
            if verdict == "počítá":
                return (f"<b style='color:{NEAR}'>Úloha si správnou odpověď ještě počítá na pozadí</b> (trénuje "
                        f"stejný model jako vy a počítá SHAP hodnoty pro 2 000 zákazníků). Zkuste to za chvíli "
                        f"znovu.")
            return super()._message(verdict)

    background_hint = ("Zkontrolujte pozadí. Úloha počítá se 100 zákazníky z <code>X_train_noise</code>, stejně "
                       "jako v kapitole 3. S jiným pozadím se malé důležitosti trochu posunou a šum si může "
                       "vyměnit místo se sousedním atributem.")

    def solution(imp, rank):
        below = [a for a in imp.index[rank:]]
        rows = "".join(f"<li>{a}: {_c(v, 3)}</li>" for a, v in imp.items())
        return (f"Atribut z náhodných čísel skončil na <b>{rank}. místě</b> z {n_attr}:<ul style='margin:4px 0'>"
                f"{rows}</ul>Náhodná čísla s odchodem nijak nesouvisí, a přesto dostala nenulovou důležitost, protože "
                f"strom si v nich občas najde náhodnou shodu a rozdělí podle ní zákazníky. Tím vzniká užitečné "
                f"měřítko: atributy pod úrovní šumu ({', '.join(below)}) model používá jen o málo víc než náhodná "
                f"čísla. Neznamená to, že jsou zbytečné, protože u několika zákazníků se "
                f"vzácnou hodnotou mohou mít silný vliv, ale jejich průměrnou důležitost nemá smysl vykládat. "
                f"Přesné místo šumu závisí i na pozadí: s jiným pozadím se slabé atributy posunou a šum si "
                f"může vyměnit místo se sousedem, silné atributy zůstanou nahoře.")

    task = NoiseTask([], label="pořadí šumu:", decimals=0,
                     hint="Zkopírujte kód do nové buňky pod úlohou a spusťte ho. Pozadí musí mít stejné sloupce "
                          "jako data modelu, tedy i atribut <code>noise</code>. Pořadí počítejte od "
                          "nejdůležitějšího atributu (1. místo)." + _pre(NOISE_CODE))
    task.full_code = NOISE_CODE
    return task.show()


LEAK_CODE = '''rng = np.random.default_rng(SEED)
# atribut, který „ví“ výsledek: is_churn plus trochu šumu (jako údaj zapsaný až po odchodu zákazníka)
X_train_leak = X_train.assign(leak=y_train + rng.normal(0, 0.5, len(X_train)))
X_test_leak = data.X_te.assign(leak=data.y_te + rng.normal(0, 0.5, len(data.X_te)))
model_leak = HistGradientBoostingClassifier(max_depth=settings["hloubka"], early_stopping=True,
                                            random_state=SEED).fit(X_train_leak, y_train)
print("PR-AUC:", average_precision_score(data.y_te, model_leak.predict_proba(X_test_leak)[:, 1]))

explainer_leak = shap.TreeExplainer(model_leak, data=X_train_leak.sample(100, random_state=SEED))
shap_leak = explainer_leak(X_test_leak.iloc[:2_000])
importance_leak = pd.Series(np.abs(shap_leak.values).mean(axis=0), index=X_test_leak.columns)
print("podíl atributu leak na celkové důležitosti (%):", 100 * importance_leak["leak"] / importance_leak.sum())
shap.plots.beeswarm(shap_leak)'''


def task_leak_check(model, data, X_train, y_train):
    """Úloha 6.3.b: atribut, který prozrazuje výsledek (leakage): PR-AUC a jeho podíl na důležitosti.
    Správné odpovědi si úloha spočítá na pozadí stejným postupem (přesné SHAP hodnoty, chvíli to trvá)."""
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score

    def compute():
        rng = np.random.default_rng(SEED)
        Xt = X_train.assign(leak=y_train + rng.normal(0, 0.5, len(X_train)))
        Xe = data.X_te.assign(leak=data.y_te + rng.normal(0, 0.5, len(data.X_te)))
        m = clone(model).fit(Xt, y_train)
        pr = float(average_precision_score(data.y_te, m.predict_proba(Xe)[:, 1]))
        bg = Xt.sample(100, random_state=SEED)
        S = np.array([exact_shap(m, Xe.iloc[i].to_numpy(), bg)[0] for i in range(2000)])
        imp = pd.Series(np.abs(S).mean(axis=0), index=Xe.columns)
        return pr, float(100 * imp["leak"] / imp.sum()), imp.sort_values(ascending=False).index[1]

    job = _Background(compute)
    pr_old = float(average_precision_score(data.y_te, model.predict_proba(data.X_te)[:, 1]))

    class LeakTask(_CodeNumbers):
        def _evaluate(self, value):
            if any(v is None for v in value):
                return "chybí"
            if not job.ready():
                return "počítá"
            pr, share, second = job.get()
            self.answer = (pr, share)
            self.parts = [f"PR-AUC vyskočilo z {_c(pr_old, 3)} na <b>{_c(pr, 3)}</b>.",
                          f"Atribut leak má <b>{_c(share, 2)} %</b> celkové důležitosti, víc než všech osm "
                          f"ostatních dohromady (druhý je {second})." if share > 50 else
                          f"Atribut leak má <b>{_c(share, 2)} %</b> celkové důležitosti (druhý je {second})."]
            return super()._evaluate(value)

        def _is_correct(self, i, v):
            return abs(v - self.answer[i]) <= (0.002 if i == 0 else 1.0)

        def _message(self, verdict):
            if verdict == "počítá":
                return (f"<b style='color:{NEAR}'>Úloha si správnou odpověď ještě počítá na pozadí</b> (trénuje "
                        f"stejný model jako vy a počítá SHAP hodnoty pro 2 000 zákazníků). Zkuste to za chvíli "
                        f"znovu.")
            return super()._message(verdict)

    task = LeakTask((0, 0), ["PR-AUC s atributem leak", "podíl leak na důležitosti (%)"], decimals=(3, 2),
                    field_feedback=[[(_near(pr_old, 0.002), "To je PR-AUC původního modelu z kapitoly 1. Spusťte kód "
                                                            "s atributem leak.")],
                                    [((0, 1), "To je podíl v desetinném tvaru. Převeďte ho na procenta.")]],
                    hint="Zkopírujte kód do nové buňky pod úlohou a spusťte ho. Výpočet SHAP hodnot trvá několik "
                         "sekund." + _pre(LEAK_CODE),
                    solution="Model s takovým atributem vypadá na historických datech skvěle, ale v provozu selže, "
                             "protože hodnotu atributu v době předpovědi ještě nemáme. Takovému atributu se říká "
                             "<b>leakage</b> (únik informace), třeba počet dní bez platby po konci předplatného "
                             "(Kaufman et al., 2012). Samotné vysoké PR-AUC by vypadalo jako úspěch. SHAP takový únik "
                             "neodhalí sám, ale ukáže, na čem model stojí. Když jeden atribut přebije všechny ostatní, "
                             "je to signál ověřit, kdy a jak jeho hodnota vzniká.")
    task.full_code = LEAK_CODE
    return task.show()
