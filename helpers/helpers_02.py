"""Pomůcky k notebooku 02_feature_selection.ipynb (výběr atributů).

Korelace a VIF, Cramérovo V, filtrační a wrapper metody, LASSO, výběr kombinace atributů a úlohy
notebooku 2. Společné funkce jsou v helpers_common.py.
"""
import json
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import HTML, display
from scipy.stats import chi2_contingency
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from helpers_common import (
    CATEGORICAL_FEATURES,
    MIN_CATEGORY_SHARE,
    RESULTS_DIR,
    SEED,
    SELECTED_FEATURES_FILE,
    TARGET,
    THRESHOLD,
    ChoiceTask,
    ChoicesTask,
    GuidedTask,
    NumbersTask,
    _c,
    fmt_number,
    fmt_percent,
    prepare_split,
    training_sample,
)

__all__ = [
    "use_data",
    "plot_correlation_matrix",
    "plot_cramers_v",
    "compute_vif",
    "cramers_v",
    "compute_cramers_v",
    "SELECTION_SAMPLE_SIZE",
    "prepare_selection_data",
    "compute_chi2",
    "WRAPPER_MODELS",
    "N_BOOTSTRAP",
    "standard_error",
    "wrapper_result",
    "forward_selection",
    "forward_selection_steps",
    "backward_elimination",
    "backward_elimination_steps",
    "rfe",
    "plot_wrapper_curves",
    "jaccard_index",
    "C_VALUES",
    "l1_path",
    "COMBINATIONS_FILE",
    "CombinationSelector",
    "MODEL_COLORS",
    "show_combination_selector",
    "EVALUATION_MODELS",
    "evaluate_models",
    "confusion_matrix_table",
    "save_selected_features",
    "LASSO_C_VALUES",
    "lasso_path",
    "LassoTool",
    "show_lasso_tool",
    "task_lasso_dropout",
    "task_forward_last_paid",
    "task_count_models",
    "task_greedy_abc",
    "task_strongest_pair",
    "task_cramer_reason",
    "task_vif_by_hand",
    "task_vif_stepwise",
    "task_mi_hidden",
    "task_anova_eta",
]


_DF = None        # tabulka načtená v notebooku (viz pouzij_data)


def use_data(df):
    """Funkce v tomto souboru budou pracovat se stejnou tabulkou jako notebook.

    Díky tomu se 240 MB velký CSV soubor nenačítá dvakrát.
    """
    global _DF
    _DF = df


def plot_correlation_matrix(korelace, threshold_=0.7, symbol="r", nazev="Spearmanova korelace číselných atributů",
                            from_zero=False, height_=800, width_=900):
    """Barevná matice vztahů dvojic atributů; dvojice nad prahem jsou zvýrazněné rámečkem.

    Pro korelaci (−1 až 1) dvoubarevná škála, pro Cramérovo V (0 až 1) stačí od_nuly=True a jedna barva.
    """
    names_ = list(korelace.columns)
    values_ = korelace.to_numpy(dtype=float)
    # popisek po najetí myší: tři desetinná místa s desetinnou čárkou (v políčkách stačí dvě)
    exactly = np.vectorize(lambda v: "nelze spočítat" if np.isnan(v) else _c(v, 3))(values_)
    in_fields = np.vectorize(lambda v: "" if np.isnan(v) else _c(v, 2))(values_)
    fig = go.Figure(go.Heatmap(
        z=values_, x=names_, y=names_,
        zmin=0 if from_zero else -1, zmax=1, colorscale="Blues" if from_zero else "RdBu_r",
        text=in_fields, texttemplate="%{text}", textfont_size=9 if len(names_) > 8 else 13,
        customdata=exactly,
        hovertemplate=f"%{{y}} × %{{x}}<br>{symbol} = %{{customdata}}<extra></extra>",
        colorbar=dict(title=symbol),
    ))
    for i in range(len(names_)):          # rámeček kolem silných dvojic
        for j in range(len(names_)):
            if i != j and abs(values_[i, j]) >= threshold_:
                fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                              line=dict(color="black", width=2))
    sign_ = symbol if from_zero else f"|{symbol}|"
    fig.update_layout(
        title=f"{nazev} (rámeček: {sign_} ≥ {str(threshold_).replace('.', ',')})",
        yaxis_autorange="reversed",
        xaxis=dict(tickangle=-45, fixedrange=True), yaxis_fixedrange=True,
        template="plotly_white", height=height_, width=width_,
    )
    fig.show(config={"scrollZoom": False, "displayModeBar": False})


def plot_cramers_v(cramer, threshold_):
    """Matice Cramérova V jako barevná tabulka; dvojice s V ≥ prah jsou zvýrazněné rámečkem."""
    plot_correlation_matrix(cramer, threshold_=threshold_, symbol="V", nazev="Cramérovo V kategorických atributů",
                            from_zero=True, height_=450, width_=550)


def compute_vif(X):
    """VIF každého atributu: jak dobře ho lze dopočítat z ostatních atributů dohromady.

    Pro každý atribut spočítáme lineární regresi z ostatních atributů. R² říká, jakou
    část atributu ostatní vysvětlí (1 = dá se dopočítat úplně), a VIF = 1 / (1 − R²).
    """
    Z = ((X - X.mean()) / X.std()).to_numpy()
    vysledky = {}
    for j, nazev in enumerate(X.columns):
        y = Z[:, j]
        others_ = np.delete(Z, j, axis=1)
        coef, *_ = np.linalg.lstsq(others_, y, rcond=None)
        r2 = 1 - ((y - others_ @ coef) ** 2).sum() / (y ** 2).sum()
        vysledky[nazev] = (r2, np.inf if r2 > 1 - 1e-9 else 1 / (1 - r2))
    vif = pd.DataFrame.from_dict(vysledky, orient="index",
                                 columns=["R² (dopočitatelnost z ostatních)", "VIF"])
    vif["R² (dopočitatelnost z ostatních)"] = vif["R² (dopočitatelnost z ostatních)"].round(3)
    vif["VIF"] = vif["VIF"].round(1)
    return vif.sort_values("VIF", ascending=False)


def cramers_v(a, b):
    """Síla vztahu dvou kategorických veličin (0 = žádný, 1 = jedna určuje druhou)."""
    tabulka = pd.crosstab(a, b)
    chi2_stat = chi2_contingency(tabulka, correction=False)[0]
    n = tabulka.to_numpy().sum()
    k = min(tabulka.shape) - 1
    return float(np.sqrt(chi2_stat / (n * k))) if k > 0 else 0.0


def compute_cramers_v(df, atributy):
    """Matice Cramérova V pro dvojice kategorických atributů."""
    matice = pd.DataFrame(1.0, index=atributy, columns=atributy)
    for i, a in enumerate(atributy):
        for b in atributy[i + 1:]:
            matice.loc[a, b] = matice.loc[b, a] = cramers_v(df[a], df[b])
    return matice.round(3)


SELECTION_SAMPLE_SIZE = 50_000   # velikost trénovacího vzorku (ověřeno bisekcí: scripts/sample_size_notebook2.py)


def prepare_selection_data(df, atributy, kategoricke, n=SELECTION_SAMPLE_SIZE):
    """Stratifikovaný trénovací, validační a testovací vzorek a matice pro modely.

    - trénovací vzorek: na něm se modely učí,
    - validační vzorek: podle něj metody 2.4–2.7 vybírají atributy,
    - testovací vzorek: použije se jen jednou, na závěrečné vyhodnocení modelů (kapitola 3),

    - číselné atributy: chybějící hodnoty → 0,
    - kategorické atributy: one-hot kódování: každá kategorie s podílem aspoň 1 % dostane
      vlastní sloupec 0/1 (např. gender=male); vzácné kategorie zůstanou bez sloupce,
    - Z_* jsou standardizované matice pro logistickou regresi.
    Všechny metody ale hodnotí celé atributy: kategorický atribut je vybraný, pokud metoda
    ponechá aspoň jeden z jeho sloupců.
    """
    y = df[TARGET].astype(int)
    # stejné rozdělení jako ve všech notebookech (prepare_data v helpers_common.py): testovací
    # a validační vzorek po 100 000 zákazníků, trénovací vzorek ze zbylého zásobníku
    split = prepare_split(df)
    idx_te, idx_va = split.idx_te, split.idx_va
    idx_tr = training_sample(split, n)

    numeric_features = [a for a in atributy if a not in kategoricke]
    categories = {}
    for k in kategoricke:
        shares_ = df[k].value_counts(normalize=True)
        categories[k] = list(shares_[shares_ >= MIN_CATEGORY_SHARE].index)

    def matice(idx):
        casti = df.iloc[idx]
        X = casti[numeric_features].fillna(0).astype(float)
        for k in kategoricke:
            for value_ in categories[k]:
                X[f"{k}={value_}"] = (casti[k] == value_).astype(float)
        return X.reset_index(drop=True)

    X_tr, X_va, X_te = matice(idx_tr), matice(idx_va), matice(idx_te)
    column_map_ = {s: (s.split("=")[0] if "=" in s else s) for s in X_tr.columns}
    scaler = StandardScaler().fit(X_tr)
    data = SimpleNamespace(
        atributy=list(atributy), numeric_features=numeric_features, kategoricke=list(kategoricke),
        surova_tr=df.iloc[idx_tr][list(atributy)].reset_index(drop=True),
        X_tr=X_tr, X_va=X_va,
        Z_tr=pd.DataFrame(scaler.transform(X_tr), columns=X_tr.columns),
        Z_va=pd.DataFrame(scaler.transform(X_va), columns=X_va.columns),
        X_te=X_te, Z_te=pd.DataFrame(scaler.transform(X_te), columns=X_te.columns),
        y_tr=y.iloc[idx_tr].reset_index(drop=True), y_va=y.iloc[idx_va].reset_index(drop=True),
        y_te=y.iloc[idx_te].reset_index(drop=True),
        column_map_=column_map_,
        columns_={a: [s for s in X_tr.columns if column_map_[s] == a] for a in atributy},
        _skore_cache={},
    )
    # anglické názvy pro kód v notebooku
    data.features, data.numeric, data.categorical = data.atributy, data.numeric_features, data.kategoricke
    data.raw_tr, data.columns_of, data.column_map = data.surova_tr, data.columns_, data.column_map_
    print(f"Trénovací vzorek: {fmt_number(n)}, validační: {fmt_number(len(idx_va))}, testovací: {fmt_number(len(idx_te))} zákazníků "
          f"(všechny stratifikované, churn {fmt_percent(data.y_tr.mean())}).")
    print(f"{len(atributy)} atributů ({len(numeric_features)} číselných, {len(kategoricke)} kategorických) "
          f"→ {X_tr.shape[1]} sloupců po one-hot kódování.")
    return data


def _columns(data, atributy):
    return [s for a in atributy for s in data.columns_[a]]


def _score(data, model, atributy, standardizovat):
    """Natrénuje model na vybraných atributech a vrátí PR-AUC na validačním vzorku a model."""
    columns_ = _columns(data, atributy)
    A, B = (data.Z_tr, data.Z_va) if standardizovat else (data.X_tr, data.X_va)
    m = model().fit(A[columns_], data.y_tr)
    return average_precision_score(data.y_va, m.predict_proba(B[columns_])[:, 1]), m, columns_


def _gb_arbiter():
    return HistGradientBoostingClassifier(early_stopping=True, random_state=SEED)


def compute_chi2(data, atributy):
    """Chí-kvadrát test nezávislosti atributu a churnu + síla vztahu (Cramérovo V)."""
    radky = []
    for a in atributy:
        tabulka = pd.crosstab(data.surova_tr[a].fillna("chybí"), data.y_tr)
        stat, p, *_ = chi2_contingency(tabulka, correction=False)
        radky.append((a, tabulka.shape[0], stat, p, cramers_v(data.surova_tr[a].fillna("chybí"), data.y_tr)))
    return (pd.DataFrame(radky, columns=["atribut", "počet kategorií", "chí²", "p-hodnota", "Cramérovo V"])
            .set_index("atribut").sort_values("Cramérovo V", ascending=False)
            .round({"chí²": 1, "Cramérovo V": 3}))


def _lr():
    return LogisticRegression(max_iter=1000)


WRAPPER_MODELS = {   # název: (tvorba modelu, standardizovat vstupy?)
    "LR": (_lr, True),
    "DT": (lambda: DecisionTreeClassifier(min_samples_leaf=50, random_state=SEED), False),
    "RF": (lambda: RandomForestClassifier(n_estimators=50, min_samples_leaf=5, n_jobs=-1, random_state=SEED), False),
    "GB": (lambda: GradientBoostingClassifier(n_estimators=50, max_depth=3, subsample=0.5, random_state=SEED), False),
}


N_BOOTSTRAP = 300   # kolikrát převzorkujeme validační vzorek při odhadu směrodatné chyby


def standard_error(y, probabilities, opakovani=N_BOOTSTRAP):
    """Směrodatná chyba PR-AUC odhadnutá bootstrapem: validační vzorek se opakovaně
    náhodně převzorkuje (s opakováním) a sleduje se, jak moc PR-AUC kolísá."""
    y, p = np.asarray(y), np.asarray(probabilities)
    rng = np.random.default_rng(SEED)
    values_ = []
    for _ in range(opakovani):
        i = rng.integers(0, len(y), len(y))
        values_.append(average_precision_score(y[i], p[i]))
    return float(np.std(values_))


def _pick_from_curve(historie, se):
    """Pravidlo jedné směrodatné chyby: nejmenší sada, jejíž PR-AUC je od nejlepšího
    horší nejvýš o jednu směrodatnou chybu. Vrací (vybraná sada, hranice)."""
    hranice = historie["PR-AUC"].max() - se
    suitable = historie[historie["PR-AUC"] >= hranice]
    return suitable.sort_values("počet atributů").iloc[0]["sada"], hranice


def _stepwise_selection(data, direction, model="LR", start_=None):
    """Dopředná selekce / zpětná eliminace celých atributů se zvoleným modelem.

    zacatek = atribut, kterým dopředná selekce povinně začne (jinak si první vybere sama).
    Výsledky všech kandidátů v každém kroku se uloží do historie.attrs["kandidati"].
    """
    building, standardizovat = WRAPPER_MODELS[model]
    vybrane = [] if direction == "dopredu" else list(data.atributy)
    remains = list(data.atributy) if direction == "dopredu" else []
    radky, all_steps = [], []
    if direction == "dozadu":
        radky.append((len(vybrane), _score(data, building, vybrane, standardizovat)[0], "–", list(vybrane)))
    if direction == "dopredu" and start_:
        skore = _score(data, building, [start_], standardizovat)[0]
        vybrane.append(start_); remains.remove(start_)
        radky.append((1, skore, start_, list(vybrane)))
        all_steps.append({start_: skore})
    while (remains if direction == "dopredu" else len(vybrane) > 1):
        if direction == "dopredu":
            kandidati = {a: _score(data, building, vybrane + [a], standardizovat)[0] for a in remains}
            a = max(kandidati, key=kandidati.get)     # přidáme atribut, se kterým je model nejlepší
            vybrane.append(a); remains.remove(a)
        else:
            kandidati = {a: _score(data, building, [x for x in vybrane if x != a], standardizovat)[0] for a in vybrane}
            a = max(kandidati, key=kandidati.get)     # odebereme atribut, bez kterého je model nejlepší
            vybrane.remove(a)
        all_steps.append(kandidati)
        radky.append((len(vybrane), kandidati[a], a, list(vybrane)))
    historie = pd.DataFrame(radky, columns=["počet atributů", "PR-AUC", "změna", "sada"])
    historie.attrs["kandidati"] = all_steps
    return historie


def _rfe(data, model):
    """RFE nad celými atributy: natrénuj, odeber atribut s nejmenší důležitostí, opakuj."""
    building, standardizovat = WRAPPER_MODELS[model]
    atributy, radky = list(data.atributy), []
    while atributy:
        skore, m, columns_ = _score(data, building, atributy, standardizovat)
        weight = np.abs(m.coef_[0]) if hasattr(m, "coef_") else m.feature_importances_
        importance = pd.Series(weight, index=columns_).groupby(lambda s: data.column_map_[s]).sum()
        weakest = importance.idxmin()
        radky.append((len(atributy), skore, weakest, list(atributy)))
        atributy.remove(weakest)
    return pd.DataFrame(radky, columns=["počet atributů", "PR-AUC", "změna", "sada"])


def _launch(nazev, task_widget, data, model):
    t = time.time()
    historie = task_widget()
    cas = time.time() - t
    # směrodatná chyba PR-AUC nejlepší sady na křivce
    building, standardizovat = WRAPPER_MODELS[model]
    best_set = historie.loc[historie["PR-AUC"].idxmax(), "sada"]
    _, m, columns_ = _score(data, building, best_set, standardizovat)
    B = data.Z_va if standardizovat else data.X_va
    se = standard_error(data.y_va, m.predict_proba(B[columns_])[:, 1])
    vybrane, hranice = _pick_from_curve(historie, se)
    v = SimpleNamespace(historie=historie, vybrane=vybrane, se=se, hranice=hranice, cas=cas)
    print(f"{nazev:<24} hotovo za {cas:6.1f} s, směrodatná chyba {_c(se)}, vybráno {len(vybrane)} atributů",
          flush=True)
    return v


def wrapper_result(data, history, model, name, seconds=float("nan")):
    """Z historie wrapper metody (počet atributů, PR-AUC, změna, sada) spočítá směrodatnou chybu
    nejlepší sady a vybere sadu pravidlem jedné směrodatné chyby."""
    building, standardizovat = WRAPPER_MODELS[model]
    best_set = history.loc[history["PR-AUC"].idxmax(), "sada"]
    _, m, columns_ = _score(data, building, best_set, standardizovat)
    B = data.Z_va if standardizovat else data.X_va
    se = standard_error(data.y_va, m.predict_proba(B[columns_])[:, 1])
    vybrane, hranice = _pick_from_curve(history, se)
    print(f"{name:<24} {seconds:6.1f} s, směrodatná chyba {_c(se)}, vybráno {len(vybrane)} atributů", flush=True)
    return SimpleNamespace(historie=history, vybrane=vybrane, se=se, hranice=hranice, cas=seconds)


def forward_selection(data, model="LR", start_=None):
    """Dopředná selekce: začne bez atributů a v každém kroku přidá ten, se kterým je model nejlepší.
    Se zacatek="atribut" povinně začne tímto atributem a dál pokračuje sama."""
    nazev = f"dopředná selekce ({model})" + (f", začátek {start_}" if start_ else "")
    return _launch(nazev, lambda: _stepwise_selection(data, "dopredu", model, start_), data, model)


def forward_selection_steps(vysledek, steps_=2, best_ones=5):
    """Tabulka kandidátů v prvních krocích dopředné selekce: PR-AUC modelu po přidání každého
    kandidáta; vybere se ten nejlepší (první řádek každého kroku)."""
    tables = []
    for krok, kandidati in enumerate(vysledek.historie.attrs["kandidati"][:steps_], start=1):
        s = pd.Series(kandidati).sort_values(ascending=False).head(best_ones)
        tables.append(pd.DataFrame({"krok": krok, "kandidát": s.index, "PR-AUC": s.values.round(3),
                                     "vybrán": ["✔"] + [""] * (len(s) - 1)}))
    return pd.concat(tables).set_index(["krok", "kandidát"])


def backward_elimination(data, model="LR"):
    """Zpětná eliminace: začne se všemi atributy a v každém kroku odebere ten, bez kterého je model nejlepší."""
    return _launch(f"zpětná eliminace ({model})", lambda: _stepwise_selection(data, "dozadu", model), data, model)


def backward_elimination_steps(vysledek, steps_=2, best_ones=5):
    """Tabulka kandidátů v prvních krocích zpětné eliminace: PR-AUC modelu po odebrání každého
    kandidáta; odebere se ten, bez kterého je model nejlepší (první řádek každého kroku)."""
    tables = []
    for krok, kandidati in enumerate(vysledek.historie.attrs["kandidati"][:steps_], start=1):
        s = pd.Series(kandidati).sort_values(ascending=False).head(best_ones)
        tables.append(pd.DataFrame({"krok": krok, "kandidát": s.index, "PR-AUC bez atributu": s.values.round(3),
                                     "odebrán": ["✔"] + [""] * (len(s) - 1)}))
    return pd.concat(tables).set_index(["krok", "kandidát"])


def rfe(data, model):
    """RFE: natrénuje model, odebere atribut s nejmenší důležitostí podle modelu a opakuje."""
    return _launch(f"RFE ({model})", lambda: _rfe(data, model), data, model)


def plot_wrapper_curves(vysledky, heading="Wrapper metody: výkon modelu podle počtu atributů"):
    """Každá metoda ve vlastním grafu: PR-AUC podle počtu atributů. Červený bod = vybraná sada,
    přerušovaná čára = nejlepší výsledek minus jedna směrodatná chyba (hranice pro výběr)."""
    from plotly.subplots import make_subplots
    if not isinstance(vysledky, dict):
        vysledky = {"": vysledky}
    names_ = list(vysledky)
    n_columns = 1 if len(names_) == 1 else (2 if len(names_) <= 4 else 3)
    rows_ = -(-len(names_) // n_columns)
    titles = []
    for nazev in names_:
        v = vysledky[nazev]
        h = v.historie
        skore = h.loc[h["počet atributů"] == len(v.vybrane), "PR-AUC"].iloc[0]
        titles.append(f"{nazev}<br>vybráno {len(v.vybrane)} atributů, PR-AUC {_c(skore)}".lstrip("<br>"))
    fig = make_subplots(rows=rows_, cols=n_columns, subplot_titles=titles, shared_yaxes=True,
                        horizontal_spacing=0.04, vertical_spacing=0.16 if rows_ > 1 else 0.1)
    all_items = pd.concat([v.historie["PR-AUC"] for v in vysledky.values()])
    value_range = [all_items.min() - 0.02, all_items.max() + 0.02]
    for i, nazev in enumerate(names_):
        r, s = i // n_columns + 1, i % n_columns + 1
        v = vysledky[nazev]
        h = v.historie.sort_values("počet atributů")
        k = len(v.vybrane)
        fig.add_trace(go.Scatter(x=h["počet atributů"], y=h["PR-AUC"], mode="lines+markers", marker_size=5,
                                 line_color="#4c78a8", customdata=h["změna"], showlegend=False,
                                 hovertemplate="%{x} atributů: PR-AUC %{y:.3f}<br>změna: %{customdata}<extra></extra>"),
                      row=r, col=s)
        fig.add_hline(y=v.hranice, line_dash="dash", line_color="#999", line_width=1, row=r, col=s)
        fig.add_trace(go.Scatter(x=[k], y=h.loc[h["počet atributů"] == k, "PR-AUC"], mode="markers",
                                 marker=dict(size=12, color="#d62728"), showlegend=False,
                                 hovertemplate=f"vybraná sada: {k} atributů<extra></extra>"), row=r, col=s)
    fig.update_xaxes(title_text="počet atributů", range=[0, len(vysledky[names_[0]].historie) + 1], fixedrange=True)
    fig.update_yaxes(range=value_range, fixedrange=True)
    fig.update_yaxes(title_text="PR-AUC (validace)", col=1)
    fig.update_layout(title=heading, template="plotly_white", height=330 * rows_ + 80,
                      margin=dict(t=110 if rows_ == 1 else 120))
    fig.show(config={"scrollZoom": False, "displayModeBar": False})


def jaccard_index(a, b):
    """Podíl společných atributů ze všech atributů obou sad (1 = stejné sady, 0 = nic společného)."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


C_VALUES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 1.0)


def l1_path(data, c_list=C_VALUES):
    """L1 logistická regrese při různé síle regularizace (menší C = silnější regularizace)."""
    radky = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # novější scikit-learn varuje před parametrem penalty
        for C in c_list:
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000, random_state=SEED)
            m.fit(data.Z_tr, data.y_tr)
            nonzero = [s for s, w in zip(data.Z_tr.columns, m.coef_[0]) if abs(w) > 1e-6]
            atributy = [a for a in data.atributy if any(data.column_map_[s] == a for s in nonzero)]
            p = m.predict_proba(data.Z_va)[:, 1]
            skore = average_precision_score(data.y_va, p)
            if not radky or skore > max(r[2] for r in radky):
                p_best = p                      # předpovědi nejlepšího modelu (pro směrodatnou chybu)
            radky.append((C, len(atributy), skore, atributy))
    tabulka = pd.DataFrame(radky, columns=["C", "počet atributů", "PR-AUC", "sada"])
    se = standard_error(data.y_va, p_best)
    vybrane, hranice = _pick_from_curve(tabulka, se)
    tabulka.attrs.update(se=se, hranice=hranice)
    return tabulka, vybrane


COMBINATIONS_FILE = RESULTS_DIR / "precompute_combinations.json"


class CombinationSelector:
    """Interaktivní okno: student poskládá postup výběru atributů ze tří kroků
    (metody hledání duplicit, rozhodčí metoda, ořez) a hned vidí výslednou sadu.

    Nic se netrénuje, výsledky všech kombinací spočítal předem skript precompute_combinations.py
    a uložil je do souboru precompute_combinations.json. Tabulka modelů, křivky precision–recall
    a matice záměn (část 3 notebooku) se při změně volby přepíšou samy.
    """

    def __init__(self, path_=COMBINATIONS_FILE):
        self.path_ = Path(path_)
        text = self.path_.read_text(encoding="utf-8") if self.path_.exists() else None
        if text is not None:
            if "regularizace (2.7)" in text:   # předpočet z doby před přečíslováním kapitol notebooku 2
                for old_values, new_ in (("(2.5)", "(2.4)"), ("(2.6)", "(2.5)"), ("(2.7)", "(2.6)")):
                    text = text.replace(old_values, new_)
        self.state_ = json.loads(text) if text is not None else None
        self._widgets = None      # ovládací prvky (až po zobrazení)
        self._posluchaci = {}   # výstupy části 3, které se při změně volby překreslí (klíč = druh výstupu)

    # --- čtení výsledků ---

    def _missing_file(self):
        if self.state_ is None:
            print(f"Soubor {self.path_.name} nebyl nalezen. Vytvoříte ho příkazem "
                  f"„python scripts/precompute_combinations.py“ v hlavní složce projektu (výpočet trvá delší dobu).")
        return self.state_ is None

    def _id(self):
        if self._widgets is None:
            return self.state_["meta"]["vychozi"]
        corr_box, lineage_box, vif, metoda, trim = (p.value for p in self._widgets)
        return f"{int(corr_box)}{int(lineage_box)}{int(vif)}|{metoda}|{int(trim)}"

    def _combination(self):
        return self.state_["kombinace"].get(self._id())

    def _feature_set(self, set_id):
        return self.state_["sady"].get(set_id)

    def _combination_or_default(self, default):
        if self.state_ is None:
            return None
        return self.state_["kombinace"].get(self.state_["meta"]["vychozi"]) if default else self._combination()

    def final_features(self, default=False):
        """Atributy, které zůstávají po zvolené kombinaci metod (vychozi=True: po výchozí kombinaci)."""
        k = self._combination_or_default(default)
        return k["sada"].split("|") if k else []

    def dropped(self, default=False):
        """Vyřazené atributy zvolené (vychozi=True: výchozí) kombinace: {atribut: důvod}."""
        k = self._combination_or_default(default)
        return {v["atribut"]: f"{v['krok']}: {v['duvod']}" for v in k["vyrazene"]} if k else {}

    # --- okno s volbou ---

    def show(self):
        if self._missing_file():
            return
        import ipywidgets as w

        meta, metody = self.state_["meta"], self.state_["metody"]
        default_method = meta["vychozi"].split("|")[1]
        if _DF is not None and len(_DF) != meta["otisk"]["pocet_radku"]:
            print(f"Pozor: soubor {self.path_.name} vznikl z jiných dat ({fmt_number(meta['otisk']['pocet_radku'])} "
                  f"záznamů). Spusťte znovu scripts/precompute_combinations.py --znovu.")
        if not meta.get("hotovo"):
            print(f"Pozor: předpočet v souboru {self.path_.name} není dokončený, některé kombinace chybí.")

        width_ = w.Layout(width="auto")
        corr_box = w.Checkbox(value=True, description="korelace a Cramérovo V (2.1)", indent=False, layout=width_)
        lineage_box = w.Checkbox(value=True, description="rodokmen (2.3)", indent=False, layout=width_)
        vif = w.Checkbox(value=True, description="VIF (2.2), až po dvojicích", indent=False, layout=width_)
        metoda = w.Dropdown(
            options=[(m["nazev"] + (" (výchozí)" if k == default_method else ""), k) for k, m in metody.items()],
            value=default_method, layout=w.Layout(width="95%"))
        trim = w.Checkbox(value=True, description="odříznout atributy s malým přínosem", indent=False, layout=width_)
        self._widgets = (corr_box, lineage_box, vif, metoda, trim)
        self._hint_box, self._result_of = w.HTML(), w.HTML()

        def frame(heading, content, hint_text):
            box = w.VBox([w.HTML(f"<b>{heading}</b>"), *content,
                          hint_text if isinstance(hint_text, w.HTML) else
                          w.HTML(f"<span style='font-size:85%;opacity:.75;line-height:1.3'>{hint_text}</span>")],
                         layout=w.Layout(border="1px solid rgba(128,128,128,.4)", padding="8px 12px",
                                         margin="0 8px 8px 0", width="33%"))
            box.add_class("ramecek-vyber")   # zaoblené rohy jako u ostatních rámečků pomůcky (styl níže)
            return box

        window_ = w.VBox([
            w.HTML("<style>.ramecek-vyber {border-radius: 6px;}</style>"),
            w.HBox([
                frame("1. Odstranění duplicit", [corr_box, lineage_box, vif],
                        "Z každé dvojice (skupiny) zůstane atribut, který je výš v pořadí rozhodčí metody."),
                frame("2. Rozhodčí metoda", [metoda], self._hint_box),
                frame("3. Ořez", [trim],
                        "Prvních 1, 2, 3… atributů podle pořadí. Každou sadu ohodnotí gradient boosting "
                        "na validačním vzorku a pravidlo jedné směrodatné chyby vybere nejmenší dostatečnou."),
            ]),
            self._result_of,
        ])
        for widget in self._widgets:
            widget.observe(lambda _: self._on_change(), names="value")
        self._on_change()
        display(window_)

    def _on_change(self):
        metoda = self.state_["metody"][self._widgets[3].value]
        self._hint_box.value = f"<span style='font-size:85%;opacity:.75;line-height:1.3'>{metoda['popis']}</span>"
        self._result_of.value = self._html()
        for refresh in list(self._outputs().values()):
            refresh()

    def _choice_description(self):
        """Krátký popis právě zvolené kombinace (zobrazuje se nad výstupy části 3)."""
        k, m, o = self._id().split("|")
        sign_ = lambda x: "✔" if x == "1" else "✘"
        return (f"korelace {sign_(k[0])} · rodokmen {sign_(k[1])} · VIF {sign_(k[2])} · "
                f"rozhodčí metoda: {self.state_['metody'][m]['nazev']} · ořez {sign_(o)}")

    def _html(self):
        k = self._combination()
        if k is None:
            return "<i>Tato kombinace v souboru s předpočtem zatím není.</i>"
        poradi = self.state_["metody"][self._id().split("|")[1]]["poradi"]
        sada = sorted(k["sada"].split("|"), key=poradi.index)   # od nejdůležitějšího podle rozhodčí metody
        s = self._feature_set(k["sada"])
        default = self.state_["kombinace"].get(self.state_["meta"]["vychozi"])
        frame = "border:1px solid rgba(128,128,128,.4);border-radius:6px;padding:6px 12px;margin:0 8px 8px 0"
        badge = ("display:inline-block;padding:1px 8px;margin:2px 4px 2px 0;border-radius:4px;"
                  "background:rgba(42,120,214,.15);font-family:monospace;font-size:90%")

        def tiles(value_, popis):
            return (f"<div style='{frame};flex:1'><div style='font-size:130%'><b>{value_}</b></div>"
                    f"<div style='font-size:85%;opacity:.75'>{popis}</div></div>")

        performance = f"{_c(s['validace']['pr_auc'])} ± {_c(s['validace']['se'])}" if s else "–"
        if default is None:
            agreement, difference = "–", ""
        elif default["sada"] == k["sada"]:
            agreement, difference = "stejná sada", ""
        else:
            ref = default["sada"].split("|")
            extra_, missing_list = [a for a in sada if a not in ref], [a for a in ref if a not in sada]
            agreement = "jiná sada"
            difference = ("<div style='font-size:90%;margin-top:4px'>Proti výchozí kombinaci navíc: "
                      + (", ".join(f"<code>{a}</code>" for a in extra_) or "nic") + ". Chybí: "
                      + (", ".join(f"<code>{a}</code>" for a in missing_list) or "nic") + ".</div>")
        html = ("<div style='display:flex'>"
                + tiles(len(sada), "atributů ve výsledné sadě")
                + tiles(performance, "PR-AUC gradient boostingu na validačním vzorku ± směrodatná chyba")
                + tiles(agreement, "ve srovnání s výchozí kombinací")
                + "</div>")
        if k["krivka"]:
            k_max, best_one = max(k["krivka"], key=lambda b: b[1])
            html += (f"<div style='font-size:90%;margin-bottom:8px'>Ořez: nejvyšší PR-AUC {_c(best_one)} má prvních "
                     f"{k_max} atributů, hranice (nejvyšší − směrodatná chyba {_c(k['se'])}) je {_c(k['hranice'])} "
                     f"→ stačí prvních {len(sada)}.</div>")
        html += (f"<div style='{frame}'><b>Výsledná sada</b> "
                 f"<span style='font-size:85%;opacity:.75'>(v pořadí rozhodčí metody)</span><br>"
                 + "".join(f"<span style='{badge}'>{a}</span>" for a in sada) + difference + "</div>")
        cell_style = "padding:3px 8px;border-bottom:1px solid rgba(128,128,128,.25);text-align:left;vertical-align:top"
        radky = "".join(f"<tr><td style='{cell_style};font-family:monospace'>{v['atribut']}</td>"
                        f"<td style='{cell_style}'>{v['krok']}</td><td style='{cell_style}'>{v['duvod']}</td></tr>"
                        for v in k["vyrazene"])
        html += (f"<div style='{frame}'><b>Vyřazené atributy ({len(k['vyrazene'])})</b>"
                 + (f"<table style='border-collapse:collapse;font-size:90%;margin-top:4px'>"
                    f"<tr><th style='{cell_style}'>atribut</th><th style='{cell_style}'>krok</th>"
                    f"<th style='{cell_style}'>důvod</th></tr>{radky}</table>" if radky else
                    "<br><span style='font-size:90%'>žádné</span>")
                 + "</div>")
        return html

    # --- výstupy pro část 3 (mění se spolu s volbou) ---

    def _outputs(self):
        """Výstupy části 3, které se překreslují. (Objekt vytvořený starší verzí pomocných souborů měl
        místo slovníku seznam: po automatickém načtení změn v souboru se nahradí prázdným slovníkem.)"""
        if not isinstance(getattr(self, "_posluchaci", None), dict):
            self._posluchaci = {}
        return self._posluchaci

    def _attach(self, key_, html):
        """Zobrazí výstup pro část 3 a překreslí ho při každé změně volby.

        html() vrátí HTML (tabulku nebo graf jako obrázek SVG). Zapisuje se do jednoho widgetu HTML,
        jehož obsah se při změně přepíše, nic se nemaže ani nehromadí (spolehlivé i ve VS Code).
        Při opakovaném spuštění buňky nahradí nový výstup ten starý (klíč). Nad výstupem je uvedeno,
        pro kterou kombinaci platí; případná chyba se vypíše přímo do výstupu.
        """
        if self._missing_file():
            return

        def content():
            try:
                body_ = html()
            except Exception as chyba:   # chyba v překreslení se jinak ve VS Code ztratí
                body_ = f"<pre style='color:#c0392b'>Chyba při překreslení: {type(chyba).__name__}: {chyba}</pre>"
            return (f"<div style='font-size:85%;opacity:.7;margin-bottom:4px'>Zvolená kombinace (2.7): "
                    f"{self._choice_description()}</div>{body_}")

        try:
            import ipywidgets as w
        except ImportError:
            display(HTML(content()))
            return
        area = w.HTML()

        def refresh():
            area.value = content()

        self._outputs()[key_] = refresh
        refresh()
        display(area)

    def _chosen_set(self):
        k = self._combination()
        return self._feature_set(k["sada"]) if k else None

    _CHYBI_SADA = "<i>Pro tuto kombinaci nejsou v souboru s předpočtem výsledky modelů.</i>"

    def model_table(self):
        """Metriky modelů na testovacím vzorku: všechny atributy a sada zvolené kombinace."""
        def html():
            s = self._chosen_set()
            if s is None:
                return self._CHYBI_SADA
            all_ = self._feature_set(self.state_["meta"].get("vsechny_atributy", ""))
            radky = {}
            for nazev, sada in (("všechny atributy", all_), ("zvolená kombinace (2.7)", s)):
                for model, m in (sada["modely"].items() if sada else ()):
                    radky[(nazev, model)] = {"počet atributů": len(sada["atributy"]), **m["metriky"]}
            tabulka = pd.DataFrame.from_dict(radky, orient="index")
            tabulka.index.names = ["sada", "model"]
            formats = {sl: (lambda x: f"{x:.1f}") if sl.startswith("čas") else (lambda x: f"{x:.3f}")
                       for sl in tabulka.columns if sl != "počet atributů"}
            return tabulka.to_html(formatters=formats, border=0)
        self._attach("tabulka", html)

    def pr_curves(self):
        """Křivky precision–recall modelů na testovacím vzorku pro sadu zvolené kombinace (obrázek SVG)."""
        def html():
            s = self._chosen_set()
            if s is None:
                return self._CHYBI_SADA
            matice = next(iter(s["modely"].values()))["matice"]
            curves = {f"{model} (PR-AUC {_c(m['metriky']['PR-AUC test'])})": m["precision"]
                      for model, m in s["modely"].items()}
            return _svg_pr_krivky(curves, churn_rate=(matice[2] + matice[3]) / sum(matice),
                                  heading=f"Křivky precision–recall na testovacím vzorku, zvolená kombinace "
                                         f"({len(s['atributy'])} atributů)")
        self._attach("pr_krivky", html)

    def confusion_matrix_table(self, model="gradient boosting"):
        """Matice záměn zvoleného modelu na testovacím vzorku (práh 0,5) pro sadu zvolené kombinace."""
        def html():
            s = self._chosen_set()
            if s is None or model not in s["modely"]:
                return self._CHYBI_SADA
            zz, zo, oz, oo = s["modely"][model]["matice"]
            tabulka = pd.DataFrame([[zz, zo], [oz, oo]], index=["skutečně zůstal", "skutečně odešel"],
                                   columns=["předpověď: zůstane", "předpověď: odejde"])
            return (tabulka.to_html(border=0) +
                    f"<p>{model}, {len(s['atributy'])} atributů: z {fmt_number(oz + oo)} odcházejících zákazníků model "
                    f"našel {fmt_number(oo)} (recall {fmt_percent(oo / (oz + oo), 0)}). Z {fmt_number(zo + oo)} označených "
                    f"opravdu odešlo {fmt_number(oo)} (precision {fmt_percent(oo / max(zo + oo, 1), 0)}).</p>")
        self._attach("matice_zamen", html)


MODEL_COLORS = ["#2a78d6", "#eb6834", "#2ca02c", "#9467bd"]   # pořadí: LR, DT, RF, GB


def _svg_pr_krivky(curves, churn_rate, heading, width_=720, height_=470):
    """Křivky precision–recall jako obrázek SVG. krivky = {popisek: precision v bodech recall 0…1}."""
    vl, vp, vh, vd = 70, 20, 50, 60          # okraje: vlevo, vpravo, nahoře, dole
    sx = lambda x: vl + x * (width_ - vl - vp)
    sy = lambda y: vh + (1.02 - y) / 1.02 * (height_ - vh - vd)
    casti = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width_}' height='{height_}' "
             f"style='font-family:sans-serif;font-size:13px;background:white'>",
             f"<text x='{width_ / 2}' y='24' text-anchor='middle' font-size='15'>{heading}</text>"]
    for t in np.linspace(0, 1, 6):            # mřížka a popisky os
        casti.append(f"<line x1='{sx(t)}' y1='{sy(0)}' x2='{sx(t)}' y2='{sy(1.02)}' stroke='#e5e5e5'/>")
        casti.append(f"<line x1='{sx(0)}' y1='{sy(t)}' x2='{sx(1)}' y2='{sy(t)}' stroke='#e5e5e5'/>")
        casti.append(f"<text x='{sx(t)}' y='{sy(0) + 18}' text-anchor='middle' fill='#555'>{_c(t, 1)}</text>")
        casti.append(f"<text x='{sx(0) - 8}' y='{sy(t) + 4}' text-anchor='end' fill='#555'>{_c(t, 1)}</text>")
    casti.append(f"<text x='{sx(0.5)}' y='{height_ - 15}' text-anchor='middle'>recall (kolik odcházejících model najde)</text>")
    casti.append(f"<text transform='translate(18,{sy(0.51)}) rotate(-90)' text-anchor='middle'>"
                 f"precision (kolik označených opravdu odejde)</text>")
    casti.append(f"<line x1='{sx(0)}' y1='{sy(churn_rate)}' x2='{sx(1)}' y2='{sy(churn_rate)}' "
                 f"stroke='grey' stroke-dasharray='3 4'/>")
    casti.append(f"<text x='{sx(0) + 6}' y='{sy(churn_rate) + 16}' text-anchor='start' fill='grey'>"
                 f"náhodný model (podíl churnu)</text>")
    for k, (caption, precision) in enumerate(curves.items()):
        colour = MODEL_COLORS[k % len(MODEL_COLORS)]
        recall = np.linspace(0, 1, len(precision))
        body = " ".join(f"{sx(r):.1f},{sy(p):.1f}" for r, p in zip(recall, precision))
        casti.append(f"<polyline points='{body}' fill='none' stroke='{colour}' stroke-width='2'/>")
        y = vh + 22 + 20 * k                  # legenda vpravo nahoře
        casti.append(f"<line x1='{width_ - 300}' y1='{y - 4}' x2='{width_ - 276}' y2='{y - 4}' stroke='{colour}' "
                     f"stroke-width='3'/><text x='{width_ - 270}' y='{y}'>{caption}</text>")
    casti.append("</svg>")
    return "".join(casti)


def show_combination_selector(path_=COMBINATIONS_FILE):
    """Zobrazí okno pro volbu kombinace metod (kapitola 2.7) a vrátí objekt s volbou studenta."""
    selection = CombinationSelector(path_)
    try:
        selection.show()
    except ImportError:
        print("Pro interaktivní výběr nainstalujte knihovnu ipywidgets (pip install ipywidgets). "
              "Výsledky níže platí pro výchozí kombinaci.")
    return selection


EVALUATION_MODELS = {
    "logistická regrese": (lambda: LogisticRegression(max_iter=2000), True),
    "rozhodovací strom": (lambda: DecisionTreeClassifier(min_samples_leaf=50, random_state=SEED), False),
    "random forest": (lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                                     random_state=SEED), False),
    "gradient boosting": (lambda: HistGradientBoostingClassifier(early_stopping=True, random_state=SEED), False),
}


def evaluate_models(data, sady, threshold_=THRESHOLD):
    """Natrénuje čtyři modely na každé sadě atributů a vyhodnotí je na testovacím vzorku.

    Vrací tabulku metrik a slovník předpovězených pravděpodobností {(sada, model): pole}.
    PR-AUC i ROC-AUC na práhu nezávisí; precision, recall a F1 jsou při prahu 0,5.
    """
    radky, probabilities = [], {}
    for set_name, atributy in sady.items():
        columns_ = _columns(data, atributy)
        for model_name, (building, standardizovat) in EVALUATION_MODELS.items():
            A, T = (data.Z_tr, data.Z_te) if standardizovat else (data.X_tr, data.X_te)
            t = time.time()
            model = building().fit(A[columns_], data.y_tr)
            cas = time.time() - t
            p_train = model.predict_proba(A[columns_])[:, 1]
            p_test = model.predict_proba(T[columns_])[:, 1]
            prediction = p_test >= threshold_
            radky.append({
                "sada": set_name, "model": model_name, "počet atributů": len(atributy),
                "PR-AUC trénink": average_precision_score(data.y_tr, p_train),
                "PR-AUC test": average_precision_score(data.y_te, p_test),
                "ROC-AUC test": roc_auc_score(data.y_te, p_test),
                "precision": precision_score(data.y_te, prediction, zero_division=0),
                "recall": recall_score(data.y_te, prediction),
                "F1": f1_score(data.y_te, prediction),
                "čas trénování [s]": cas,
            })
            probabilities[(set_name, model_name)] = p_test
        print(f"{set_name}: hotovo", flush=True)
    tabulka = pd.DataFrame(radky).set_index(["sada", "model"]).round(3)
    tabulka["čas trénování [s]"] = tabulka["čas trénování [s]"].round(1)
    return tabulka, probabilities


def confusion_matrix_table(data, p, threshold_=THRESHOLD):
    """Matice záměn na testovacím vzorku při daném prahu."""
    prediction = np.where(p >= threshold_, "předpověď: odejde", "předpověď: zůstane")
    actual = np.where(data.y_te == 1, "skutečně odešel", "skutečně zůstal")
    tabulka = pd.crosstab(pd.Series(actual, name=""), pd.Series(prediction, name=""))
    return tabulka.loc[["skutečně zůstal", "skutečně odešel"], ["předpověď: zůstane", "předpověď: odejde"]]


def save_selected_features(atributy, dropped, path_=SELECTED_FEATURES_FILE):
    """Uloží výslednou sadu atributů (a důvody vyřazení), aby ji mohly použít notebooky 3 a 4."""
    content = {"atributy": list(atributy), "kategoricke": [a for a in atributy if a in CATEGORICAL_FEATURES],
             "vyrazene": dict(dropped)}
    Path(path_).parent.mkdir(parents=True, exist_ok=True)
    Path(path_).write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Uloženo {len(atributy)} atributů do souboru {Path(path_).name}.")


LASSO_C_VALUES = tuple(np.round(np.logspace(-3.5, 0, 15), 5))


def lasso_path(data, c_values=LASSO_C_VALUES):
    """Pro každou hodnotu C natrénuje L1 logistickou regresi a uloží velikost vah každého atributu
    (u kategorického největší absolutní váhu z jeho sloupců) a PR-AUC na validaci."""
    weights_, skore = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for C in c_values:
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000, random_state=SEED)
            m.fit(data.Z_tr, data.y_tr)
            w = pd.Series(np.abs(m.coef_[0]), index=data.Z_tr.columns).groupby(data.column_map_).max()
            weights_[C] = w.reindex(data.atributy).fillna(0.0)
            skore[C] = average_precision_score(data.y_va, m.predict_proba(data.Z_va)[:, 1])
    tabulka = pd.DataFrame(weights_).T
    tabulka.index.name = "C"
    tabulka.attrs["PR-AUC"] = pd.Series(skore)
    return tabulka


class LassoTool:
    """Posuvník síly regularizace; ukazuje, které atributy model ještě používá a jak velké mají váhy."""

    def __init__(self, path):
        self.path = path
        self.scores = path.attrs["PR-AUC"]

    def _html(self, i):
        C = self.path.index[i]
        w = self.path.loc[C]
        largest = max(self.path.to_numpy().max(), 1e-9)
        poradi = self.path.iloc[-1].sort_values(ascending=False).index   # pořadí podle slabé regularizace
        used = int((w > 1e-6).sum())
        radky = []
        for a in poradi:
            v = w[a]
            alive = v > 1e-6
            width_ = 0 if not alive else max(2, round(260 * v / largest))
            colour = "#2a78d6" if alive else "#d3d1c7"
            popis = f"{v:.3f}" if alive else "vypadl"
            radky.append(
                f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0'>"
                f"<code style='width:190px;color:{'#1f1e1b' if alive else '#9c9a92'}'>{a}</code>"
                f"<div style='width:{width_}px;height:12px;background:{colour};border-radius:2px'></div>"
                f"<span style='font-size:12px;color:{'#444' if alive else '#9c9a92'}'>{popis}</span></div>")
        header_html = (f"<div style='margin:6px 0'>C = <b>{str(C).replace('.', ',')}</b> (síla pokuty λ = 1 ÷ C = {1 / C:,.0f})"
                    .replace(",", " ")
                    + f" &nbsp;·&nbsp; model používá <b>{used}</b> z {len(w)} atributů"
                    f" &nbsp;·&nbsp; PR-AUC na validaci <b>{_c(self.scores[C])}</b></div>")
        return header_html + "".join(radky)

    def show(self):
        import ipywidgets as w
        n = len(self.path)
        weakest, strongest = self.path.index[-1], self.path.index[0]
        width_ = 360
        slider = w.IntSlider(value=0, min=0, max=n - 1, readout=False,   # 0 = nejslabší pokuta (vlevo)
                               layout=w.Layout(width=f"{width_}px"))
        captions = w.HTML(
            f"<div style='display:flex;justify-content:space-between;width:{width_}px;font-size:12px;color:#6b6a65'>"
            f"<span>slabá pokuta (C = {weakest:g})<br>víc atributů</span>"
            f"<span style='text-align:right'>silná pokuta (C = {str(strongest).replace('.', ',')})<br>méně atributů</span></div>")
        heading = w.HTML("<b>Síla pokuty</b>")
        output = w.HTML(self._html(n - 1))

        def change_(event):
            try:
                output.value = self._html(n - 1 - event["new"])
            except Exception as chyba:   # VS Code chyby z posuvníku nezobrazuje
                output.value = f"<pre style='color:#c0392b'>Chyba v pomůcce: {type(chyba).__name__}: {chyba}</pre>"

        slider.observe(change_, names="value")
        display(w.VBox([heading, slider, captions, output]))
        return self


def show_lasso_tool(data, c_values=LASSO_C_VALUES, path=None):
    """Zobrazí posuvník s cestou Lassa. Hotovou cestu (`lasso_path()`) lze předat v `path`, jinak se spočítá."""
    return LassoTool(path if path is not None else lasso_path(data, c_values)).show()


MICHANI_LAST_PAID = "3"   # semínko míchání možností úlohy task_forward_last_paid


# --- úlohy k wrapper metodám (kapitola 2.5) ---

def _svg_forward_curve(historie, hranice, k, width_=720, height_=300):
    """Dopředná selekce jako obrázek SVG: PR-AUC podle počtu atributů. Po najetí myší na bod se v bublině ukáže
    atribut, který se v daném kroku přidal, a nejlepší kandidáti, se kterými soupeřil. Bublina je čisté CSS
    (:hover), protože widget HTML skripty nespouští. Červený bod = vybraná sada, přerušovaná čára = hranice výběru."""
    h = historie.sort_values("počet atributů")
    kandidati = historie.attrs.get("kandidati", [])
    n = len(h)
    vl, vp, vh, vd = 70, 20, 20, 55          # okraje: vlevo, vpravo, nahoře, dole
    bottom_, top_ = h["PR-AUC"].min() - 0.02, h["PR-AUC"].max() + 0.02
    sx = lambda x: vl + x / (n + 1) * (width_ - vl - vp)
    sy = lambda y: vh + (top_ - y) / (top_ - bottom_) * (height_ - vh - vd)
    rules = "".join(f".fb{i}:hover~.ft{i}{{display:block}}" for i in range(1, n + 1))
    casti = [f"<style>.fwd-tip{{display:none;pointer-events:none}}.fwd-bod{{cursor:pointer}}{rules}</style>",
             f"<svg xmlns='http://www.w3.org/2000/svg' width='{width_}' height='{height_}' "
             f"style='font-family:sans-serif;font-size:13px;background:white'>"]
    for t in np.linspace(bottom_, top_, 5):   # mřížka a popisky svislé osy
        casti.append(f"<line x1='{sx(0)}' y1='{sy(t):.1f}' x2='{sx(n + 1)}' y2='{sy(t):.1f}' stroke='#e5e5e5'/>")
        casti.append(f"<text x='{sx(0) - 8}' y='{sy(t) + 4:.1f}' text-anchor='end' fill='#555'>{_c(t, 2)}</text>")
    for x in range(1, n + 1, 2):              # popisky vodorovné osy
        casti.append(f"<text x='{sx(x):.1f}' y='{sy(bottom_) + 18}' text-anchor='middle' fill='#555'>{x}</text>")
    casti.append(f"<text x='{sx((n + 1) / 2):.1f}' y='{height_ - 12}' text-anchor='middle'>počet atributů</text>")
    casti.append(f"<text transform='translate(18,{sy((bottom_ + top_) / 2):.1f}) rotate(-90)' "
                 f"text-anchor='middle'>PR-AUC na validačním vzorku</text>")
    casti.append(f"<line x1='{sx(0)}' y1='{sy(hranice):.1f}' x2='{sx(n + 1)}' y2='{sy(hranice):.1f}' "
                 f"stroke='#999' stroke-dasharray='5 4'/>")
    casti.append(f"<text x='{sx(n + 1) - 6}' y='{sy(hranice) + 16:.1f}' text-anchor='end' fill='#777'>"
                 f"hranice výběru: nejlepší výsledek minus jedna směrodatná chyba</text>")
    body = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(h["počet atributů"], h["PR-AUC"]))
    casti.append(f"<polyline points='{body}' fill='none' stroke='#4c78a8' stroke-width='2'/>")
    bubbles = []
    for x, y, change_ in zip(h["počet atributů"], h["PR-AUC"], h["změna"]):
        selected = x == k
        casti.append(f"<circle class='fwd-bod fb{x}' cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='{8 if selected else 4.5}' "
                     f"fill='{'#d62728' if selected else '#4c78a8'}'/>")
        radky = [f"<tspan font-weight='bold'>{x}. krok: přidán {change_}</tspan>"]
        if x <= len(kandidati):               # soupeři: tři další nejlepší kandidáti téhož kroku
            others_ = sorted(((a, v) for a, v in kandidati[x - 1].items() if a != change_), key=lambda d: -d[1])[:3]
            count_ = len(kandidati[x - 1])
            radky.append(f"PR-AUC {_c(y)}, " + (f"nejlepší z {count_} kandidátů" if count_ > 1 else "poslední zbývající atribut"))
            radky += [f"{a}: {_c(v)}" for a, v in others_]
        else:
            radky.append(f"PR-AUC {_c(y)}")
        width_b = max(len(r.replace("<tspan font-weight='bold'>", "").replace("</tspan>", "")) for r in radky) * 7 + 20
        height_b = 12 + 17 * len(radky)
        bx = min(max(sx(x) + 12, 6), width_ - width_b - 6)
        by = sy(y) + 14 if sy(y) < height_ / 2 else sy(y) - height_b - 14
        text = "".join(f"<text x='{bx + 10:.1f}' y='{by + 20 + 17 * j:.1f}'>{r}</text>" for j, r in enumerate(radky))
        bubbles.append(f"<g class='fwd-tip ft{x}'><rect x='{bx:.1f}' y='{by:.1f}' width='{width_b}' "
                       f"height='{height_b}' rx='4' fill='white' stroke='#888'/>{text}</g>")
    casti.extend(bubbles)                     # bubliny až za všemi body, aby je žádný bod nepřekryl
    casti.append("</svg>")
    return "".join(casti)


def forward_reveal(vysledek):
    """HTML, které se po vyřešení úlohy o last_paid ukáže pod ní: graf dopředné selekce a shrnutí výběru."""
    h = vysledek.historie.sort_values("počet atributů")
    k = len(vysledek.vybrane)
    best_one = h["PR-AUC"].max()
    n_best = int(h.loc[h["PR-AUC"].idxmax(), "počet atributů"])
    score_k = h.loc[h["počet atributů"] == k, "PR-AUC"].iloc[0]
    intro = ("<p>Graf ukazuje jen vítěze každého kroku. Najetím myši na bod uvidíte, který atribut se v daném kroku "
            "přidal a se kterými kandidáty soupeřil. Červený bod je vybraná sada.</p>")
    text = (f"<p>Prvních pět atributů zvedne PR-AUC skoro na maximum, další už přidávají jen tisíciny. Nejlepšího výsledku ({_c(best_one)}) dosáhne model se "
            f"{n_best} atributy. Směrodatná chyba je {_c(vysledek.se)}, hranice tedy {_c(vysledek.hranice)} "
            f"a tu splní už <b>{k} atributů</b> ({_c(score_k)}). Větší sady jsou lepší jen o tisíciny, tedy "
            f"o méně, než je nejistota měření.</p>")
    return intro + _svg_forward_curve(h, vysledek.hranice, k) + text


def task_forward_last_paid(vysledek):
    """Úkol: kdy dopředná selekce přidá last_paid, který silně koreluje s už vybraným last_list_price."""
    historie = vysledek.historie
    krok = int(historie.loc[historie["změna"] == "last_paid", "počet atributů"].iloc[0])
    options_ = ["Ve 3. kroku: ve 2. kroku prohrál jen o tisícinu, teď vyhraje.",
                "Brzy, do 5. kroku: sám o sobě patří k nejlepším atributům.",
                "Až mnohem později: vedle last_list_price nepřidá nic nového.",
                "Nikdy: atribut se silnou korelací dopředná selekce vyřadí."]
    return ChoiceTask(options_[2], options_, shuffle_seed=MICHANI_LAST_PAID, reveal=lambda: forward_reveal(vysledek),
                      feedback={options_[0]: "Ve 2. kroku vyhrál <code>last_list_price</code>. Co nového k němu "
                                             "<code>last_paid</code> přidá, když spolu korelují 0,99?",
                                options_[3]: "Dopředná selekce nic nevyřazuje, přidává, dokud nepřidá všech 27 atributů."},
                      hint="Co nového model získá z atributu, který nese stejnou informaci jako atribut, který už má?",
                      solution=f"<code>last_paid</code> přibude až v {krok}. kroku. Ve 2. kroku vyhrál "
                               "<code>last_list_price</code>, se kterým <code>last_paid</code> koreluje 0,99. Nese tedy "
                               "tutéž informaci o ceně a model vedle něj skoro nic nového nezíská. Dopředná selekce "
                               "hodnotí, co atribut přidá k tomu, co už model má, ne jak dobrý je sám o sobě. Filtrační "
                               "metody přitom obě ceny hodnotily stejně vysoko.").show()


def task_count_models(n=15):
    """Úloha 2.5.d: kolik modelů natrénuje dopředná selekce (stejně i zpětná eliminace) a kolik RFE pro n atributů."""
    wrapper = n * (n + 1) // 2
    method = _method(f"dopředná selekce zkusí v prvním kroku přidat každý z {n} atributů, ve druhém každý ze zbývajících "
                     f"{n - 1} a tak dál, až v posledním kroku zbývá jediný atribut. Počty zkoušených atributů sečtěte. "
                     "RFE natrénuje v každém kroku jen jeden model, takže stačí spočítat, kolik různých velikostí sady "
                     "projde.")
    return _MethodNumbersTask(
        (wrapper, n), ["dopředná selekce i zpětná eliminace (každá)", "RFE"], tolerance=0, feedback_tol=0.5,
        decimals=(0, 0), method=method,
        field_feedback=[[(n * n, f"Každý krok zkouší jen atributy, které ještě zbývají: {n}, pak {n - 1}, pak {n - 2} "
                                 "a tak dál."),
                         (n, "To je počet kroků, ne počet modelů. V každém kroku se zkouší každý zbývající atribut "
                             "zvlášť."),
                         (wrapper - n, f"Chybí první krok, ve kterém se zkouší všech {n} atributů."),
                         (wrapper - 1, "Chybí poslední krok. I když v něm zbývá jediný atribut, model se s ním "
                                       "natrénovat musí.")],
                        [(n - 1, f"RFE natrénuje jeden model pro každou velikost sady od {n} do 1."),
                         (n + 1, f"RFE natrénuje jeden model pro každou velikost sady od {n} do 1."),
                         (wrapper, "To je počet modelů dopředné selekce. RFE trénuje v každém kroku jen jeden model.")]],
        parts=[f"<b>{wrapper}</b>. Dopředná selekce zkusí v prvním kroku {n} atributů, ve druhém {n - 1} a tak dál až po "
               f"1 atribut: {n} + {n - 1} + … + 1 = {wrapper}. Zpětná eliminace natrénuje model se všemi atributy a "
               f"pak zkouší odebírat {n}, {n - 1}, … 2 atributů, takže vyjde stejné číslo.",
               f"<b>{n}</b>. RFE natrénuje jeden model pro každou velikost sady ({n}, {n - 1}, … 1) a podle jeho "
               "důležitostí odebere nejslabší atribut."],
        hint="Dopředná selekce v prvním kroku zkusí přidat každý ze všech atributů, ve druhém každý ze zbývajících a "
             "tak dál. RFE natrénuje v každém kroku jen jeden model.",
        solution=f"U {n} atributů je RFE {round(wrapper / n)}× rychlejší ({wrapper} proti {n} modelům) a rozdíl roste "
                 "s počtem atributů, protože dopředná selekce i zpětná eliminace zkouší v každém kroku každý atribut "
                 "zvlášť. RFE výkon bez atributu neměří, jen se zeptá modelu, který atribut považuje za nejméně "
                 "důležitý. Je proto rychlejší, ale jen odhaduje.").show()


def task_greedy_abc():
    """Úkol: projít dopřednou selekci i zpětnou eliminaci ručně na třech vymyšlených atributech."""
    pair_list = ["A + B", "B + C", "A + C"]
    return ChoicesTask(("A + C", "B + C"),
                       {"dopředná selekce": pair_list, "zpětná eliminace": ["A + C", "A + B", "B + C"]},
                       feedback=[(0, "B + C", "B + C je nejlepší dvojice, ale dopředná selekce si v kroku 1 vybrala A "
                                              "a to už neodebere."),
                                 (0, "A + B", "V kroku 2 porovnejte, se kterým atributem je A lepší: A + B, nebo A + C?"),
                                 (1, "A + C", "Zpětná eliminace začne s A + B + C. Bez kterého atributu zůstane "
                                              "nejvyšší PR-AUC?"),
                                 (1, "A + B", "Zpětná eliminace začne s A + B + C. Bez kterého atributu zůstane "
                                              "nejvyšší PR-AUC?")],
                       parts=["<b>A + C</b>. V kroku 1 vybere A (0,30), v kroku 2 k němu přidá C (A + C 0,34 je víc "
                              "než A + B 0,33). Nejlepší dvojici B + C (0,40) nenajde, protože by musela A vrátit.",
                              "<b>B + C</b>. Začne s A + B + C (0,41) a odebere A, protože bez něj zůstane nejvíc (0,40)."],
                       hint="Dopředná selekce začíná nejlepším jednotlivým atributem a ten už neodebere. Zpětná "
                            "eliminace začíná se všemi třemi a odebere atribut, bez kterého zůstane nejvyšší PR-AUC.",
                       solution="Obě metody jsou hladové: v každém kroku udělají, co je nejlepší právě teď, a rozhodnutí "
                                "už nevracejí. Proto mohou skončit u různých sad.").show()


# --- úlohy k hledání duplicit (kapitoly 2.1 a 2.2) ---

def task_strongest_pair(korelace):
    """Úkol: najít v korelační matici dvojici různých atributů s nejsilnějším vztahem (rozhoduje |r|)."""
    upper_ = korelace.where(np.triu(np.ones(korelace.shape, dtype=bool), k=1)).stack()
    poradi = list(upper_.abs().sort_values(ascending=False).index)
    nazev = lambda d: f"{d[0]} × {d[1]}"
    answer_ = poradi[0]
    opposite = next(d for d in poradi if np.sign(upper_[d]) != np.sign(upper_[answer_]))
    next_button = [d for d in poradi[1:] if d != opposite][:2]
    options_ = [nazev(d) for d in [answer_, opposite] + next_button]
    direction = "záporná" if upper_[answer_] < 0 else "kladná"
    feedback = {nazev(opposite): f"Hledáte nejsilnější vztah a ten může být i záporný: r = −0,99 je stejně silný "
                               f"vztah jako r = 0,99. Rozhoduje |r|. Tahle dvojice má |r| = {_c(abs(upper_[opposite]))}, "
                               "v matici je ale silnější."}
    def pair_table():
        """Dvanáct nejsilnějších dvojic podle |r|; ukáže se pod úlohou po jejím vyřešení."""
        radky = "".join(f"<tr><td>{i}</td><td><code>{a}</code></td><td><code>{b}</code></td>"
                        f"<td style='text-align:right'>{_c(upper_[(a, b)], 3)}</td></tr>"
                        for i, (a, b) in enumerate(poradi[:12], 1))
        return ("<p style='margin-top:10px'><b>Dvanáct nejsilnějších dvojic podle |r|</b></p>"
                "<table><tr><th>pořadí</th><th>atribut A</th><th>atribut B</th><th>r</th></tr>"
                f"{radky}</table>")

    return ChoiceTask(nazev(answer_), options_, feedback=feedback, shuffle_seed="2", reveal=pair_table,
                      hint="Políčka na úhlopříčce nepočítejte, tam je atribut sám se sebou. Najetím myši na políčko "
                           "zobrazíte přesnou hodnotu r. Pozor na znaménko: rozhoduje |r|, nejsilnější vztah může být "
                           "i záporný.",
                      solution=f"Nejsilněji spolu souvisí <code>{answer_[0]}</code> a <code>{answer_[1]}</code> "
                               f"(r = {_c(upper_[answer_])}). Korelace je {direction}: čím víckrát zákazník předplatné "
                               "zrušil, tím méně dní uplynulo od posledního zrušení. O síle vztahu ale rozhoduje |r|, "
                               "znaménko říká jen směr. Oba atributy vznikly ze stejných záznamů o zrušení a většina "
                               "zákazníků nikdy nerušila, takže jeden jde skoro vždy dopočítat z druhého.").show()


def task_cramer_reason(df):
    """Úkol: vysvětlit, proč má dvojice gender × city vysoké Cramérovo V (společně chybějící údaje)."""
    unknown = df["gender"] == "unknown"
    in_city1, elsewhere = unknown[df["city"] == "city_1"].mean(), unknown[df["city"] != "city_1"].mean()
    without_city = unknown[df["city"] == "unknown"].mean()
    options_ = ["V některých městech žije výrazně víc mužů než žen, a z města tak jde odhadnout pohlaví.",
                "U stejných zákazníků chybí město i pohlaví, protože při registraci nevyplnili profil.",
                "Oba atributy mají hodně kategorií, a Cramérovo V proto u nich vychází vždy vysoké.",
                "Pohlaví i město vznikly ze stejného sloupce dat, a nesou proto stejnou informaci."]
    feedback = {options_[0]: "Podívejte se, jaká hodnota pohlaví v tabulce u city_1 převažuje. Jsou to muži, nebo ženy?",
                options_[3]: "To by byl rodokmen z kapitoly 2.3. Pohlaví i město ale pochází z registrace zákazníka, "
                             "žádný z nich nebyl spočítaný z druhého."}
    always = "vždy" if without_city > 0.995 else f"v {fmt_percent(without_city, 0)} případů"
    return ChoiceTask(options_[1], options_, feedback=feedback, shuffle_seed="20",
                      hint="Najděte v tabulce hodnotu pohlaví, která má u city_1 skoro sto procent.",
                      solution=f"U zákazníků z city_1 je pohlaví v {fmt_percent(in_city1, 0)} případů neznámé "
                               f"(„unknown“), u ostatních měst jen v {fmt_percent(elsewhere, 0)}. Zákazník s neznámým "
                               f"městem má neznámé pohlaví {always}. Vztah tedy nevzniká tím, kde kdo žije, ale "
                               "chybějícími údaji, které se u stejných zákazníků opakují. Cramérovo V měří jen to, že "
                               "spolu hodnoty chodí, a skutečnou souvislost od společně chybějících údajů nerozliší. Proto "
                               "se u silných vztahů vyplatí podívat do kontingenční tabulky. Hranice 0,7 ale tahle dvojice "
                               "nedosáhla, a žádný kategorický atribut proto mezi kandidáty na vyřazení nepřidáme.").show()


def task_vif_by_hand():
    """Úkol: spočítat VIF ručně z R² pro dva vymyšlené atributy."""
    only_difference = "To je jen 1 − R², tedy část atributu, kterou ostatní atributy nevysvětlí. VIF je jeho převrácená hodnota."
    return NumbersTask((20, 2), ["VIF atributu A", "VIF atributu B"], tolerance=0.05, feedback_tol=0.02, decimals=(2, 2),
                       field_feedback=[[(1.05, "Dělili jste jen R². Ve jmenovateli je 1 − R²."),
                                        (0.05, only_difference),
                                        (5, "U atributu A je 1 − 0,95 = 0,05, ne 0,2."),
                                        (10, "VIF 10 odpovídá R² = 0,90. Atribut A vysvětlí ostatní atributy ještě "
                                             "lépe, z 95 %.")],
                                       [(0.5, only_difference)]],
                       parts=["1 ÷ (1 − 0,95) = 1 ÷ 0,05 = <b>20</b>.",
                              "1 ÷ (1 − 0,50) = 1 ÷ 0,5 = <b>2</b>."],
                       hint="VIF = 1 ÷ (1 − R²). Nejdřív spočítejte, jakou část atributu ostatní atributy nevysvětlí.",
                       solution="Při hranici 10 je kandidát na vyřazení jen A. Mezi R² 0,90 a 0,95 je rozdíl jen 0,05, "
                                "ale VIF skočí z 10 na 20. Čím blíž je R² k jedné, tím rychleji VIF roste, a přesná "
                                "závislost (R² = 1) dá nekonečno. Proto VIF rozliší silné závislosti lépe než samotné "
                                "R².").show()


_VIF_PUVOD = {
    "discount": "<code>discount</code> = <code>last_list_price</code> − <code>last_paid</code>",
    "last_list_price": "ze stejného vztahu: <code>last_list_price</code> = <code>discount</code> + <code>last_paid</code>",
    "last_paid": "ze stejného vztahu: <code>last_paid</code> = <code>last_list_price</code> − <code>discount</code>",
    "last_plan_days": "z <code>last_paid</code> a <code>monthly_price</code>, která vznikla jako <code>last_paid</code> "
                      "přepočtená podle délky tarifu",
    "no_listening": "z nul v atributech poslechu: kdo neposlouchal, má nulu v <code>active_days</code>, "
                    "<code>hours_listened</code> i ve všech podílech",
    "finished_share": "hlavně ze <code>skip_share</code> a ostatních podílů poslechu",
}


def task_vif_discount(X_vif, threshold_=10):
    """Úloha 2.2.a: discount nejde dopočítat z jedné ceny (VIF 1), ale z obou dohromady přesně (R² = 1)."""
    y = X_vif["discount"]
    r2 = lambda cols: LinearRegression().fit(X_vif[cols], y).score(X_vif[cols], y)
    r2_one, r2_both = r2(["last_list_price"]), r2(["last_list_price", "last_paid"])
    vif_single = 1 / (1 - r2_one)
    corr = X_vif[["discount", "last_list_price", "last_paid"]].corr(method="spearman")
    r_values, r_paid = corr.loc["discount", "last_list_price"], corr.loc["discount", "last_paid"]
    skeleton = '''one = X_vif[["last_list_price"]]                       # hádáme jen z jedné ceny
r2_one = LinearRegression().fit(one, X_vif["discount"]).score(one, X_vif["discount"])
print("VIF z jedné ceny:", 1 / (1 - r2_one))

both = X_vif[___]                                        # hádáme z obou cen dohromady
r2_both = LinearRegression().fit(both, X_vif["discount"]).___(both, X_vif["discount"])
print("R² z obou cen:", r2_both)'''
    full = '''one = X_vif[["last_list_price"]]                       # hádáme jen z jedné ceny
r2_one = LinearRegression().fit(one, X_vif["discount"]).score(one, X_vif["discount"])
print("VIF z jedné ceny:", 1 / (1 - r2_one))

both = X_vif[["last_list_price", "last_paid"]]           # hádáme z obou cen dohromady
r2_both = LinearRegression().fit(both, X_vif["discount"]).score(both, X_vif["discount"])
print("R² z obou cen:", r2_both)'''
    korelace = "To je korelace, ne R² regrese. Spočítejte regresi jako u <code>last_plan_days</code> výše."

    def vif_table():
        """Atributy s VIF nad prahem a z čeho je jde dopočítat; ukáže se po vyřešení úlohy."""
        vif = compute_vif(X_vif)
        high_ = vif[vif["VIF"] >= threshold_]
        poradi = list(_VIF_PUVOD)        # u stejného VIF (∞) nejdřív discount, na který „ze stejného vztahu“ odkazuje
        high_ = high_.loc[sorted(high_.index, key=lambda a: (-min(high_.loc[a, "VIF"], 1e9),
                                                                 poradi.index(a) if a in poradi else 99))]
        radky = "".join(
            f"<tr><td><code>{a}</code></td><td style='text-align:right'>"
            f"{'∞' if not np.isfinite(v) or v > 1e6 else _c(v, 1)}</td><td>{_VIF_PUVOD.get(a, '')}</td></tr>"
            for a, v in high_["VIF"].items())
        return (f"<p style='margin-top:10px'><b>Atributy s VIF ≥ {threshold_}</b>, tedy ty, které ostatní atributy "
                f"vysvětlí aspoň z 90 %</p><table><tr><th>atribut</th><th>VIF</th><th>z čeho ho jde dopočítat</th>"
                f"</tr>{radky}</table>"
                "<p>VIF žádnou dvojici neukazuje, měří vždy <b>jeden atribut proti všem ostatním dohromady</b>. "
                "Atribut s vysokým VIF proto nemusí mít v korelační matici žádné „dvojče“: například "
                "<code>discount</code> ani <code>last_plan_days</code> s ničím silně nekorelují.</p>")

    task = _CodeNumbers(
        (round(vif_single, 2), round(r2_both, 2)), ["VIF z last_list_price", "R² z obou cen dohromady"],
        tolerance=0.006, feedback_tol=0.006, decimals=(2, 2), reveal=vif_table,
        field_feedback=[[(round(r2_one, 2), "To je R², ne VIF. VIF = 1 ÷ (1 − R²)."),
                         (round(r_values, 2), korelace), (round(r_paid, 2), korelace)],
                        [(round(r2_one, 2), "To je R² z jedné ceny. Teď hádejte z obou cen dohromady."),
                         (round(corr.loc["last_list_price", "last_paid"], 2), korelace),
                         ((1000, 1e30), "To je VIF, ten tady vyjde obrovský. Do políčka zadejte R².")]],
        parts=[f"Z <code>last_list_price</code> samotné vysvětlí regrese slevu z {fmt_percent(r2_one, 0)} "
               f"(R² = {_c(r2_one, 2)}), takže VIF vyjde <b>{_c(vif_single, 2)}</b>. Stejně je to "
               f"s <code>last_paid</code>.",
               f"Z obou cen dohromady vyjde R² = <b>{_c(r2_both, 2)}</b>, regrese slevu dopočítá přesně."],
        hint="Postup je stejný jako u <code>last_plan_days</code> výše, jen hádáte <code>discount</code> a jen "
             "z vybraných sloupců. Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte, co chybí, a spusťte "
             "ho." + _pre(skeleton),
        solution=f"Sleva s žádnou cenou zvlášť skoro nesouvisí (korelace {_c(r_values, 2)} a {_c(r_paid, 2)}), "
                 f"z obou dohromady ji ale jde dopočítat přesně, protože <code>discount</code> = "
                 f"<code>last_list_price</code> − <code>last_paid</code>. R² je proto 1 a VIF = 1 ÷ (1 − 1) = "
                 f"1 ÷ 0, tedy <b>nekonečno</b>. Korelace po dvojicích by tuhle duplicitu nenašla nikdy, VIF ano, "
                 f"protože hádá každý atribut ze všech ostatních najednou. VIF navíc rozliší silné závislosti lépe "
                 f"než samotné R²: R² 0,90 dá VIF 10, ale R² 0,95 už VIF 20. Čím blíž je R² k jedné, tím rychleji "
                 f"VIF roste.")
    task.full_code = full
    return task.show()


def task_vif_stepwise():
    """Úkol: projít odstraňování atributů s vysokým VIF po jednom na vymyšleném příkladu."""
    recompute = ("Cena a sleva měly VIF ∞ jen v kroku 1. Po vyřazení zaplacené částky klesly pod 2. "
                "Dívejte se vždy jen na tabulku daného kroku.")
    return ChoicesTask(("2", "zaplaceno a aktivní dny"),
                       {"počet vyřazených atributů": ["1", "2", "3", "4", "5"],
                        "vyřazené atributy": ["zaplaceno, cena a sleva", "cena, sleva a aktivní dny",
                                              "zaplaceno a aktivní dny", "zaplaceno, cena, sleva a aktivní dny"]},
                       feedback=[(0, "4", recompute), (0, "3", recompute),
                                 (0, "1", "Po vyřazení zaplacené částky má aktivní dny pořád VIF 14, a postup proto "
                                          "pokračuje."),
                                 (1, "zaplaceno, cena a sleva", recompute),
                                 (1, "zaplaceno, cena, sleva a aktivní dny", recompute),
                                 (1, "cena, sleva a aktivní dny", "V kroku 1 mají VIF ∞ tři atributy. Vyřadí se jen "
                                                                  "jeden z nich, ten první v tabulce.")],
                       parts=["<b>2</b>. V kroku 1 vyřadí zaplacenou částku, v kroku 2 aktivní dny a pak už mají "
                              "všechny zbylé atributy VIF pod 10.",
                              "<b>zaplaceno</b> a <b>aktivní dny</b>. Cena a sleva měly VIF nekonečno jen proto, že spolu "
                              "se zaplacenou částkou tvořily trojici, ve které jde každé číslo dopočítat ze zbylých dvou. "
                              "Bez zaplacené částky už jedna z druhé dopočítat nejde a jejich VIF klesl pod 2."],
                       hint="V každém kroku vyřaďte jen jeden atribut, ten s nejvyšším VIF v tabulce daného kroku.",
                       solution="Kdybychom smazali všechny atributy s VIF ≥ 10 najednou, přišli bychom zbytečně o cenu "
                                "a slevu, které nesou vlastní informaci. Proto se VIF po každém vyřazení počítá znovu. "
                                "Stejný postup teď pustíme na našich datech.").show()


# --- úlohy k filtračním metodám (kapitola 2.4) ---

def task_mi_hidden():
    """Úkol: doplnit tabulku tak, aby atribut P měl nulovou MI, i když pomáhá v kombinaci s Q."""
    return GuidedTask([(32.5, 33.5, "správně", ""),
                       (23.5, 24.5, "blízko", "Skupina P = 1 nemá 500 zákazníků jako P = 0. Spočítejte znovu, kolik "
                                              "zákazníků je v obou dolních řádcích dohromady."),
                       (53.5, 54.5, "blízko", "54 je počet odcházejících za celou skupinu P = 1, tedy za oba dolní řádky "
                                              "dohromady. Část z nich už je v řádku P = 1, Q = 0."),
                       (13.5, 14.5, "blízko", "To je prostý průměr procent. Dolní dva řádky ale nejsou stejně velké "
                                              "(500 a 100 zákazníků). Počítejte s počty zákazníků."),
                       (8.5, 9.5, "blízko", "9 % má odcházet v celé skupině P = 1, tedy v obou dolních řádcích "
                                            "dohromady, ne jen v posledním. Ptáme se na počet zákazníků v posledním řádku.")],
                      unit="zákazníků", label="odejde zákazníků:", decimals=0,
                      hint="Spočítejte, kolik procent odchází u P = 0 (dva horní řádky dohromady). Stejný podíl musí "
                           "odcházet i u P = 1. Kolik zákazníků má skupina P = 1?",
                      solution="U P = 0 odejde 35 + 10 = 45 z 500 zákazníků, tedy 9 %. Skupina P = 1 má 500 + 100 = "
                               "600 zákazníků a musí z nich odejít také 9 %, tedy 54. V řádku P = 1, Q = 0 jich odejde "
                               "21, takže v posledním řádku musí odejít 54 − 21 = <b>33</b>. Podle P samotného pak "
                               "odchází 9 % u nuly i u jedničky a filtrační metoda ho vyřadí jako zbytečný. Uvnitř "
                               "P = 1 se ale skrývají dvě úplně jiné skupiny: z 500 zákazníků odejde 4,2 %, ze 100 "
                               "zákazníků 33 %. Rozliší je jen ten, kdo zná i Q. Takovou spolupráci atributů odhalí "
                               "až wrapper metody v kapitole 2.5.").show()

def task_anova_eta():
    """Úkol: spočítat η² ručně pro čtyři zákazníky (hodiny poslechu, odešel TRUE/FALSE)."""
    method = _method("průměr všech čtyř zákazníků je (2 + 4 + 6 + 8) ÷ 4. Skupinu TRUE tvoří Adam a Bára, skupinu "
                     "FALSE Cyril a Dana, a průměr každé skupiny spočítejte jen z jejích dvou zákazníků. Celkové "
                     "rozdíly: (2 − průměr)² + (4 − průměr)² + (6 − průměr)² + (8 − průměr)². Rozdíly mezi "
                     "skupinami: stejný vzorec, jen Adam a Bára dostanou průměr skupiny TRUE a Cyril a Dana průměr "
                     "skupiny FALSE, takže sčítáte zase čtyři členy. Nakonec vydělte rozdíly mezi skupinami "
                     "celkovými rozdíly.")
    return _MethodGuided([(0.795, 0.805, "správně", ""), (79.5, 80.5, "správně", ""),
                       (0.395, 0.405, "blízko", "U rozdílů mezi skupinami jste započítali každou skupinu jen "
                                                "jednou. Sčítá se po zákaznících: Adam i Bára dostanou průměr své "
                                                "skupiny, Cyril i Dana taky, takže členy jsou čtyři."),
                       (2.495, 2.505, "blízko", "U rozdílů mezi skupinami se od průměru skupiny odečítá průměr "
                                                "všech čtyř zákazníků (5), stejně jako u celkových rozdílů."),
                       (0.195, 0.205, "blízko", "0,2 je část rozdílů uvnitř skupin. η² je ta druhá část, kterou "
                                                "vysvětlí skupiny."),
                       (3.95, 4.05, "blízko", "Dělili jste rozdíly mezi skupinami rozdíly uvnitř skupin. Ve jmenovateli "
                                              "mají být celkové rozdíly."),
                       (15.5, 16.5, "blízko", "To je jen jeden z mezivýsledků. η² je podíl: rozdíly mezi skupinami ÷ "
                                              "celkové rozdíly."),
                       (19.5, 20.5, "blízko", "To je jen jeden z mezivýsledků. η² je podíl: rozdíly mezi skupinami ÷ "
                                              "celkové rozdíly."),
                       (1.245, 1.255, "blízko", "Zlomek je obráceně. Do čitatele patří rozdíly mezi skupinami.")],
                      label="η²:", decimals=2, method=method,
                      hint="Nejdřív spočítejte tři průměry: všech čtyř zákazníků, skupiny TRUE a skupiny FALSE.",
                      solution="Průměr všech čtyř je 5 hodin, skupiny TRUE 3 hodiny a skupiny FALSE 7 hodin. Celkové "
                               "rozdíly: (2 − 5)² + (4 − 5)² + (6 − 5)² + (8 − 5)² = 9 + 1 + 1 + 9 = 20. Rozdíly mezi "
                               "skupinami: (3 − 5)² + (3 − 5)² + (7 − 5)² + (7 − 5)² = 16. η² = 16 ÷ 20 = <b>0,8</b>. "
                               "Rozdělení na odcházející a zůstávající tedy vysvětlí 80 % rozdílů v poslechu, zbylých "
                               "20 % jsou rozdíly uvnitř skupin (Adam proti Báře, Cyril proti Daně). Takový atribut by "
                               "o odchodu hodně prozradil. Kolik vyjde u našich atributů, ukáže další buňka.").show()


# ===================================================================================================
# Verze 2: nové úlohy (student si pojem nejdřív spočítá, definice přijde v řešení)
# ===================================================================================================

from helpers_tasks import (  # noqa: E402
    _CodeGuided, _CodeNumbers, _MethodNumbersTask, _MethodChoicesTask, _MethodChoice, _MethodGuided,
    _method, _near, _pre,
)

__all__ += [
    "task_pearson_by_hand",
    "task_vif_discount",
    "task_spearman_by_hand",
    "task_threshold_counts",
    "task_expected_churn",
    "task_average_precision_toy",
    "task_lasso_penalty_toy",
    "task_arbiter_rule",
    "task_arbiter_mi",
]

_SPEARMAN_DAYS = [10, 28, 2, 20, 5]
_SPEARMAN_HOURS = [6, 300, 1, 12, 3]


def _toy_series():
    return pd.Series(_SPEARMAN_DAYS, dtype=float), pd.Series(_SPEARMAN_HOURS, dtype=float)


_TOY_DATA_CODE = f'''days = pd.Series({_SPEARMAN_DAYS})       # aktivní dny v únoru
hours = pd.Series({_SPEARMAN_HOURS})    # hodiny poslechu v únoru'''


def task_pearson_by_hand():
    """Úloha 2.1.a: Pearsonova korelace pěti zákazníků spočítaná podle vzorce, bez corr()."""
    days, hours = _toy_series()
    dx, dy = days - days.mean(), hours - hours.mean()
    r = float((dx * dy).sum() / np.sqrt((dx ** 2).sum() * (dy ** 2).sum()))
    no_center = float((days * hours).sum() / np.sqrt((days ** 2).sum() * (hours ** 2).sum()))
    no_sqrt = float((dx * dy).sum() / ((dx ** 2).sum() * (dy ** 2).sum()))
    hours_30 = pd.Series([30 if h == 300 else h for h in _SPEARMAN_HOURS], dtype=float)
    r_30 = float(days.corr(hours_30))
    skeleton = _TOY_DATA_CODE + '''
dev_days = days - ___                          # odchylky od průměru
dev_hours = hours - ___
numerator = (dev_days * dev_hours).___()       # součet součinů odchylek
denominator = np.sqrt((dev_days ** 2).sum() * ___)
numerator / denominator'''
    full = _TOY_DATA_CODE + '''
dev_days = days - days.mean()                  # odchylky od průměru
dev_hours = hours - hours.mean()
numerator = (dev_days * dev_hours).sum()       # součet součinů odchylek
denominator = np.sqrt((dev_days ** 2).sum() * (dev_hours ** 2).sum())
numerator / denominator'''
    task = _CodeGuided(
        [(*_near(round(r, 2), 0.0051), "správně", ""),
         (*_near(round(no_center, 2), 0.0051), "blízko",
          "Zapomněli jste od hodnot odečíst průměry. Korelace pracuje s odchylkami od průměru."),
         (*_near(round(r * r, 2), 0.0051), "blízko",
          "To je druhá mocnina korelace. Ve jmenovateli je odmocnina ze součinu obou součtů."),
         (*_near(1.0, 0.0051), "blízko",
          "Takhle by vyšla Spearmanova korelace. Teď počítáme s hodnotami samotnými, ne s pořadím."),
         (-1e-3, 1e-3 + abs(no_sqrt), "blízko", "Zapomněli jste na odmocninu ve jmenovateli."),
         (4530.5, 4531.5, "blízko", "To je jen čitatel, součet součinů odchylek. Vydělte ho jmenovatelem.")],
        label="Pearsonova korelace:", decimals=2,
        hint="Průměr sloupce vrátí <code>mean()</code>, součet <code>sum()</code>, druhou mocninu <code>** 2</code> "
             "a odmocninu <code>np.sqrt()</code>. Operace se sloupci se dělají po řádcích, takže <code>days - "
             "days.mean()</code> je sloupec odchylek všech pěti zákazníků. Zkopírujte kód do nové buňky pod úlohou, "
             "místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
        solution=f"Pearsonova korelace vyjde jen <b>{_c(r, 2)}</b>, přestože čím víc dní zákazník poslouchal, tím víc "
                 f"hodin, bez jediné výjimky. Pearsonova korelace měří, jak dobře body leží na <b>přímce</b>. Druhý "
                 f"zákazník s 300 hodinami má obrovskou odchylku od průměru, v čitateli i ve jmenovateli převáží "
                 f"všechny ostatní a korelaci stáhne dolů. Kdyby poslouchal 30 hodin, vyšlo by {_c(r_30, 2)}. "
                 f"Stejný výpočet dělá metoda <code>corr()</code>.")
    task.full_code = full
    return task.show()


def task_spearman_by_hand():
    """Úloha 2.1.b: Spearmanova korelace jako Pearsonova korelace pořadí, bez corr(method="spearman")."""
    days, hours = _toy_series()
    rd, rh = days.rank(), hours.rank()
    rho = float(rd.corr(rh))
    r = float(days.corr(hours))
    skeleton = _TOY_DATA_CODE + '''
rank_days = days.___()                          # pořadí: nejmenší hodnota dostane 1
rank_hours = ___
dev_days = rank_days - rank_days.mean()
dev_hours = rank_hours - rank_hours.mean()
(dev_days * dev_hours).sum() / np.sqrt((dev_days ** 2).sum() * (dev_hours ** 2).sum())'''
    full = _TOY_DATA_CODE + '''
rank_days = days.rank()                         # pořadí: nejmenší hodnota dostane 1
rank_hours = hours.rank()
dev_days = rank_days - rank_days.mean()
dev_hours = rank_hours - rank_hours.mean()
(dev_days * dev_hours).sum() / np.sqrt((dev_days ** 2).sum() * (dev_hours ** 2).sum())'''
    task = _CodeGuided(
        [(*_near(round(rho, 2), 0.0051), "správně", ""),
         (*_near(round(r, 2), 0.0051), "blízko",
          "To je Pearsonova korelace hodnot z úlohy 2.1.a. Spearmanova počítá stejným vzorcem, ale s pořadím."),
         (*_near(-1.0, 0.0051), "blízko",
          "Vyšlo opačné znaménko. Seřaďte oba sloupce stejně, od nejmenší hodnoty po největší.")],
        label="Spearmanova korelace:", decimals=2,
        hint="Pořadí hodnot ve sloupci vrátí metoda <code>rank()</code>. Pak stačí vzorec z úlohy 2.1.a použít "
             "na pořadí místo na hodnoty. Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte, co chybí, "
             "a spusťte ho." + _pre(skeleton),
        solution=f"Spearmanova korelace vyjde <b>{_c(rho, 2)}</b>, tedy dokonalý vztah. Každý zákazník má stejné "
                 f"pořadí u dnů i u hodin (první zákazník je třetí, druhý pátý a tak dál), protože čím víc dní zákazník poslouchal, tím víc hodin. "
                 f"Zákazník s 300 hodinami má prostě nejvyšší pořadí 5, stejně jako kdyby poslouchal 13 hodin, a jeho extrémní "
                 f"hodnota se do výpočtu vůbec nedostane. <b>Spearmanova korelace</b> proto měří, jestli se dva "
                 f"atributy pohybují stejným směrem, ne jestli leží na přímce, a extrémní hodnoty ji nezkreslí. "
                 f"Pearsonova korelace stejných dat vyšla jen {_c(r, 2)}. Stejný výpočet dělá "
                 f"<code>corr(method=\"spearman\")</code>.")
    task.full_code = full
    return task.show()


def task_threshold_counts(pairs, thresholds=(0.4, 0.6, 0.7, 0.8)):
    """Úloha 2.1.d: kolik dvojic vybere hranice 0,4 až 0,8 (objevit mezeru v |r| mezi 0,41 a 0,72)."""
    counts = tuple(int((pairs["r"].abs() >= t).sum()) for t in thresholds)
    signed = tuple(int((pairs["r"] >= t).sum()) for t in thresholds)
    absr = pairs["r"].abs().sort_values(ascending=False).reset_index(drop=True)
    gap_lo, gap_hi = absr[counts[2]], absr[counts[2] - 1]
    skeleton = '''for threshold in (0.4, 0.6, 0.7, 0.8):
    print(threshold, ___)   # kolik dvojic má |r| aspoň threshold'''
    full = '''for threshold in (0.4, 0.6, 0.7, 0.8):
    print(threshold, (pairs["r"].abs() >= threshold).sum())   # kolik dvojic má |r| aspoň threshold'''
    labels = [f"|r| ≥ {_c(t, 1)}" for t in thresholds]
    n_attr = len(set(pairs.iloc[:, 0]) | set(pairs.iloc[:, 1]))     # počet atributů v matici (jedničky na úhlopříčce)
    in_band = [int(((pairs["r"].abs() >= t) & (pairs["r"].abs() < u)).sum())
               for t, u in zip(thresholds, list(thresholds[1:]) + [1.01])]
    fb = [[] for _ in thresholds]
    for i, (c, s) in enumerate(zip(counts, signed)):
        if s != c:
            fb[i].append((s, "Počítali jste jen kladné korelace. Silná je i záporná korelace, třeba −0,93, "
                             "protože o síle rozhoduje |r|. Absolutní hodnotu sloupce vrátí metoda "
                             "<code>abs()</code>, tedy <code>pairs[\"r\"].abs()</code>."))
        fb[i].append((2 * c, "Počítali jste v celé korelační matici, kde je každá dvojice dvakrát (nad i pod "
                             "úhlopříčkou). Použijte tabulku <code>pairs</code>, kde je každá dvojice jednou."))
        fb[i].append((2 * c + n_attr, "Počítali jste v celé korelační matici, kde je každá dvojice dvakrát a na "
                                      "úhlopříčce jsou navíc jedničky. Použijte tabulku <code>pairs</code>."))
        if in_band[i] != c:
            fb[i].append((in_band[i], "Spočítali jste dvojice jen mezi touto a další hranicí. Úloha se ptá na "
                                      "všechny dvojice, které hranici splní, tedy s |r| aspoň tak velkým."))
    task = _CodeNumbers(counts, labels, tolerance=0, feedback_tol=0.5, decimals=(0, 0, 0, 0), field_feedback=fb,
                        parts=[f"Hranice {_c(t, 1)} vybere <b>{c}</b> dvojic." for t, c in zip(thresholds, counts)],
                        hint="Tabulka <code>pairs</code> má ve sloupci <code>r</code> korelaci každé dvojice. "
                             "Absolutní hodnotu vrátí <code>abs()</code> a počet splněných podmínek "
                             "<code>sum()</code>. Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte, co "
                             "chybí, a spusťte ho." + _pre(skeleton),
                        solution=f"Hranice 0,6 i 0,7 vyberou stejné dvojice, protože mezi dvojicí s |r| = {_c(gap_hi, 2)} a "
                                 f"další s |r| = {_c(gap_lo, 2)} je <b>mezera</b>, ve které neleží žádná dvojice. "
                                 f"Hranice uvnitř mezery je <b>stabilní</b>: malá změna hranice ani malá změna dat "
                                 f"nic nezmění. Hranice mimo mezeru stabilní nejsou. Hranice 0,4 leží těsně pod "
                                 f"dvojicemi s |r| = {_c(gap_lo, 2)}, a proto vybere {counts[0]} dvojic. Kdyby "
                                 f"korelace vyšla o dvě setiny nižší, vybrala by jen {counts[2]}. Hranice 0,8 zase "
                                 f"závisí na tom, jestli dvojice s |r| kolem 0,8 vyjde o setinu výš, nebo níž. "
                                 f"Dál proto budeme pracovat s hranicí <b>|r| ≥ 0,7</b>. Odpovídá doporučení "
                                 f"Dormann et al. (2013) a leží v mezeře, takže vybere všech {counts[2]} dvojic "
                                 f"nad ní.")
    task.full_code = full
    return task.show()


class _ChiTask(_MethodNumbersTask):
    """Dvě políčka s různou velikostí čísel: každé má vlastní toleranci."""

    def __init__(self, *args, tolerances=(0, 0), **kw):
        super().__init__(*args, **kw)
        self.tolerances = tolerances

    def _is_correct(self, i, v):
        return abs(v - self.answer[i]) <= self.tolerances[i]


def task_expected_churn(df):
    """Úloha 2.4.b: očekávaný počet odcházejících s vypnutým prodlužováním a chí² pro auto_renew
    (tabulka auto_renew × churn bez zákazníků s chybějícím auto_renew)."""
    table = pd.crosstab(df["auto_renew"].dropna(), df.loc[df["auto_renew"].notna(), TARGET]).to_numpy(float)
    n = table.sum()
    expected = np.outer(table.sum(1), table.sum(0)) / n
    cells = (table - expected) ** 2 / expected
    chi2 = cells.sum()
    e_off = expected[0, 1]
    share = table[:, 1].sum() / n
    n_off = table[0].sum()
    share_all = df[TARGET].mean()
    def chi_from(exp):
        return ((table - exp) ** 2 / exp).sum()
    value_range = lambda x, rel=0.005: (x * (1 - rel), x * (1 + rel))
    method = _method(
        f"podíl odcházejících v tabulce je {fmt_number(int(table[:, 1].sum()))} ÷ {fmt_number(int(n))}. Bez vlivu "
        f"by stejný podíl odcházel v obou skupinách, takže v políčku vypnuto × odešel čekáme {fmt_number(int(n_off))} "
        f"× tento podíl. Stejně spočítejte i zbylá tři políčka (vypnuto × zůstal, zapnuto × odešel, zapnuto × "
        f"zůstal), u zůstávajících s podílem 1 − podíl odcházejících. Pro každé políčko pak spočítejte "
        f"(skutečnost − bez vlivu)² ÷ bez vlivu a všechna čtyři čísla sečtěte.")
    return _ChiTask(
        (round(e_off), round(chi2)), ["bez vlivu: vypnuto, odešel", "chí² pro auto_renew"],
        tolerances=(2, chi2 * 0.005), feedback_tol=2, decimals=(0, 0), method=method,
        field_feedback=[
            [(table[0, 1], "To je počet, kolik jich opravdu odešlo. Ptáme se, kolik bychom jich čekali, kdyby "
                           "prodlužování na odchod nemělo vliv."),
             (value_range(n_off * share_all, 0.0005), "Podíl 8,95 % je ze všech zákazníků, i z těch, kterým "
                                                 "<code>auto_renew</code> chybí. Spočítejte podíl jen z tabulky."),
             (value_range(n_off * 0.09, 0.0005), "Podíl odcházejících zaokrouhlený na 9 % je moc hrubý. Spočítejte "
                                            "ho z tabulky přesně."),
             (value_range(table[0, 0] * share, 0.002), "67 174 jsou jen zákazníci s vypnutým prodlužováním, kteří "
                                                  "zůstali. Vezměte celou skupinu, tedy oba sloupce řádku 0."),
             (value_range(table[0, 0] * 0.09, 0.002), "67 174 jsou jen zákazníci s vypnutým prodlužováním, kteří "
                                                 "zůstali. Vezměte celou skupinu, tedy oba sloupce řádku 0, "
                                                 "a podíl odcházejících spočítejte z tabulky přesně."),
             (value_range(n_off * table[:, 1].sum() / table[:, 0].sum(), 0.001),
              "Odešlé jste vydělili jen zákazníky, kteří zůstali. Podíl odcházejících je počet odešlých ÷ počet "
              "<b>všech</b> zákazníků v tabulce, tedy obou sloupců."),
             (value_range(expected[1, 1], 0.001), "To je očekávání pro políčko zapnuto, odešel. Do prvního políčka "
                                             "patří vypnuto, odešel."),
             (value_range(expected[0, 0], 0.001), "To je očekávání pro políčko vypnuto, zůstal. Do prvního políčka "
                                             "patří vypnuto, odešel."),
             (value_range(expected[1, 0], 0.001), "To je očekávání pro políčko zapnuto, zůstal. Do prvního políčka "
                                             "patří vypnuto, odešel."),
             (value_range(n_off / 2, 0.001), "Polovina by odcházela jen tehdy, kdyby churn byl 50 %. V našich datech "
                                        "odchází mnohem méně zákazníků."),
             (value_range(table[0, 1] * share, 0.002), "Podíl odcházejících je potřeba vzít ze všech zákazníků "
                                                  "s vypnutým prodlužováním, ne jen z těch, kteří odešli.")],
            [(value_range(cells[0, 1]), "To je jen políčko vypnuto × odešel. Stejně spočítejte i zbylá tři políčka "
                                   "a všechna čtyři sečtěte."),
             (value_range(chi_from(np.outer(table.sum(1), [1 - share_all, share_all]))),
              "Počítali jste s podílem 8,95 % ze všech zákazníků. Vezměte podíl z tabulky."),
             (value_range(((table - expected) ** 2 / table).sum()), "Dělte očekáváním (bez vlivu), ne skutečností."),
             (value_range((abs(table - expected) / expected).sum(), 0.02),
              "Rozdíl je potřeba umocnit na druhou."),
             (value_range((np.sqrt(abs(table - expected)) / expected).sum(), 0.02),
              "Rozdíl se umocňuje na druhou, ne odmocňuje."),
             (value_range(((table - e_off) ** 2 / e_off).sum(), 0.002),
              "Každé políčko má vlastní očekávání. 10 046 platí jen pro vypnuto × odešel. Pro ostatní políčka "
              "vezměte počet zákazníků v řádku × podíl odešlých (u sloupce odešel), nebo × podíl zůstávajících "
              "(u sloupce zůstal)."),
             ((-1, 1), "Samotné rozdíly se v součtu vždycky vyruší na nulu. Proto se umocňují na druhou.")]],
        parts=[f"Bez vlivu by mezi {fmt_number(int(n_off))} zákazníky s vypnutým prodlužováním odešlo "
               f"{fmt_number(int(n_off))} × {fmt_percent(share, 2)} ≈ <b>{fmt_number(round(e_off))}</b>, "
               f"ve skutečnosti jich odešlo {fmt_number(int(table[0, 1]))}, tedy {_c(table[0, 1] / e_off, 1)}× víc.",
               f"Čtyři políčka dají {fmt_number(round(cells[0, 1]))} + {fmt_number(round(cells[0, 0]))} + "
               f"{fmt_number(round(cells[1, 1]))} + {fmt_number(round(cells[1, 0]))} ≈ "
               f"<b>{fmt_number(round(chi2))}</b>."],
        hint="Bez vlivu by v obou skupinách odcházel stejný podíl zákazníků jako v celé tabulce. Součet přes "
             "políčka je nejsnazší se dvěma řadami čísel ve stejném pořadí políček, protože pandas pak počítá "
             "po prvcích. Místo ___ doplňte skutečné a očekávané počty a spusťte kód." + _pre(
            'observed = pd.Series([___, ___, ___, ___],\n'
            '                     index=["vypnuto, odešel", "vypnuto, zůstal", "zapnuto, odešel", "zapnuto, zůstal"])\n'
            'expected = pd.Series([___, ___, ___, ___], index=observed.index)\n'
            '\n'
            'chi2 = ((observed - expected) ** 2 / expected).sum()\n'
            'expected, chi2'),
        solution=f"Přesně takhle postupuje <b>chí-kvadrát test</b>: pro každé políčko kontingenční tabulky spočítá, "
                 f"kolik zákazníků bychom čekali, kdyby atribut s churnem nesouvisel. Od skutečnosti toto "
                 f"očekávání odečte, rozdíl umocní na druhou a vydělí očekáváním. Výsledky všech políček pak "
                 f"sečte a tento součet je chí². Rozdíl se umocňuje, aby se kladné a záporné odchylky nevyrušily, a dělí se "
                 f"očekáváním, protože o sto zákazníků víc je hodně u malého políčka a skoro nic u velkého. Nejvíc "
                 f"chí² ({_c(100 * cells[0, 1] / chi2, 0)} %) dá políčko vypnuto × odešel. Chí² ale roste "
                 f"s počtem zákazníků, proto se z něj počítá <b>Cramérovo V</b> = √(chí² ÷ počet zákazníků) = "
                 f"√({fmt_number(round(chi2))} ÷ {fmt_number(int(n))}) = {_c(np.sqrt(chi2 / n), 2)}, které leží "
                 f"mezi 0 a 1 a nezávisí na velikosti dat. Tabulka níže je spočítaná jen na trénovacích "
                 f"datech, takže čísla vyjdou trochu jinak.").show()


def task_average_precision_toy():
    """Úloha 2.5.a: PR-AUC (average precision) ručně pro šest seřazených zákazníků, dvě pořadí."""
    def ap(order):
        hits, total = 0, 0.0
        for i, churned in enumerate(order, 1):
            if churned:
                hits += 1
                total += hits / i
        return total / hits
    good, bad = [1, 0, 1, 1, 0, 0], [0, 0, 0, 1, 1, 1]
    ap_good, ap_bad = ap(good), ap(bad)
    mean_all = lambda o: sum(sum(o[:i]) / i for i in range(1, len(o) + 1)) / len(o)
    method = _method("projděte seznam shora. Pokaždé, když narazíte na zákazníka, který odešel, spočítejte "
                     "precision mezi zákazníky od začátku seznamu až po něj: kolik z nich odešlo ÷ kolik jich je. "
                     "Například když je druhý odcházející na 3. místě, je precision 2 ÷ 3. PR-AUC je průměr těchto "
                     "hodnot, po jedné za každého odcházejícího.")
    return _MethodNumbersTask(
        (round(ap_good, 3), round(ap_bad, 3)), ["pořadí modelu A", "pořadí modelu B"],
        tolerance=0.006, feedback_tol=0.006, decimals=(3, 3), method=method,
        field_feedback=[[(round(mean_all(good), 3), "Průměrovali jste precision na všech šesti místech. Počítejte "
                                                    "ji jen na místech, kde je odcházející zákazník."),
                         (0.5, "To je podíl odcházejících mezi šesti zákazníky. PR-AUC ale záleží na tom, kde "
                               "v seznamu odcházející jsou.")],
                        [(round(mean_all(bad), 3), "Průměrovali jste precision na všech šesti místech. Počítejte "
                                                   "ji jen na místech, kde je odcházející zákazník."),
                         (0, "Model B sice začíná třemi zůstávajícími, ale na místech 4 až 6 odcházející najde. "
                             "Precision na těchto místech není nula.")]],
        parts=[f"Model A: odcházející jsou na místech 1, 3 a 4, precision je tam 1, 2 ÷ 3 a 3 ÷ 4 a průměr "
               f"<b>{_c(ap_good, 3)}</b>.",
               f"Model B: odcházející jsou na místech 4, 5 a 6, precision je tam 1 ÷ 4, 2 ÷ 5 a 3 ÷ 6 a průměr "
               f"<b>{_c(ap_bad, 3)}</b>."],
        hint="Hodnotí se jen místa, kde stojí zákazník, který odešel.",
        solution="Právě jste spočítali <b>PR-AUC</b> tak, jak ji počítá funkce <code>average_precision_score()"
                 "</code>. Odměňuje model, který odcházející zákazníky seřadí nahoru, a vůbec ji nezajímá, kolik "
                 "zůstávajících je správně dole. Model, který zákazníky seřadí náhodně, dostane v průměru PR-AUC "
                 "rovné podílu odcházejících: tady 0,5, v našich datech 0,0895. Na rozdíl od accuracy se tedy "
                 "u nevyvážených tříd nedá „nafouknout“ tím, že model řekne všem „zůstane“.").show()


def task_lasso_penalty_toy():
    """Úloha 2.6.a: od jaké síly pokuty λ se atributu přestane vyplácet nenulová váha (zjednodušený Lasso)."""
    method = _method("atribut se vyplatí, dokud snížení chyby je větší než pokuta λ × váha. Hranice je tam, kde "
                     "se obě strany rovnají: λ × váha = snížení chyby, tedy λ = snížení chyby ÷ váha.")
    return _MethodNumbersTask(
        (1.5, 0.5), ["atribut A vypadne od λ", "atribut B vypadne od λ"], tolerance=0.011, feedback_tol=0.011,
        decimals=(2, 2), method=method,
        field_feedback=[[(0.67, "Dělili jste obráceně: váha ÷ snížení chyby. Má to být snížení chyby ÷ váha."),
                         (6.0, "Násobili jste. Pokuta λ × 2 má být rovna snížení chyby 3, tedy λ = 3 ÷ 2."),
                         (3.0, "Zapomněli jste, že A má váhu 2. Pokuta je λ × 2.")],
                        [(2.0, "Dělili jste obráceně. Pokuta je λ × váha a musí být větší než snížení chyby 0,5.")]],
        parts=["Atribut A ušetří chybu 3 a pokuta je λ × 2. Vydrží do <b>λ = 1,5</b>.",
               "Atribut B ušetří chybu 0,5 a pokuta za jeho váhu je λ × 1. Vypadne od <b>λ = 0,5</b>."],
        hint="Atribut model ponechá jen tehdy, když mu sníží chybu víc, než kolik za jeho váhu zaplatí na pokutě.",
        solution="Lasso tedy atributy nevyřazuje „trochu“: buď se váha vyplatí, nebo dostane <b>přesně nulu</b> "
                 "a model atribut vůbec nepoužije. Čím silnější pokuta, tím víc atributů vypadne, a nejdéle "
                 "vydrží ty, které model zlepší nejvíc za nejmenší váhu. Skutečné Lasso váhy navíc zmenšuje "
                 "plynule a hledá nejlepší kompromis pro všechny atributy najednou, princip je ale stejný.").show()


def task_arbiter_rule(selector):
    """Úloha 2.7.a: podle pořadí rozhodčí metody určit, který atribut z dvojice zůstane, a jestli projde ořezem."""
    metody = selector.state_["metody"]
    rank = lambda m, a: metody[m]["poradi"].index(a) + 1
    pair1, pair2 = ("finished_share", "skip_share"), ("no_payment", "payment_method")
    winner = lambda m, p: min(p, key=lambda a: rank(m, a))
    default = selector.state_["kombinace"][selector.state_["meta"]["vychozi"]]
    final = default["sada"].split("|")
    pm_in = "ano" if winner("RGB", pair2) in final else "ne"
    options = {
        "finished_share × skip_share, rozhodčí RFE (GB)": list(pair1),
        "finished_share × skip_share, rozhodčí MI": list(pair1),
        "no_payment × payment_method, rozhodčí RFE (GB)": list(pair2),
        "je vítěz poslední dvojice i ve výsledné sadě?": ["ano", "ne"],
    }
    answer = (winner("RGB", pair1), winner("MI", pair1), winner("RGB", pair2), pm_in)
    return _MethodChoicesTask(
        answer, options,
        feedback=[(0, pair1[0] if answer[0] == pair1[1] else pair1[1],
                   "Vyřazuje se atribut, který je v pořadí rozhodčí metody níž, tedy má větší číslo místa."),
                  (3, "ano" if pm_in == "ne" else "ne",
                   "Krokem duplicit atribut prošel, pak ale přichází ořez. Je dost vysoko v pořadí, aby se vešel "
                   "do sady, kterou vybere pravidlo jedné směrodatné chyby?")],
        method=_method("u každé dvojice porovnejte místa obou atributů v tabulce. Zůstane ten s menším číslem "
                       "místa. U poslední otázky si vzpomeňte, že po odstranění duplicit přijde ořez: zůstane "
                       f"jen prvních {len(final)} atributů v pořadí rozhodčí metody."),
        parts=[f"Podle RFE (GB) zůstane <b>{answer[0]}</b> ({rank('RGB', answer[0])}. místo proti "
               f"{rank('RGB', [a for a in pair1 if a != answer[0]][0])}.).",
               f"Podle MI zůstane <b>{answer[1]}</b> ({rank('MI', answer[1])}. místo proti "
               f"{rank('MI', [a for a in pair1 if a != answer[1]][0])}.), tedy opačný atribut.",
               f"Z rodokmenové dvojice zůstane <b>{answer[2]}</b>.",
               f"Do výsledné sady se ale <b>{'dostane' if pm_in == 'ano' else 'nedostane'}</b>: ořez ponechá "
               f"jen prvních {len(final)} atributů."],
        hint="Z každé dvojice se vyřadí ten atribut, který je v pořadí rozhodčí metody níž.",
        solution="Krok duplicit tedy neřekne, který atribut je „lepší“ obecně, ale jen podle zvolené rozhodčí "
                 "metody, a jiná rozhodčí metoda může z dvojice ponechat opačný atribut. Ověřit si to můžete "
                 "v pomůcce 2.2.B: v seznamu vyřazených atributů je u každého krok a důvod.").show()


def task_arbiter_mi(selector):
    """Úloha 2.7.b: tipnout a zdůvodnit, jestli s rozhodčí metodou MI zůstane víc atributů než s RFE (GB)."""
    k = selector.state_["kombinace"]
    n_default = len(k[selector.state_["meta"]["vychozi"]]["sada"].split("|"))
    mi = k["111|MI|1"]
    n_mi = len(mi["sada"].split("|"))
    options = ["Víc atributů: MI hodnotí každý atribut zvlášť, a atributy, které pomáhají až s ostatními, "
               "přijdou na řadu pozdě.",
               "Méně atributů: MI dá nahoru atributy, které s churnem souvisí nejsilněji, a ty stačí.",
               "Stejně atributů: ořez vždy hodnotí gradient boosting, takže vybere stejnou sadu.",
               "Víc atributů: MI nepozná duplicity, a ty proto ve výsledné sadě zůstanou."]
    answer = options[0] if n_mi > n_default else (options[1] if n_mi < n_default else options[2])
    return _MethodChoice(
        answer, options,
        feedback={options[3]: "Duplicity odstraní už první krok postupu, ještě před ořezem. Na rozhodčí metodě "
                              "záleží jen to, který atribut z dvojice zůstane.",
                  options[2]: "Gradient boosting sice hodnotí každou sadu, ale atributy přidává v pořadí rozhodčí "
                              "metody. S jiným pořadím je jiná i křivka, kterou ořez hodnotí."},
        method=_method("ořez bere atributy v pořadí rozhodčí metody a zastaví se, jakmile přidané atributy "
                       "zlepší PR-AUC méně, než je směrodatná chyba. Zamyslete se, kde v pořadí MI jsou atributy "
                       "<code>days_since_last_active</code> a <code>trend</code>, které gradient boosting "
                       "využívá, i když samy o sobě s churnem skoro nesouvisí (kapitola 2.4)."),
        hint="Ořez přidává atributy v pořadí rozhodčí metody. Jak rychle poroste PR-AUC, když jsou užitečné "
             "atributy v pořadí pozdě?",
        solution=f"S rozhodčí metodou MI zůstane <b>{n_mi}</b> atributů místo {n_default} (ověříte v pomůcce "
                 f"2.2.B). MI řadí atributy podle toho, jak silně souvisí s churnem každý sám. Atributy jako "
                 f"<code>days_since_last_active</code> nebo <code>trend</code>, které modelu pomáhají až spolu "
                 f"s ostatními, dá na konec, a křivka PR-AUC proto roste pomalu. Ořez musí jít daleko, než "
                 f"dosáhne hranice jedné směrodatné chyby, a cestou vezme i atributy, které moc nepřidají.").show()


def task_lasso_dropout(path):
    """Úloha 2.6.b (verze 2): který z atributů, které zůstanou při nejsilnější pokutě, při slabší pokutě vypadne."""
    c_order = sorted(path.index)
    strong_, weak = path.loc[c_order[0]], path.loc[c_order[-1]]
    at_strong = [a for a in strong_.sort_values(ascending=False).index if strong_[a] > 1e-6]

    def drops_out(atribut):
        return next((c for c in c_order if path.loc[c, atribut] <= 1e-6), None)

    answer_ = next(a for a in at_strong if drops_out(a) is not None)
    kinds = next(a for a in at_strong if a != answer_)
    c_out = drops_out(answer_)
    new_ = next(a for a in weak.sort_values(ascending=False).index if strong_[a] <= 1e-6)
    options_ = sorted({answer_, kinds, new_, "last_plan_days" if new_ != "last_plan_days" else "discount"})
    feedback = {
        kinds: f"<code>{kinds}</code> zůstane při nejsilnější pokutě, ale cestou doleva nikdy nezešedne, "
               "naopak jeho pruh roste. Hledejte druhý z atributů, které vpravo zůstanou.",
        new_: f"<code>{new_}</code> je opak: při nejsilnější pokutě je šedý a objeví se až při slabší. "
              "Hledejte atribut, který vpravo zůstane a cestou doleva zešedne.",
    }
    c_text = str(c_out).replace(".", ",")
    return _MethodChoice(
        answer_, options_, feedback=feedback,
        method=_method("úplně vpravo mají pruh jen dva atributy. Posouvejte posuvník po jednom kroku doleva a "
                       "u obou sledujte, jestli nezešední (napíše se u něj „vypadl“)."),
        hint="Úplně vpravo zůstanou jen dva atributy. Sledujte, který z nich při posunu doleva zešedne.",
        solution=f"Je to <code>{answer_}</code>. Při nejsilnější pokutě ho model používá spolu s <code>{kinds}"
                 f"</code>, ale při C = {c_text} má váhu nula. Dokud je pokuta silná, vyplatí se platit jen za "
                 "jeden atribut s informací o ceně. Když zeslábne, může si model dovolit víc atributů a cenu si "
                 f"z nich poskládá. <code>{answer_}</code> je pak zbytečný, protože nese stejnou informaci. Lasso "
                 "tedy ze skupiny podobných atributů nevybírá jeden natrvalo, záleží na síle pokuty, a hledání "
                 "duplicit z kapitol 2.1 až 2.3 proto zůstává potřeba.").show()
