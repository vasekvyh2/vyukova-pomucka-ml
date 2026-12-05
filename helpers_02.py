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
import plotly.express as px
import plotly.graph_objects as go
from IPython.display import HTML, display
from scipy.stats import chi2_contingency
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from helpers_common import (
    CATEGORICAL_FEATURES,
    MIN_CATEGORY_SHARE,
    RESULTS_DIR,
    SEED,
    SELECTED_FEATURES_FILE,
    TARGET,
    TEST_SIZE,
    THRESHOLD,
    ChoiceTask,
    ChoicesTask,
    GuidedTask,
    NumbersTask,
    Task,
    _c,
    fmt_number,
    fmt_percent,
)

__all__ = [
    "use_data",
    "plot_correlation_matrix",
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
    "task_correlation_threshold",
    "task_combination_count",
    "task_lasso_dropout",
    "task_forward_last_paid",
    "task_greedy_abc",
    "task_count_models",
    "task_duplicate_choices",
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


def plot_correlation_matrix(korelace, prah=0.7):
    """Barevná korelační matice; dvojice s |r| nad prahem jsou zvýrazněné rámečkem."""
    nazvy = list(korelace.columns)
    hodnoty = korelace.to_numpy()
    fig = go.Figure(go.Heatmap(
        z=hodnoty, x=nazvy, y=nazvy,
        zmin=-1, zmax=1, colorscale="RdBu_r",
        text=np.round(hodnoty, 2), texttemplate="%{text}", textfont_size=9,
        hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>",
        colorbar=dict(title="r"),
    ))
    for i in range(len(nazvy)):          # rámeček kolem silně korelovaných dvojic
        for j in range(len(nazvy)):
            if i != j and abs(hodnoty[i, j]) >= prah:
                fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                              line=dict(color="black", width=2))
    fig.update_layout(
        title=f"Spearmanova korelace číselných atributů (rámeček: |r| ≥ {str(prah).replace('.', ',')})",
        yaxis_autorange="reversed",
        xaxis=dict(tickangle=-45, fixedrange=True), yaxis_fixedrange=True,
        template="plotly_white", height=800, width=900,
    )
    fig.show(config={"scrollZoom": False, "displayModeBar": False})


def compute_vif(X):
    """VIF každého atributu: jak dobře ho lze dopočítat z ostatních atributů dohromady.

    Pro každý atribut spočítáme lineární regresi z ostatních atributů. R² říká, jakou
    část atributu ostatní vysvětlí (1 = dá se dopočítat úplně), a VIF = 1 / (1 − R²).
    """
    Z = ((X - X.mean()) / X.std()).to_numpy()
    vysledky = {}
    for j, nazev in enumerate(X.columns):
        y = Z[:, j]
        ostatni = np.delete(Z, j, axis=1)
        koef, *_ = np.linalg.lstsq(ostatni, y, rcond=None)
        r2 = 1 - ((y - ostatni @ koef) ** 2).sum() / (y ** 2).sum()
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


SELECTION_SAMPLE_SIZE = 50_000   # velikost trénovacího i validačního vzorku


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
    idx_tr, zbytek = train_test_split(np.arange(len(df)), train_size=n, stratify=y, random_state=SEED)
    idx_va, zbytek = train_test_split(zbytek, train_size=n, stratify=y.iloc[zbytek], random_state=SEED)
    idx_te, _ = train_test_split(zbytek, train_size=TEST_SIZE, stratify=y.iloc[zbytek], random_state=SEED)

    ciselne = [a for a in atributy if a not in kategoricke]
    kategorie = {}
    for k in kategoricke:
        podily = df[k].value_counts(normalize=True)
        kategorie[k] = list(podily[podily >= MIN_CATEGORY_SHARE].index)

    def matice(idx):
        casti = df.iloc[idx]
        X = casti[ciselne].fillna(0).astype(float)
        for k in kategoricke:
            for hodnota in kategorie[k]:
                X[f"{k}={hodnota}"] = (casti[k] == hodnota).astype(float)
        return X.reset_index(drop=True)

    X_tr, X_va, X_te = matice(idx_tr), matice(idx_va), matice(idx_te)
    mapa = {s: (s.split("=")[0] if "=" in s else s) for s in X_tr.columns}
    skaler = StandardScaler().fit(X_tr)
    data = SimpleNamespace(
        atributy=list(atributy), ciselne=ciselne, kategoricke=list(kategoricke),
        surova_tr=df.iloc[idx_tr][list(atributy)].reset_index(drop=True),
        X_tr=X_tr, X_va=X_va,
        Z_tr=pd.DataFrame(skaler.transform(X_tr), columns=X_tr.columns),
        Z_va=pd.DataFrame(skaler.transform(X_va), columns=X_va.columns),
        X_te=X_te, Z_te=pd.DataFrame(skaler.transform(X_te), columns=X_te.columns),
        y_tr=y.iloc[idx_tr].reset_index(drop=True), y_va=y.iloc[idx_va].reset_index(drop=True),
        y_te=y.iloc[idx_te].reset_index(drop=True),
        mapa=mapa,
        sloupce={a: [s for s in X_tr.columns if mapa[s] == a] for a in atributy},
        _skore_cache={},
    )
    # anglické názvy pro kód v notebooku
    data.features, data.numeric, data.categorical = data.atributy, data.ciselne, data.kategoricke
    data.raw_tr, data.columns_of, data.column_map = data.surova_tr, data.sloupce, data.mapa
    print(f"Trénovací vzorek: {fmt_number(n)}, validační: {fmt_number(n)}, testovací: {fmt_number(TEST_SIZE)} zákazníků "
          f"(všechny stratifikované, churn {fmt_percent(data.y_tr.mean())}).")
    print(f"{len(atributy)} atributů ({len(ciselne)} číselných, {len(kategoricke)} kategorických) "
          f"→ {X_tr.shape[1]} sloupců po one-hot kódování.")
    return data


def _sloupce(data, atributy):
    return [s for a in atributy for s in data.sloupce[a]]


def _skore(data, model, atributy, standardizovat):
    """Natrénuje model na vybraných atributech a vrátí PR-AUC na validačním vzorku a model."""
    sloupce = _sloupce(data, atributy)
    A, B = (data.Z_tr, data.Z_va) if standardizovat else (data.X_tr, data.X_va)
    m = model().fit(A[sloupce], data.y_tr)
    return average_precision_score(data.y_va, m.predict_proba(B[sloupce])[:, 1]), m, sloupce


def _gb_rozhodci():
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


def standard_error(y, pravdepodobnosti, opakovani=N_BOOTSTRAP):
    """Směrodatná chyba PR-AUC odhadnutá bootstrapem: validační vzorek se opakovaně
    náhodně převzorkuje (s opakováním) a sleduje se, jak moc PR-AUC kolísá."""
    y, p = np.asarray(y), np.asarray(pravdepodobnosti)
    rng = np.random.default_rng(SEED)
    hodnoty = []
    for _ in range(opakovani):
        i = rng.integers(0, len(y), len(y))
        hodnoty.append(average_precision_score(y[i], p[i]))
    return float(np.std(hodnoty))


def _vyber_z_krivky(historie, se):
    """Pravidlo jedné směrodatné chyby: nejmenší sada, jejíž PR-AUC je od nejlepšího
    horší nejvýš o jednu směrodatnou chybu. Vrací (vybraná sada, hranice)."""
    hranice = historie["PR-AUC"].max() - se
    vhodne = historie[historie["PR-AUC"] >= hranice]
    return vhodne.sort_values("počet atributů").iloc[0]["sada"], hranice


def _postupny_vyber(data, smer, model="LR", zacatek=None):
    """Dopředná selekce / zpětná eliminace celých atributů se zvoleným modelem.

    zacatek = atribut, kterým dopředná selekce povinně začne (jinak si první vybere sama).
    Výsledky všech kandidátů v každém kroku se uloží do historie.attrs["kandidati"].
    """
    tvorba, standardizovat = WRAPPER_MODELS[model]
    vybrane = [] if smer == "dopredu" else list(data.atributy)
    zbyva = list(data.atributy) if smer == "dopredu" else []
    radky, vsechny_kroky = [], []
    if smer == "dozadu":
        radky.append((len(vybrane), _skore(data, tvorba, vybrane, standardizovat)[0], "–", list(vybrane)))
    if smer == "dopredu" and zacatek:
        skore = _skore(data, tvorba, [zacatek], standardizovat)[0]
        vybrane.append(zacatek); zbyva.remove(zacatek)
        radky.append((1, skore, zacatek, list(vybrane)))
        vsechny_kroky.append({zacatek: skore})
    while (zbyva if smer == "dopredu" else len(vybrane) > 1):
        if smer == "dopredu":
            kandidati = {a: _skore(data, tvorba, vybrane + [a], standardizovat)[0] for a in zbyva}
            a = max(kandidati, key=kandidati.get)     # přidáme atribut, se kterým je model nejlepší
            vybrane.append(a); zbyva.remove(a)
        else:
            kandidati = {a: _skore(data, tvorba, [x for x in vybrane if x != a], standardizovat)[0] for a in vybrane}
            a = max(kandidati, key=kandidati.get)     # odebereme atribut, bez kterého je model nejlepší
            vybrane.remove(a)
        vsechny_kroky.append(kandidati)
        radky.append((len(vybrane), kandidati[a], a, list(vybrane)))
    historie = pd.DataFrame(radky, columns=["počet atributů", "PR-AUC", "změna", "sada"])
    historie.attrs["kandidati"] = vsechny_kroky
    return historie


def _rfe(data, model):
    """RFE nad celými atributy: natrénuj, odeber atribut s nejmenší důležitostí, opakuj."""
    tvorba, standardizovat = WRAPPER_MODELS[model]
    atributy, radky = list(data.atributy), []
    while atributy:
        skore, m, sloupce = _skore(data, tvorba, atributy, standardizovat)
        vaha = np.abs(m.coef_[0]) if hasattr(m, "coef_") else m.feature_importances_
        dulezitost = pd.Series(vaha, index=sloupce).groupby(lambda s: data.mapa[s]).sum()
        nejslabsi = dulezitost.idxmin()
        radky.append((len(atributy), skore, nejslabsi, list(atributy)))
        atributy.remove(nejslabsi)
    return pd.DataFrame(radky, columns=["počet atributů", "PR-AUC", "změna", "sada"])


def _spust(nazev, uloha, data, model):
    t = time.time()
    historie = uloha()
    cas = time.time() - t
    # směrodatná chyba PR-AUC nejlepší sady na křivce
    tvorba, standardizovat = WRAPPER_MODELS[model]
    nejlepsi_sada = historie.loc[historie["PR-AUC"].idxmax(), "sada"]
    _, m, sloupce = _skore(data, tvorba, nejlepsi_sada, standardizovat)
    B = data.Z_va if standardizovat else data.X_va
    se = standard_error(data.y_va, m.predict_proba(B[sloupce])[:, 1])
    vybrane, hranice = _vyber_z_krivky(historie, se)
    v = SimpleNamespace(historie=historie, vybrane=vybrane, se=se, hranice=hranice, cas=cas)
    print(f"{nazev:<24} hotovo za {cas:6.1f} s, směrodatná chyba {_c(se)}, vybráno {len(vybrane)} atributů",
          flush=True)
    return v


def wrapper_result(data, history, model, name, seconds=float("nan")):
    """Z historie wrapper metody (počet atributů, PR-AUC, změna, sada) spočítá směrodatnou chybu
    nejlepší sady a vybere sadu pravidlem jedné směrodatné chyby."""
    tvorba, standardizovat = WRAPPER_MODELS[model]
    nejlepsi_sada = history.loc[history["PR-AUC"].idxmax(), "sada"]
    _, m, sloupce = _skore(data, tvorba, nejlepsi_sada, standardizovat)
    B = data.Z_va if standardizovat else data.X_va
    se = standard_error(data.y_va, m.predict_proba(B[sloupce])[:, 1])
    vybrane, hranice = _vyber_z_krivky(history, se)
    print(f"{name:<24} {seconds:6.1f} s, směrodatná chyba {_c(se)}, vybráno {len(vybrane)} atributů", flush=True)
    return SimpleNamespace(historie=history, vybrane=vybrane, se=se, hranice=hranice, cas=seconds)


def forward_selection(data, model="LR", zacatek=None):
    """Dopředná selekce: začne bez atributů a v každém kroku přidá ten, se kterým je model nejlepší.
    Se zacatek="atribut" povinně začne tímto atributem a dál pokračuje sama."""
    nazev = f"dopředná selekce ({model})" + (f", začátek {zacatek}" if zacatek else "")
    return _spust(nazev, lambda: _postupny_vyber(data, "dopredu", model, zacatek), data, model)


def forward_selection_steps(vysledek, kroku=2, nejlepsich=5):
    """Tabulka kandidátů v prvních krocích dopředné selekce: PR-AUC modelu po přidání každého
    kandidáta; vybere se ten nejlepší (první řádek každého kroku)."""
    tabulky = []
    for krok, kandidati in enumerate(vysledek.historie.attrs["kandidati"][:kroku], start=1):
        s = pd.Series(kandidati).sort_values(ascending=False).head(nejlepsich)
        tabulky.append(pd.DataFrame({"krok": krok, "kandidát": s.index, "PR-AUC": s.values.round(3),
                                     "vybrán": ["✔"] + [""] * (len(s) - 1)}))
    return pd.concat(tabulky).set_index(["krok", "kandidát"])


def backward_elimination(data, model="LR"):
    """Zpětná eliminace: začne se všemi atributy a v každém kroku odebere ten, bez kterého je model nejlepší."""
    return _spust(f"zpětná eliminace ({model})", lambda: _postupny_vyber(data, "dozadu", model), data, model)


def backward_elimination_steps(vysledek, kroku=2, nejlepsich=5):
    """Tabulka kandidátů v prvních krocích zpětné eliminace: PR-AUC modelu po odebrání každého
    kandidáta; odebere se ten, bez kterého je model nejlepší (první řádek každého kroku)."""
    tabulky = []
    for krok, kandidati in enumerate(vysledek.historie.attrs["kandidati"][:kroku], start=1):
        s = pd.Series(kandidati).sort_values(ascending=False).head(nejlepsich)
        tabulky.append(pd.DataFrame({"krok": krok, "kandidát": s.index, "PR-AUC bez atributu": s.values.round(3),
                                     "odebrán": ["✔"] + [""] * (len(s) - 1)}))
    return pd.concat(tabulky).set_index(["krok", "kandidát"])


def rfe(data, model):
    """RFE: natrénuje model, odebere atribut s nejmenší důležitostí podle modelu a opakuje."""
    return _spust(f"RFE ({model})", lambda: _rfe(data, model), data, model)


def plot_wrapper_curves(vysledky, nadpis="Wrapper metody: výkon modelu podle počtu atributů"):
    """Každá metoda ve vlastním grafu: PR-AUC podle počtu atributů. Červený bod = vybraná sada,
    přerušovaná čára = nejlepší výsledek minus jedna směrodatná chyba (hranice pro výběr)."""
    from plotly.subplots import make_subplots
    if not isinstance(vysledky, dict):
        vysledky = {"": vysledky}
    nazvy = list(vysledky)
    sloupcu = 1 if len(nazvy) == 1 else (2 if len(nazvy) <= 4 else 3)
    radku = -(-len(nazvy) // sloupcu)
    titulky = []
    for nazev in nazvy:
        v = vysledky[nazev]
        h = v.historie
        skore = h.loc[h["počet atributů"] == len(v.vybrane), "PR-AUC"].iloc[0]
        titulky.append(f"{nazev}<br>vybráno {len(v.vybrane)} atributů, PR-AUC {_c(skore)}".lstrip("<br>"))
    fig = make_subplots(rows=radku, cols=sloupcu, subplot_titles=titulky, shared_yaxes=True,
                        horizontal_spacing=0.04, vertical_spacing=0.16 if radku > 1 else 0.1)
    vsechna = pd.concat([v.historie["PR-AUC"] for v in vysledky.values()])
    rozsah = [vsechna.min() - 0.02, vsechna.max() + 0.02]
    for i, nazev in enumerate(nazvy):
        r, s = i // sloupcu + 1, i % sloupcu + 1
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
    fig.update_xaxes(title_text="počet atributů", range=[0, len(vysledky[nazvy[0]].historie) + 1], fixedrange=True)
    fig.update_yaxes(range=rozsah, fixedrange=True)
    fig.update_yaxes(title_text="PR-AUC (validace)", col=1)
    fig.update_layout(title=nadpis, template="plotly_white", height=330 * radku + 80,
                      margin=dict(t=110 if radku == 1 else 120))
    fig.show(config={"scrollZoom": False, "displayModeBar": False})


def jaccard_index(a, b):
    """Podíl společných atributů ze všech atributů obou sad (1 = stejné sady, 0 = nic společného)."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


C_VALUES = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 1.0)


def l1_path(data, c_hodnoty=C_VALUES):
    """L1 logistická regrese při různé síle regularizace (menší C = silnější regularizace)."""
    radky = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # novější scikit-learn varuje před parametrem penalty
        for C in c_hodnoty:
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000, random_state=SEED)
            m.fit(data.Z_tr, data.y_tr)
            nenulove = [s for s, w in zip(data.Z_tr.columns, m.coef_[0]) if abs(w) > 1e-6]
            atributy = [a for a in data.atributy if any(data.mapa[s] == a for s in nenulove)]
            p = m.predict_proba(data.Z_va)[:, 1]
            skore = average_precision_score(data.y_va, p)
            if not radky or skore > max(r[2] for r in radky):
                p_nejlepsi = p                      # předpovědi nejlepšího modelu (pro směrodatnou chybu)
            radky.append((C, len(atributy), skore, atributy))
    tabulka = pd.DataFrame(radky, columns=["C", "počet atributů", "PR-AUC", "sada"])
    se = standard_error(data.y_va, p_nejlepsi)
    vybrane, hranice = _vyber_z_krivky(tabulka, se)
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

    def __init__(self, cesta=COMBINATIONS_FILE):
        self.cesta = Path(cesta)
        text = self.cesta.read_text(encoding="utf-8") if self.cesta.exists() else None
        if text is not None:
            if "regularizace (2.7)" in text:   # předpočet z doby před přečíslováním kapitol notebooku 2
                for stare, nove in (("(2.5)", "(2.4)"), ("(2.6)", "(2.5)"), ("(2.7)", "(2.6)")):
                    text = text.replace(stare, nove)
        self.stav = json.loads(text) if text is not None else None
        self._prvky = None      # ovládací prvky (až po zobrazení)
        self._posluchaci = {}   # výstupy části 3, které se při změně volby překreslí (klíč = druh výstupu)

    # --- čtení výsledků ---

    def _chybi(self):
        if self.stav is None:
            print(f"Soubor {self.cesta.name} nebyl nalezen. Vytvoříte ho příkazem "
                  f"„python scripts/precompute_combinations.py“ v hlavní složce, kde jsou soubory helpers_*.py (výpočet trvá delší dobu).")
        return self.stav is None

    def _id(self):
        if self._prvky is None:
            return self.stav["meta"]["vychozi"]
        kor, rod, vif, metoda, orez = (p.value for p in self._prvky)
        return f"{int(kor)}{int(rod)}{int(vif)}|{metoda}|{int(orez)}"

    def _kombinace(self):
        return self.stav["kombinace"].get(self._id())

    def _sada(self, id_sady):
        return self.stav["sady"].get(id_sady)

    def _kombinace_nebo_vychozi(self, default):
        if self.stav is None:
            return None
        return self.stav["kombinace"].get(self.stav["meta"]["vychozi"]) if default else self._kombinace()

    def final_features(self, default=False):
        """Atributy, které zůstávají po zvolené kombinaci metod (vychozi=True: po výchozí kombinaci)."""
        k = self._kombinace_nebo_vychozi(default)
        return k["sada"].split("|") if k else []

    def dropped(self, default=False):
        """Vyřazené atributy zvolené (vychozi=True: výchozí) kombinace: {atribut: důvod}."""
        k = self._kombinace_nebo_vychozi(default)
        return {v["atribut"]: f"{v['krok']}: {v['duvod']}" for v in k["vyrazene"]} if k else {}

    # --- okno s volbou ---

    def show(self):
        if self._chybi():
            return
        import ipywidgets as w

        meta, metody = self.stav["meta"], self.stav["metody"]
        vychozi_metoda = meta["vychozi"].split("|")[1]
        if _DF is not None and len(_DF) != meta["otisk"]["pocet_radku"]:
            print(f"Pozor: soubor {self.cesta.name} vznikl z jiných dat ({fmt_number(meta['otisk']['pocet_radku'])} "
                  f"záznamů). Spusťte znovu scripts/precompute_combinations.py --znovu.")
        if not meta.get("hotovo"):
            print(f"Pozor: předpočet v souboru {self.cesta.name} není dokončený, některé kombinace chybí.")

        sirka = w.Layout(width="auto")
        kor = w.Checkbox(value=True, description="korelace a Cramérovo V (2.1)", indent=False, layout=sirka)
        rod = w.Checkbox(value=True, description="rodokmen (2.3)", indent=False, layout=sirka)
        vif = w.Checkbox(value=True, description="VIF (2.2), až po dvojicích", indent=False, layout=sirka)
        metoda = w.Dropdown(
            options=[(m["nazev"] + (" (výchozí)" if k == vychozi_metoda else ""), k) for k, m in metody.items()],
            value=vychozi_metoda, layout=w.Layout(width="95%"))
        orez = w.Checkbox(value=True, description="odříznout atributy s malým přínosem", indent=False, layout=sirka)
        self._prvky = (kor, rod, vif, metoda, orez)
        self._napoveda, self._vysledek = w.HTML(), w.HTML()

        def ramecek(nadpis, obsah, napoveda):
            return w.VBox([w.HTML(f"<b>{nadpis}</b>"), *obsah,
                           napoveda if isinstance(napoveda, w.HTML) else
                           w.HTML(f"<span style='font-size:85%;opacity:.75;line-height:1.3'>{napoveda}</span>")],
                          layout=w.Layout(border="1px solid rgba(128,128,128,.4)", padding="8px 12px",
                                          margin="0 8px 8px 0", width="33%"))

        okno = w.VBox([
            w.HBox([
                ramecek("1. Odstranění duplicit", [kor, rod, vif],
                        "Z každé dvojice (skupiny) zůstane atribut, který je výš v pořadí rozhodčí metody."),
                ramecek("2. Rozhodčí metoda", [metoda], self._napoveda),
                ramecek("3. Ořez", [orez],
                        "Prvních 1, 2, 3… atributů podle pořadí. Každou sadu ohodnotí gradient boosting "
                        "na validačním vzorku a pravidlo jedné směrodatné chyby vybere nejmenší dostatečnou."),
            ]),
            self._vysledek,
        ])
        for prvek in self._prvky:
            prvek.observe(lambda _: self._zmena(), names="value")
        self._zmena()
        display(okno)

    def _zmena(self):
        metoda = self.stav["metody"][self._prvky[3].value]
        self._napoveda.value = f"<span style='font-size:85%;opacity:.75;line-height:1.3'>{metoda['popis']}</span>"
        self._vysledek.value = self._html()
        for obnov in list(self._vystupy().values()):
            obnov()

    def _popis_volby(self):
        """Krátký popis právě zvolené kombinace (zobrazuje se nad výstupy části 3)."""
        k, m, o = self._id().split("|")
        znak = lambda x: "✔" if x == "1" else "✘"
        return (f"korelace {znak(k[0])} · rodokmen {znak(k[1])} · VIF {znak(k[2])} · "
                f"rozhodčí metoda: {self.stav['metody'][m]['nazev']} · ořez {znak(o)}")

    def _html(self):
        k = self._kombinace()
        if k is None:
            return "<i>Tato kombinace v souboru s předpočtem zatím není.</i>"
        poradi = self.stav["metody"][self._id().split("|")[1]]["poradi"]
        sada = sorted(k["sada"].split("|"), key=poradi.index)   # od nejdůležitějšího podle rozhodčí metody
        s = self._sada(k["sada"])
        default = self.stav["kombinace"].get(self.stav["meta"]["vychozi"])
        ramecek = "border:1px solid rgba(128,128,128,.4);border-radius:6px;padding:6px 12px;margin:0 8px 8px 0"
        znacka = ("display:inline-block;padding:1px 8px;margin:2px 4px 2px 0;border-radius:4px;"
                  "background:rgba(42,120,214,.15);font-family:monospace;font-size:90%")

        def dlazdice(hodnota, popis):
            return (f"<div style='{ramecek};flex:1'><div style='font-size:130%'><b>{hodnota}</b></div>"
                    f"<div style='font-size:85%;opacity:.75'>{popis}</div></div>")

        vykon = f"{_c(s['validace']['pr_auc'])} ± {_c(s['validace']['se'])}" if s else "–"
        if default is None:
            shoda, rozdil = "–", ""
        elif default["sada"] == k["sada"]:
            shoda, rozdil = "stejná sada", ""
        else:
            ref = default["sada"].split("|")
            navic, chybi = [a for a in sada if a not in ref], [a for a in ref if a not in sada]
            shoda = "jiná sada"
            rozdil = ("<div style='font-size:90%;margin-top:4px'>Proti výchozí kombinaci navíc: "
                      + (", ".join(f"<code>{a}</code>" for a in navic) or "nic") + ". Chybí: "
                      + (", ".join(f"<code>{a}</code>" for a in chybi) or "nic") + ".</div>")
        html = ("<div style='display:flex'>"
                + dlazdice(len(sada), "atributů ve výsledné sadě")
                + dlazdice(vykon, "PR-AUC gradient boostingu na validačním vzorku ± směrodatná chyba")
                + dlazdice(shoda, "ve srovnání s výchozí kombinací")
                + "</div>")
        if k["krivka"]:
            k_max, nejlepsi = max(k["krivka"], key=lambda b: b[1])
            html += (f"<div style='font-size:90%;margin-bottom:8px'>Ořez: nejvyšší PR-AUC {_c(nejlepsi)} má prvních "
                     f"{k_max} atributů, hranice (nejvyšší − směrodatná chyba {_c(k['se'])}) je {_c(k['hranice'])} "
                     f"→ stačí prvních {len(sada)}.</div>")
        html += (f"<div style='{ramecek}'><b>Výsledná sada</b> "
                 f"<span style='font-size:85%;opacity:.75'>(v pořadí rozhodčí metody)</span><br>"
                 + "".join(f"<span style='{znacka}'>{a}</span>" for a in sada) + rozdil + "</div>")
        bunka = "padding:3px 8px;border-bottom:1px solid rgba(128,128,128,.25);text-align:left;vertical-align:top"
        radky = "".join(f"<tr><td style='{bunka};font-family:monospace'>{v['atribut']}</td>"
                        f"<td style='{bunka}'>{v['krok']}</td><td style='{bunka}'>{v['duvod']}</td></tr>"
                        for v in k["vyrazene"])
        html += (f"<div style='{ramecek}'><b>Vyřazené atributy ({len(k['vyrazene'])})</b>"
                 + (f"<table style='border-collapse:collapse;font-size:90%;margin-top:4px'>"
                    f"<tr><th style='{bunka}'>atribut</th><th style='{bunka}'>krok</th>"
                    f"<th style='{bunka}'>důvod</th></tr>{radky}</table>" if radky else
                    "<br><span style='font-size:90%'>žádné</span>")
                 + "</div>")
        return html

    # --- výstupy pro část 3 (mění se spolu s volbou) ---

    def _vystupy(self):
        """Výstupy části 3, které se překreslují. (Objekt vytvořený starší verzí pomocných souborů měl
        místo slovníku seznam: po automatickém načtení změn v souboru se nahradí prázdným slovníkem.)"""
        if not isinstance(getattr(self, "_posluchaci", None), dict):
            self._posluchaci = {}
        return self._posluchaci

    def _pripoj(self, klic, html):
        """Zobrazí výstup pro část 3 a překreslí ho při každé změně volby.

        html() vrátí HTML (tabulku nebo graf jako obrázek SVG). Zapisuje se do jednoho widgetu HTML,
        jehož obsah se při změně přepíše, nic se nemaže ani nehromadí (spolehlivé i ve VS Code).
        Při opakovaném spuštění buňky nahradí nový výstup ten starý (klíč). Nad výstupem je uvedeno,
        pro kterou kombinaci platí; případná chyba se vypíše přímo do výstupu.
        """
        if self._chybi():
            return

        def obsah():
            try:
                telo = html()
            except Exception as chyba:   # chyba v překreslení se jinak ve VS Code ztratí
                telo = f"<pre style='color:#c0392b'>Chyba při překreslení: {type(chyba).__name__}: {chyba}</pre>"
            return (f"<div style='font-size:85%;opacity:.7;margin-bottom:4px'>Zvolená kombinace (2.7): "
                    f"{self._popis_volby()}</div>{telo}")

        try:
            import ipywidgets as w
        except ImportError:
            display(HTML(obsah()))
            return
        plocha = w.HTML()

        def obnov():
            plocha.value = obsah()

        self._vystupy()[klic] = obnov
        obnov()
        display(plocha)

    def _zvolena_sada(self):
        k = self._kombinace()
        return self._sada(k["sada"]) if k else None

    _CHYBI_SADA = "<i>Pro tuto kombinaci nejsou v souboru s předpočtem výsledky modelů.</i>"

    def model_table(self):
        """Metriky modelů na testovacím vzorku: všechny atributy a sada zvolené kombinace."""
        def html():
            s = self._zvolena_sada()
            if s is None:
                return self._CHYBI_SADA
            vse = self._sada(self.stav["meta"].get("vsechny_atributy", ""))
            radky = {}
            for nazev, sada in (("všechny atributy", vse), ("zvolená kombinace (2.7)", s)):
                for model, m in (sada["modely"].items() if sada else ()):
                    radky[(nazev, model)] = {"počet atributů": len(sada["atributy"]), **m["metriky"]}
            tabulka = pd.DataFrame.from_dict(radky, orient="index")
            tabulka.index.names = ["sada", "model"]
            formaty = {sl: (lambda x: f"{x:.1f}") if sl.startswith("čas") else (lambda x: f"{x:.3f}")
                       for sl in tabulka.columns if sl != "počet atributů"}
            return tabulka.to_html(formatters=formaty, border=0)
        self._pripoj("tabulka", html)

    def pr_curves(self):
        """Křivky precision–recall modelů na testovacím vzorku pro sadu zvolené kombinace (obrázek SVG)."""
        def html():
            s = self._zvolena_sada()
            if s is None:
                return self._CHYBI_SADA
            matice = next(iter(s["modely"].values()))["matice"]
            krivky = {f"{model} (PR-AUC {_c(m['metriky']['PR-AUC test'])})": m["precision"]
                      for model, m in s["modely"].items()}
            return _svg_pr_krivky(krivky, podil_churnu=(matice[2] + matice[3]) / sum(matice),
                                  nadpis=f"Křivky precision–recall na testovacím vzorku, zvolená kombinace "
                                         f"({len(s['atributy'])} atributů)")
        self._pripoj("pr_krivky", html)

    def confusion_matrix_table(self, model="gradient boosting"):
        """Matice záměn zvoleného modelu na testovacím vzorku (práh 0,5) pro sadu zvolené kombinace."""
        def html():
            s = self._zvolena_sada()
            if s is None or model not in s["modely"]:
                return self._CHYBI_SADA
            zz, zo, oz, oo = s["modely"][model]["matice"]
            tabulka = pd.DataFrame([[zz, zo], [oz, oo]], index=["skutečně zůstal", "skutečně odešel"],
                                   columns=["předpověď: zůstane", "předpověď: odejde"])
            return (tabulka.to_html(border=0) +
                    f"<p>{model}, {len(s['atributy'])} atributů: z {fmt_number(oz + oo)} odcházejících zákazníků model "
                    f"našel {fmt_number(oo)} (recall {fmt_percent(oo / (oz + oo), 0)}). Z {fmt_number(zo + oo)} označených "
                    f"opravdu odešlo {fmt_number(oo)} (precision {fmt_percent(oo / max(zo + oo, 1), 0)}).</p>")
        self._pripoj("matice_zamen", html)


MODEL_COLORS = ["#2a78d6", "#eb6834", "#2ca02c", "#9467bd"]   # pořadí: LR, DT, RF, GB


def _svg_pr_krivky(krivky, podil_churnu, nadpis, sirka=720, vyska=470):
    """Křivky precision–recall jako obrázek SVG. krivky = {popisek: precision v bodech recall 0…1}."""
    vl, vp, vh, vd = 70, 20, 50, 60          # okraje: vlevo, vpravo, nahoře, dole
    sx = lambda x: vl + x * (sirka - vl - vp)
    sy = lambda y: vh + (1.02 - y) / 1.02 * (vyska - vh - vd)
    casti = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{sirka}' height='{vyska}' "
             f"style='font-family:sans-serif;font-size:13px;background:white'>",
             f"<text x='{sirka / 2}' y='24' text-anchor='middle' font-size='15'>{nadpis}</text>"]
    for t in np.linspace(0, 1, 6):            # mřížka a popisky os
        casti.append(f"<line x1='{sx(t)}' y1='{sy(0)}' x2='{sx(t)}' y2='{sy(1.02)}' stroke='#e5e5e5'/>")
        casti.append(f"<line x1='{sx(0)}' y1='{sy(t)}' x2='{sx(1)}' y2='{sy(t)}' stroke='#e5e5e5'/>")
        casti.append(f"<text x='{sx(t)}' y='{sy(0) + 18}' text-anchor='middle' fill='#555'>{_c(t, 1)}</text>")
        casti.append(f"<text x='{sx(0) - 8}' y='{sy(t) + 4}' text-anchor='end' fill='#555'>{_c(t, 1)}</text>")
    casti.append(f"<text x='{sx(0.5)}' y='{vyska - 15}' text-anchor='middle'>recall (kolik odcházejících model najde)</text>")
    casti.append(f"<text transform='translate(18,{sy(0.51)}) rotate(-90)' text-anchor='middle'>"
                 f"precision (kolik označených opravdu odejde)</text>")
    casti.append(f"<line x1='{sx(0)}' y1='{sy(podil_churnu)}' x2='{sx(1)}' y2='{sy(podil_churnu)}' "
                 f"stroke='grey' stroke-dasharray='3 4'/>")
    casti.append(f"<text x='{sx(0) + 6}' y='{sy(podil_churnu) + 16}' text-anchor='start' fill='grey'>"
                 f"náhodný model (podíl churnu)</text>")
    for k, (popisek, precision) in enumerate(krivky.items()):
        barva = MODEL_COLORS[k % len(MODEL_COLORS)]
        recall = np.linspace(0, 1, len(precision))
        body = " ".join(f"{sx(r):.1f},{sy(p):.1f}" for r, p in zip(recall, precision))
        casti.append(f"<polyline points='{body}' fill='none' stroke='{barva}' stroke-width='2'/>")
        y = vh + 22 + 20 * k                  # legenda vpravo nahoře
        casti.append(f"<line x1='{sirka - 300}' y1='{y - 4}' x2='{sirka - 276}' y2='{y - 4}' stroke='{barva}' "
                     f"stroke-width='3'/><text x='{sirka - 270}' y='{y}'>{popisek}</text>")
    casti.append("</svg>")
    return "".join(casti)


def show_combination_selector(cesta=COMBINATIONS_FILE):
    """Zobrazí okno pro volbu kombinace metod (kapitola 2.7) a vrátí objekt s volbou studenta."""
    vyber = CombinationSelector(cesta)
    try:
        vyber.show()
    except ImportError:
        print("Pro interaktivní výběr nainstalujte knihovnu ipywidgets (pip install ipywidgets). "
              "Výsledky níže platí pro výchozí kombinaci.")
    return vyber


EVALUATION_MODELS = {
    "logistická regrese": (lambda: LogisticRegression(max_iter=2000), True),
    "rozhodovací strom": (lambda: DecisionTreeClassifier(min_samples_leaf=50, random_state=SEED), False),
    "random forest": (lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                                     random_state=SEED), False),
    "gradient boosting": (lambda: HistGradientBoostingClassifier(early_stopping=True, random_state=SEED), False),
}


def evaluate_models(data, sady, prah=THRESHOLD):
    """Natrénuje čtyři modely na každé sadě atributů a vyhodnotí je na testovacím vzorku.

    Vrací tabulku metrik a slovník předpovězených pravděpodobností {(sada, model): pole}.
    PR-AUC i ROC-AUC na práhu nezávisí; precision, recall a F1 jsou při prahu 0,5.
    """
    radky, pravdepodobnosti = [], {}
    for nazev_sady, atributy in sady.items():
        sloupce = _sloupce(data, atributy)
        for nazev_modelu, (tvorba, standardizovat) in EVALUATION_MODELS.items():
            A, T = (data.Z_tr, data.Z_te) if standardizovat else (data.X_tr, data.X_te)
            t = time.time()
            model = tvorba().fit(A[sloupce], data.y_tr)
            cas = time.time() - t
            p_trenink = model.predict_proba(A[sloupce])[:, 1]
            p_test = model.predict_proba(T[sloupce])[:, 1]
            predikce = p_test >= prah
            radky.append({
                "sada": nazev_sady, "model": nazev_modelu, "počet atributů": len(atributy),
                "PR-AUC trénink": average_precision_score(data.y_tr, p_trenink),
                "PR-AUC test": average_precision_score(data.y_te, p_test),
                "ROC-AUC test": roc_auc_score(data.y_te, p_test),
                "precision": precision_score(data.y_te, predikce, zero_division=0),
                "recall": recall_score(data.y_te, predikce),
                "F1": f1_score(data.y_te, predikce),
                "čas trénování [s]": cas,
            })
            pravdepodobnosti[(nazev_sady, nazev_modelu)] = p_test
        print(f"{nazev_sady}: hotovo", flush=True)
    tabulka = pd.DataFrame(radky).set_index(["sada", "model"]).round(3)
    tabulka["čas trénování [s]"] = tabulka["čas trénování [s]"].round(1)
    return tabulka, pravdepodobnosti


def confusion_matrix_table(data, p, prah=THRESHOLD):
    """Matice záměn na testovacím vzorku při daném prahu."""
    predikce = np.where(p >= prah, "předpověď: odejde", "předpověď: zůstane")
    skutecnost = np.where(data.y_te == 1, "skutečně odešel", "skutečně zůstal")
    tabulka = pd.crosstab(pd.Series(skutecnost, name=""), pd.Series(predikce, name=""))
    return tabulka.loc[["skutečně zůstal", "skutečně odešel"], ["předpověď: zůstane", "předpověď: odejde"]]


def save_selected_features(atributy, dropped, cesta=SELECTED_FEATURES_FILE):
    """Uloží výslednou sadu atributů (a důvody vyřazení), aby ji mohly použít notebooky 3 a 4."""
    obsah = {"atributy": list(atributy), "kategoricke": [a for a in atributy if a in CATEGORICAL_FEATURES],
             "vyrazene": dict(dropped)}
    Path(cesta).parent.mkdir(parents=True, exist_ok=True)
    Path(cesta).write_text(json.dumps(obsah, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Uloženo {len(atributy)} atributů do souboru {Path(cesta).name}.")


LASSO_C_VALUES = tuple(np.round(np.logspace(-3.5, 0, 15), 5))


def lasso_path(data, c_values=LASSO_C_VALUES):
    """Pro každou hodnotu C natrénuje L1 logistickou regresi a uloží velikost vah každého atributu
    (u kategorického největší absolutní váhu z jeho sloupců) a PR-AUC na validaci."""
    vahy, skore = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for C in c_values:
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000, random_state=SEED)
            m.fit(data.Z_tr, data.y_tr)
            w = pd.Series(np.abs(m.coef_[0]), index=data.Z_tr.columns).groupby(data.mapa).max()
            vahy[C] = w.reindex(data.atributy).fillna(0.0)
            skore[C] = average_precision_score(data.y_va, m.predict_proba(data.Z_va)[:, 1])
    tabulka = pd.DataFrame(vahy).T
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
        nejvetsi = max(self.path.to_numpy().max(), 1e-9)
        poradi = self.path.iloc[-1].sort_values(ascending=False).index   # pořadí podle slabé regularizace
        pouzite = int((w > 1e-6).sum())
        radky = []
        for a in poradi:
            v = w[a]
            zije = v > 1e-6
            sirka = 0 if not zije else max(2, round(260 * v / nejvetsi))
            barva = "#2a78d6" if zije else "#d3d1c7"
            popis = f"{v:.3f}" if zije else "vypadl"
            radky.append(
                f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0'>"
                f"<code style='width:190px;color:{'#1f1e1b' if zije else '#9c9a92'}'>{a}</code>"
                f"<div style='width:{sirka}px;height:12px;background:{barva};border-radius:2px'></div>"
                f"<span style='font-size:12px;color:{'#444' if zije else '#9c9a92'}'>{popis}</span></div>")
        hlavicka = (f"<div style='margin:6px 0'>C = <b>{str(C).replace('.', ',')}</b> (síla pokuty λ = 1 ÷ C = {1 / C:,.0f})"
                    .replace(",", " ")
                    + f" &nbsp;·&nbsp; model používá <b>{pouzite}</b> z {len(w)} atributů"
                    f" &nbsp;·&nbsp; PR-AUC na validaci <b>{_c(self.scores[C])}</b></div>")
        return hlavicka + "".join(radky)

    def show(self):
        import ipywidgets as w
        n = len(self.path)
        nejslabsi, nejsilnejsi = self.path.index[-1], self.path.index[0]
        sirka = 360
        posuvnik = w.IntSlider(value=0, min=0, max=n - 1, readout=False,   # 0 = nejslabší pokuta (vlevo)
                               layout=w.Layout(width=f"{sirka}px"))
        popisky = w.HTML(
            f"<div style='display:flex;justify-content:space-between;width:{sirka}px;font-size:12px;color:#6b6a65'>"
            f"<span>slabá pokuta (C = {nejslabsi:g})<br>víc atributů</span>"
            f"<span style='text-align:right'>silná pokuta (C = {str(nejsilnejsi).replace('.', ',')})<br>méně atributů</span></div>")
        nadpis = w.HTML("<b>Síla pokuty</b>")
        vystup = w.HTML(self._html(n - 1))

        def zmena(udalost):
            try:
                vystup.value = self._html(n - 1 - udalost["new"])
            except Exception as chyba:   # VS Code chyby z posuvníku nezobrazuje
                vystup.value = f"<pre style='color:#c0392b'>Chyba v pomůcce: {type(chyba).__name__}: {chyba}</pre>"

        posuvnik.observe(zmena, names="value")
        display(w.VBox([nadpis, posuvnik, popisky, vystup]))
        return self


def show_lasso_tool(data, c_values=LASSO_C_VALUES, path=None):
    """Zobrazí posuvník s cestou Lassa. Hotovou cestu (`lasso_path()`) lze předat v `path`, jinak se spočítá."""
    return LassoTool(path if path is not None else lasso_path(data, c_values)).show()


def task_correlation_threshold(pairs, threshold=0.8):
    pocet = int((pairs["r"].abs() >= threshold).sum())
    return Task("number", pocet, tolerance=0, near=2, unit="dvojic", label="počet dvojic:",
                hint="Ve sloupci r rozhoduje absolutní hodnota: záporná korelace je stejně silná jako kladná.",
                solution=f"Hranice {str(threshold).replace('.', ',')} vybere <b>{pocet}</b> dvojic. Další dvojice "
                         "leží těsně pod ní, takže malá změna dat by výsledek změnila. Hranice 0,7 leží v mezeře "
                         "a je stabilnější.").show()


def task_combination_count(selector, method="MI"):
    """Úkol: kolik atributů zůstane s jinou rozhodčí metodou (ostatní kroky výchozí)."""
    kombinace = selector.stav["kombinace"][f"111|{method}|1"]
    sada = kombinace["sada"].split("|")
    vychozi = selector.final_features(default=True)
    nazev = selector.stav["metody"][method]["nazev"]
    rozdil = len(sada) - len(vychozi)
    kategoricke = [a for a in sada if a in CATEGORICAL_FEATURES]
    return Task("number", len(sada), tolerance=0, near=2, unit="atributů", label="počet atributů:",
                hint=f"V pomůcce 2.2 nechte zapnuté všechny metody duplicit i ořez a jako rozhodčí metodu zvolte {nazev}.",
                solution=f"S rozhodčí metodou {nazev} zůstane <b>{len(sada)}</b> atributů: "
                         + ", ".join(f"<code>{x}</code>" for x in sada) + ". "
                         + f"To je o {rozdil} víc než ve výchozí kombinaci. Tato rozhodčí metoda hodnotí každý atribut "
                         + "samostatně a vysoko řadí i atributy, které gradient boosting skoro nepotřebuje"
                         + (f" (v sadě jsou i kategorické: {', '.join(kategoricke)})" if kategoricke else "")
                         + ". Ořez bere atributy v pořadí rozhodčí metody, a proto "
                         + "musí vzít víc atributů, než sada dosáhne hranice jedné směrodatné chyby. Rozhodčí metoda "
                         + "by proto měla hodnotit atributy stejným modelem, jaký nakonec použijeme.").show()


def task_lasso_dropout(path):
    """Úkol: který z atributů, které zůstanou při nejsilnější pokutě, při slabší pokutě vypadne."""
    poradi_c = sorted(path.index)                       # od nejsilnější pokuty (nejmenší C)
    silna, slaba = path.loc[poradi_c[0]], path.loc[poradi_c[-1]]
    pri_silne = [a for a in silna.sort_values(ascending=False).index if silna[a] > 1e-6]

    def vypadne(atribut):
        """Nejsilnější pokuta, při které má atribut váhu nula (None = nevypadne nikdy)."""
        return next((c for c in poradi_c if path.loc[c, atribut] <= 1e-6), None)

    odpoved = next(a for a in pri_silne if vypadne(a) is not None)
    druhy = next(a for a in pri_silne if a != odpoved)
    c_out = vypadne(odpoved)
    nahrada = [a for a in ("monthly_price", "last_paid", "last_list_price")
               if a != odpoved and path.loc[c_out, a] > 1e-6]
    nove = next(a for a in slaba.sort_values(ascending=False).index if silna[a] <= 1e-6)
    moznosti = sorted({odpoved, druhy, nove, "last_plan_days" if nove != "last_plan_days" else "discount"})
    feedback = {
        druhy: f"<code>{druhy}</code> zůstane při nejsilnější pokutě, ale cestou doleva nikdy nezešedne, "
               "naopak jeho pruh roste. Hledejte druhý z atributů, které vpravo zůstanou.",
        nove: f"<code>{nove}</code> je opak: při nejsilnější pokutě je šedý a objeví se až při slabší. "
              "Hledejte atribut, který vpravo zůstane a cestou doleva zešedne.",
    }
    c_text = str(c_out).replace(".", ",")
    return ChoiceTask(odpoved, moznosti, feedback=feedback,
                      hint="Úplně vpravo zůstanou jen dva atributy. Sledujte, který z nich při posunu doleva zešedne.",
                      solution=f"Je to <code>{odpoved}</code>. Při nejsilnější pokutě ho model používá spolu "
                               f"s <code>{druhy}</code>, ale při C = {c_text} už má váhu nula. V té chvíli model "
                               "používá " + " a ".join(f"<code>{a}</code>" for a in nahrada)
                               + ", která nese stejnou informaci o ceně (kapitola 2.1). Dokud je pokuta silná, "
                               "vyplatí se platit jen za jeden cenový atribut. Když zeslábne, model si informaci "
                               f"o ceně poskládá jinak a <code>{odpoved}</code> skoro nepotřebuje. Které "
                               "z korelovaných atributů Lasso ponechá, tedy záleží na síle pokuty. Duplicity proto "
                               "samo spolehlivě nevyřeší a hledání duplicit z kapitol 2.1 až 2.3 je dál potřeba.").show()


def task_duplicate_choices(selector, groups):
    """Úkol: který atribut ze skupiny ponechá výchozí kombinace v kroku odstranění duplicit."""
    vyrazene = selector.dropped(default=True)
    metoda = selector.stav["meta"]["vychozi"].split("|")[1]
    poradi = selector.stav["metody"][metoda]["poradi"]
    misto = lambda a: f"{poradi.index(a) + 1}."
    odpovedi, moznosti, casti = [], {}, []
    for clenove in groups:
        v_duplicitach = [a for a in clenove if a in vyrazene and not vyrazene[a].startswith("ořez")]
        zustal = [a for a in clenove if a not in v_duplicitach]
        odpoved = zustal[0] if zustal else None
        odpovedi.append(odpoved)
        moznosti[" × ".join(clenove)] = list(clenove)
        mista = ", ".join(f"<code>{a}</code> {misto(a)} místo" for a in sorted(clenove, key=poradi.index))
        pozdeji = " Do výsledné sady se ale nedostal, vypadl až při ořezu." if odpoved in vyrazene else ""
        casti.append(f"zůstal <b>{odpoved}</b> (v pořadí: {mista}).{pozdeji}")
    return ChoicesTask(tuple(odpovedi), moznosti, parts=casti,
                       hint="V pomůcce 2.2 nechte výchozí nastavení a v seznamu vyřazených atributů hledejte krok "
                            "„korelace“ nebo „rodokmen“.",
                       solution="Z každé skupiny zůstane atribut, který je výš v pořadí rozhodčí metody (RFE s gradient "
                                "boostingem). Když mají dva atributy v pořadí blízko sebe, může jiná rozhodčí metoda "
                                "rozhodnout opačně.").show()


MICHANI_LAST_PAID = "3"   # semínko míchání možností úlohy task_forward_last_paid


# --- úlohy k wrapper metodám (kapitola 2.5) ---

def task_forward_last_paid(vysledek):
    """Úkol: kdy dopředná selekce přidá last_paid, který silně koreluje s už vybraným last_list_price."""
    historie = vysledek.historie
    krok = int(historie.loc[historie["změna"] == "last_paid", "počet atributů"].iloc[0])
    moznosti = ["Ve 3. kroku: ve 2. kroku prohrál jen o tisícinu, teď vyhraje.",
                "Brzy, do 5. kroku: sám o sobě patří k nejlepším atributům.",
                "Až mnohem později: vedle last_list_price nepřidá nic nového.",
                "Nikdy: atribut se silnou korelací dopředná selekce vyřadí."]
    return ChoiceTask(moznosti[2], moznosti, michani=MICHANI_LAST_PAID,
                      feedback={moznosti[0]: "Ve 2. kroku vyhrál <code>last_list_price</code>. Co nového k němu "
                                             "<code>last_paid</code> přidá, když spolu korelují 0,99?",
                                moznosti[3]: "Dopředná selekce nic nevyřazuje, přidává, dokud nepřidá všech 27 atributů."},
                      hint="Co nového model získá z atributu, který nese stejnou informaci jako atribut, který už má?",
                      solution=f"<code>last_paid</code> přibude až v {krok}. kroku. Ve 2. kroku vyhrál "
                               "<code>last_list_price</code>, se kterým <code>last_paid</code> koreluje 0,99. Nese tedy "
                               "tutéž informaci o ceně a model vedle něj skoro nic nového nezíská. Dopředná selekce "
                               "hodnotí, co atribut přidá k tomu, co už model má, ne jak dobrý je sám o sobě. Filtrační "
                               "metody přitom obě ceny hodnotily stejně vysoko.").show()


def task_greedy_abc():
    """Úkol: projít dopřednou selekci i zpětnou eliminaci ručně na třech vymyšlených atributech."""
    dvojice = ["A + B", "B + C", "A + C"]
    return ChoicesTask(("A + C", "B + C"),
                       {"dopředná selekce": dvojice, "zpětná eliminace": ["A + C", "A + B", "B + C"]},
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


def task_count_models(n=7, n_vse=27):
    """Úkol: kolik modelů natrénuje zpětná eliminace a kolik RFE pro n atributů."""
    zpetna = 1 + sum(range(2, n + 1))
    zpetna_vse = 1 + sum(range(2, n_vse + 1))
    rozpis = " + ".join(str(k) for k in range(n, 1, -1))
    return NumbersTask((zpetna, n), ["zpětná eliminace", "RFE"], tolerance=0,
                       field_feedback=[[(zpetna + 1, "Přičetli jste jedničku navíc. Když zbudou 2 atributy a odebere se "
                                                     "jeden, zbývající jediný atribut už žádný další krok nepotřebuje. "
                                                     "Model s ním byl natrénovaný už v posledním kroku."),
                                        (zpetna - 1, f"Chybí první model se všemi {n} atributy, od kterého zpětná "
                                                     "eliminace začíná."),
                                        (n * n, f"Každý krok zkouší odebrat jen atributy, které ještě zbývají: {n}, "
                                                f"pak {n - 1}, pak {n - 2}…"),
                                        (zpetna_vse, f"{zpetna_vse} platí pro {n_vse} atributů. Spočítejte to pro {n}.")],
                                       [(v, f"RFE natrénuje jeden model pro každou velikost sady od {n} do 1.")
                                        for v in (n - 1, n + 1, n_vse, zpetna)]],
                       parts=[f"<b>{zpetna}</b>. Nejdřív 1 model se všemi {n} atributy, pak zkusí odebrat každý ze {n} "
                              f"({n} modelů), potom {', '.join(str(k) for k in range(n - 1, 1, -1))}: 1 + {rozpis} = "
                              f"{zpetna}.",
                              f"<b>{n}</b>. Natrénuje jeden model pro každou velikost sady ({n}, {n - 1}, … 1) a podle "
                              "jeho důležitostí odebere nejslabší atribut."],
                       hint="Zpětná eliminace začne modelem se všemi atributy a v každém kroku zkusí odebrat každý "
                            "zbývající atribut. RFE natrénuje v každém kroku jen jeden model.",
                       solution=f"U {n} atributů je RFE {round(zpetna / n)}× rychlejší, u {n_vse} atributů už "
                                f"{round(zpetna_vse / n_vse)}× ({zpetna_vse} proti {n_vse}). Rozdíl roste s počtem "
                                "atributů, protože zpětná eliminace v každém kroku zkouší každý atribut zvlášť. RFE výkon "
                                "bez atributu neměří, jen se zeptá modelu, který atribut považuje za nejméně důležitý. "
                                "Je proto rychlejší, ale jen odhaduje.").show()


# --- úlohy k hledání duplicit (kapitoly 2.1 a 2.2) ---

def task_strongest_pair(korelace):
    """Úkol: najít v korelační matici dvojici různých atributů s nejsilnějším vztahem (rozhoduje |r|)."""
    horni = korelace.where(np.triu(np.ones(korelace.shape, dtype=bool), k=1)).stack()
    poradi = list(horni.abs().sort_values(ascending=False).index)
    nazev = lambda d: f"{d[0]} × {d[1]}"
    odpoved = poradi[0]
    opacne = next(d for d in poradi if np.sign(horni[d]) != np.sign(horni[odpoved]))
    dalsi = [d for d in poradi[1:] if d != opacne][:2]
    moznosti = [nazev(d) for d in [odpoved, opacne] + dalsi]
    smer = "záporná" if horni[odpoved] < 0 else "kladná"
    feedback = {nazev(opacne): f"Hledáte nejsilnější vztah a ten může být i záporný: r = −0,99 je stejně silný "
                               f"vztah jako r = 0,99. Rozhoduje |r|. Tahle dvojice má |r| = {_c(abs(horni[opacne]))}, "
                               "v matici je ale silnější."}
    return ChoiceTask(nazev(odpoved), moznosti, feedback=feedback, michani="2",
                      hint="Políčka na úhlopříčce nepočítejte, tam je atribut sám se sebou. Najetím myši na políčko "
                           "zobrazíte přesnou hodnotu r.",
                      solution=f"Nejsilněji spolu souvisí <code>{odpoved[0]}</code> a <code>{odpoved[1]}</code> "
                               f"(r = {_c(horni[odpoved])}). Korelace je {smer}: čím víckrát zákazník předplatné "
                               "zrušil, tím méně dní uplynulo od posledního zrušení. O síle vztahu ale rozhoduje |r|, "
                               "znaménko říká jen směr. Oba atributy vznikly ze stejných záznamů o zrušení a většina "
                               "zákazníků nikdy nerušila, takže jeden jde skoro vždy dopočítat z druhého.").show()


def task_cramer_reason(df):
    """Úkol: vysvětlit, proč má dvojice gender × city vysoké Cramérovo V (společně chybějící údaje)."""
    neznamy = df["gender"] == "unknown"
    v_city1, jinde = neznamy[df["city"] == "city_1"].mean(), neznamy[df["city"] != "city_1"].mean()
    bez_mesta = neznamy[df["city"] == "unknown"].mean()
    moznosti = ["V některých městech žije výrazně víc mužů než žen, a z města tak jde odhadnout pohlaví.",
                "U stejných zákazníků chybí město i pohlaví, protože při registraci nevyplnili profil.",
                "Oba atributy mají hodně kategorií, a Cramérovo V proto u nich vychází vždy vysoké.",
                "Pohlaví i město vznikly ze stejného sloupce dat, a nesou proto stejnou informaci."]
    feedback = {moznosti[0]: "Podívejte se, jaká hodnota pohlaví v tabulce u city_1 převažuje. Jsou to muži, nebo ženy?",
                moznosti[3]: "To by byl rodokmen z kapitoly 2.3. Pohlaví i město ale pochází z registrace zákazníka, "
                             "žádný z nich nebyl spočítaný z druhého."}
    vzdy = "vždy" if bez_mesta > 0.995 else f"v {fmt_percent(bez_mesta, 0)} případů"
    return ChoiceTask(moznosti[1], moznosti, feedback=feedback, michani="20",
                      hint="Najděte v tabulce hodnotu pohlaví, která má u city_1 skoro sto procent.",
                      solution=f"U zákazníků z city_1 je pohlaví v {fmt_percent(v_city1, 0)} případů neznámé "
                               f"(„unknown“), u ostatních měst jen v {fmt_percent(jinde, 0)}. Zákazník s neznámým "
                               f"městem má neznámé pohlaví {vzdy}. Vztah tedy nevzniká tím, kde kdo žije, ale "
                               "chybějícími údaji, které se u stejných zákazníků opakují. Cramérovo V měří jen to, že "
                               "spolu hodnoty chodí, a skutečnou souvislost od společně chybějících údajů nerozliší. Proto "
                               "se u silných vztahů vyplatí podívat do kontingenční tabulky. Hranice 0,7 ale tahle dvojice "
                               "nedosáhla, a žádný kategorický atribut proto mezi kandidáty na vyřazení nepřidáme.").show()


def task_vif_by_hand():
    """Úkol: spočítat VIF ručně z R² pro dva vymyšlené atributy."""
    jen_rozdil = "To je jen 1 − R², tedy část atributu, kterou ostatní atributy nevysvětlí. VIF je jeho převrácená hodnota."
    return NumbersTask((20, 2), ["VIF atributu A", "VIF atributu B"], tolerance=0.05, feedback_tol=0.02,
                       field_feedback=[[(1.05, "Dělili jste jen R². Ve jmenovateli je 1 − R²."),
                                        (0.05, jen_rozdil),
                                        (5, "U atributu A je 1 − 0,95 = 0,05, ne 0,2."),
                                        (10, "VIF 10 odpovídá R² = 0,90. Atribut A vysvětlí ostatní atributy ještě "
                                             "lépe, z 95 %.")],
                                       [(0.5, jen_rozdil)]],
                       parts=["1 ÷ (1 − 0,95) = 1 ÷ 0,05 = <b>20</b>.",
                              "1 ÷ (1 − 0,50) = 1 ÷ 0,5 = <b>2</b>."],
                       hint="VIF = 1 ÷ (1 − R²). Nejdřív spočítejte, jakou část atributu ostatní atributy nevysvětlí.",
                       solution="Při hranici 10 je kandidát na vyřazení jen A. Mezi R² 0,90 a 0,95 je rozdíl jen 0,05, "
                                "ale VIF skočí z 10 na 20. Čím blíž je R² k jedné, tím rychleji VIF roste, a přesná "
                                "závislost (R² = 1) dá nekonečno. Proto VIF rozliší silné závislosti lépe než samotné "
                                "R².").show()


def task_vif_stepwise():
    """Úkol: projít odstraňování atributů s vysokým VIF po jednom na vymyšleném příkladu."""
    prepocet = ("Cena a sleva měly VIF ∞ jen v kroku 1. Po vyřazení zaplacené částky klesly pod 2. "
                "Dívejte se vždy jen na tabulku daného kroku.")
    return ChoicesTask(("2", "zaplaceno a aktivní dny"),
                       {"počet vyřazených atributů": ["1", "2", "3", "4", "5"],
                        "vyřazené atributy": ["zaplaceno, cena a sleva", "cena, sleva a aktivní dny",
                                              "zaplaceno a aktivní dny", "zaplaceno, cena, sleva a aktivní dny"]},
                       feedback=[(0, "4", prepocet), (0, "3", prepocet),
                                 (0, "1", "Po vyřazení zaplacené částky má aktivní dny pořád VIF 14, a postup proto "
                                          "pokračuje."),
                                 (1, "zaplaceno, cena a sleva", prepocet),
                                 (1, "zaplaceno, cena, sleva a aktivní dny", prepocet),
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
                      unit="zákazníků", label="odejde zákazníků:",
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
    return GuidedTask([(0.795, 0.805, "správně", ""), (79.5, 80.5, "správně", ""),
                       (0.195, 0.205, "blízko", "0,2 je část rozdílů uvnitř skupin. η² je ta druhá část, kterou "
                                                "vysvětlí skupiny."),
                       (3.95, 4.05, "blízko", "Dělili jste rozdíly mezi skupinami rozdíly uvnitř skupin. Ve jmenovateli "
                                              "mají být celkové rozdíly."),
                       (15.5, 16.5, "blízko", "To je jen jeden z mezivýsledků. η² je podíl: rozdíly mezi skupinami ÷ "
                                              "celkové rozdíly."),
                       (19.5, 20.5, "blízko", "To je jen jeden z mezivýsledků. η² je podíl: rozdíly mezi skupinami ÷ "
                                              "celkové rozdíly."),
                       (1.245, 1.255, "blízko", "Zlomek je obráceně. Do čitatele patří rozdíly mezi skupinami.")],
                      label="η²:",
                      hint="Nejdřív spočítejte tři průměry: všech čtyř zákazníků, skupiny TRUE a skupiny FALSE.",
                      solution="Průměr všech čtyř je 5 hodin, skupiny TRUE 3 hodiny a skupiny FALSE 7 hodin. Celkové "
                               "rozdíly: (2 − 5)² + (4 − 5)² + (6 − 5)² + (8 − 5)² = 9 + 1 + 1 + 9 = 20. Rozdíly mezi "
                               "skupinami: (3 − 5)² + (3 − 5)² + (7 − 5)² + (7 − 5)² = 16. η² = 16 ÷ 20 = <b>0,8</b>. "
                               "Rozdělení na odcházející a zůstávající tedy vysvětlí 80 % rozdílů v poslechu, zbylých "
                               "20 % jsou rozdíly uvnitř skupin (Adam proti Báře, Cyril proti Daně). Takový atribut by "
                               "o odchodu hodně prozradil. Kolik vyjde u našich atributů, ukáže další buňka.").show()
