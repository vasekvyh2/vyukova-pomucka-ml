"""ml_toolkit: postupy z výukových notebooků jako funkce, které si můžete zkopírovat a použít.

Každá funkce je samostatná: má vlastní importy, nepotřebuje pomocné soubory projektu (helpers_*.py)
a funguje s libovolným klasifikátorem ze scikit-learn, který umí predict_proba(). Výkon modelu
funkce měří jako PR-AUC (average_precision_score), stejně jako notebooky.

Použití v notebooku nebo ve vlastním skriptu (soubor leží v hlavní složce projektu):

    from ml_toolkit import forward_selection, bisection_sample_size
    help(forward_selection)   # popis argumentů a příklad

Obsah:

Notebook 2, výběr atributů
    remove_high_vif()                  odstraňování atributů s vysokým VIF po jednom
    forward_selection()                dopředná selekce (wrapper metoda)
    backward_elimination()             zpětná eliminace (wrapper metoda)
    recursive_feature_elimination()    RFE podle důležitosti atributů v modelu
    one_standard_error_rule()          výběr nejmenší sady pravidlem jedné směrodatné chyby

Notebook 3, velikost trénovacího vzorku
    bisection_sample_size()            bisekce s cílem nebo t-testem (Olaniran et al., 2026)
    progressive_sampling()             progresivní vzorkování s kontrolním krokem (Provost et al., 1999)

Spuštění ukázky na umělých datech:
    python ml_toolkit.py
"""

# ---------------------------------------------------------------------------------------------
# Notebook 2: výběr atributů
# ---------------------------------------------------------------------------------------------


def remove_high_vif(X, threshold: float = 10.0, verbose: bool = True) -> dict:
    """Odstraňuje po jednom atributy s vysokým VIF, dokud všechny nemají VIF pod hranicí.

    VIF (Variance Inflation Factor) říká, jak dobře jde atribut dopočítat z ostatních atributů
    lineární regresí: VIF = 1 ÷ (1 − R²). Atributy s vysokým VIF se navzájem nahrazují, a proto
    je nemažeme najednou: vyřadíme ten s nejvyšším VIF, VIF spočítáme znovu a opakujeme.
    Hranice 10 odpovídá tomu, že ostatní atributy vysvětlí atribut z 90 % (James et al., 2023).

    Argumenty:
        X (pandas.DataFrame): číselné atributy bez cílové proměnné a bez chybějících hodnot
            (chybějící hodnoty předem nahraďte, např. X.fillna(0)).
        threshold (float): hranice VIF, výchozí 10.0 (běžně 5 až 10).
        verbose (bool): když True, vypíše každý odstraněný atribut.

    Vrací:
        dict: "kept" (list ponechaných atributů), "removed" (list odstraněných v pořadí
        odstranění) a "vif" (pandas.Series s VIF ponechaných atributů, seřazená sestupně).

    Výjimky:
        ValueError: když X obsahuje chybějící hodnoty.

    Příklad:
        >>> result = remove_high_vif(numeric.fillna(0), threshold=10)
        >>> result["removed"]
    """
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    if X.isna().any().any():
        raise ValueError("X obsahuje chybějící hodnoty. Nahraďte je předem, např. X.fillna(0).")

    def vif_all(data: pd.DataFrame) -> pd.Series:
        """VIF každého sloupce: R² regrese sloupce na všech ostatních sloupcích."""
        values = {}
        for column in data.columns:
            others = data.drop(columns=column)
            r2 = LinearRegression().fit(others, data[column]).score(others, data[column])
            values[column] = np.inf if r2 >= 1 - 1e-12 else 1 / (1 - r2)  # přesná závislost = nekonečno
        return pd.Series(values).sort_values(ascending=False)

    removed = []
    vif = vif_all(X)
    while vif.iloc[0] >= threshold and len(vif) > 1:
        feature = vif.index[0]  # atribut s nejvyšším VIF
        removed.append(feature)
        if verbose:
            print(f"odstraňuji {feature} (VIF {vif.iloc[0]:.1f})")
        vif = vif_all(X.drop(columns=removed))  # po odstranění se VIF ostatních často sníží
    return {"kept": list(vif.index), "removed": removed, "vif": vif}


def forward_selection(model, X_train, y_train, X_val, y_val, groups: "dict | None" = None,
                      verbose: bool = True):
    """Vybírá atributy dopřednou selekcí: v každém kroku přidá ten, se kterým je model nejlepší.

    Začne bez atributů. V každém kroku zkusí ke zvoleným atributům přidat každý zbývající,
    natrénuje model a změří PR-AUC na validačních datech. Přidá atribut s nejlepším výsledkem
    a pokračuje, dokud nepřidá všechny. Je to wrapper metoda: vidí atributy v kontextu ostatních,
    ale trénuje hodně modelů (pro 27 atributů 378).

    Argumenty:
        model: klasifikátor ze scikit-learn s metodou predict_proba(). Funkce si ho kopíruje.
        X_train, X_val (pandas.DataFrame): trénovací a validační atributy se stejnými sloupci.
        y_train, y_val: cílová proměnná (0 a 1) k X_train a X_val.
        groups (dict nebo None): atribut → seznam jeho sloupců, když má kategorický atribut po
            one-hot kódování víc sloupců (např. {"city": ["city_1", "city_4"]}). None znamená, že
            každý sloupec je samostatný atribut.
        verbose (bool): když True, vypíše přidaný atribut v každém kroku.

    Vrací:
        pandas.DataFrame: jeden řádek na krok se sloupci "n_features", "pr_auc", "added"
        (přidaný atribut) a "features" (seznam atributů v sadě).

    Příklad:
        >>> history = forward_selection(LogisticRegression(max_iter=1000), X_tr, y_tr, X_va, y_va)
        >>> history.sort_values("pr_auc").tail(1)
    """
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score

    groups = groups or {column: [column] for column in X_train.columns}

    def score(features: list) -> float:
        """Natrénuje model na sloupcích zvolených atributů a vrátí PR-AUC na validaci."""
        columns = [column for feature in features for column in groups[feature]]
        fitted = clone(model).fit(X_train[columns], y_train)
        return average_precision_score(y_val, fitted.predict_proba(X_val[columns])[:, 1])

    selected, remaining, rows = [], list(groups), []
    while remaining:
        candidates = {feature: score(selected + [feature]) for feature in remaining}
        best = max(candidates, key=candidates.get)  # atribut, se kterým je model nejlepší
        selected.append(best)
        remaining.remove(best)
        rows.append({"n_features": len(selected), "pr_auc": candidates[best], "added": best,
                     "features": list(selected)})
        if verbose:
            print(f"{len(selected):>3}: + {best}, PR-AUC {candidates[best]:.4f}")
    return pd.DataFrame(rows)


def backward_elimination(model, X_train, y_train, X_val, y_val, groups: "dict | None" = None,
                         verbose: bool = True):
    """Vybírá atributy zpětnou eliminací: v každém kroku odebere ten, bez kterého je model nejlepší.

    Začne se všemi atributy. V každém kroku zkusí odebrat každý atribut, natrénuje model bez něj
    a změří PR-AUC na validačních datech. Odebere atribut, bez kterého je model nejlepší, a
    pokračuje, dokud nezbude jeden. Jako dopředná selekce je hladová: rozhodnutí už nevrací.

    Argumenty:
        model: klasifikátor ze scikit-learn s metodou predict_proba(). Funkce si ho kopíruje.
        X_train, X_val (pandas.DataFrame): trénovací a validační atributy se stejnými sloupci.
        y_train, y_val: cílová proměnná (0 a 1) k X_train a X_val.
        groups (dict nebo None): atribut → seznam jeho sloupců (viz forward_selection()).
            None znamená, že každý sloupec je samostatný atribut.
        verbose (bool): když True, vypíše odebraný atribut v každém kroku.

    Vrací:
        pandas.DataFrame: jeden řádek na krok (první řádek je model se všemi atributy) se sloupci
        "n_features", "pr_auc", "removed" a "features".

    Příklad:
        >>> history = backward_elimination(LogisticRegression(max_iter=1000), X_tr, y_tr, X_va, y_va)
    """
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score

    groups = groups or {column: [column] for column in X_train.columns}

    def score(features: list) -> float:
        """Natrénuje model na sloupcích zvolených atributů a vrátí PR-AUC na validaci."""
        columns = [column for feature in features for column in groups[feature]]
        fitted = clone(model).fit(X_train[columns], y_train)
        return average_precision_score(y_val, fitted.predict_proba(X_val[columns])[:, 1])

    selected = list(groups)
    rows = [{"n_features": len(selected), "pr_auc": score(selected), "removed": None,
             "features": list(selected)}]
    while len(selected) > 1:
        candidates = {feature: score([f for f in selected if f != feature]) for feature in selected}
        worst = max(candidates, key=candidates.get)  # atribut, bez kterého je model nejlepší
        selected.remove(worst)
        rows.append({"n_features": len(selected), "pr_auc": candidates[worst], "removed": worst,
                     "features": list(selected)})
        if verbose:
            print(f"{len(selected):>3}: − {worst}, PR-AUC {candidates[worst]:.4f}")
    return pd.DataFrame(rows)


def recursive_feature_elimination(model, X_train, y_train, X_val, y_val,
                                  groups: "dict | None" = None, verbose: bool = True):
    """Vybírá atributy metodou RFE: opakovaně odebere atribut, který model považuje za nejméně důležitý.

    Na rozdíl od zpětné eliminace výkon v každém kroku nezkouší, jen se zeptá modelu na
    důležitost atributů: u lineárního modelu absolutní hodnota vah (coef_), u stromových modelů
    feature_importances_. Natrénuje proto jen tolik modelů, kolik je atributů.

    Argumenty:
        model: klasifikátor ze scikit-learn s predict_proba() a s atributem coef_ nebo
            feature_importances_ po natrénování. Funkce si ho kopíruje.
        X_train, X_val (pandas.DataFrame): trénovací a validační atributy se stejnými sloupci.
        y_train, y_val: cílová proměnná (0 a 1) k X_train a X_val.
        groups (dict nebo None): atribut → seznam jeho sloupců. Důležitosti sloupců jednoho
            atributu se sečtou. None znamená, že každý sloupec je samostatný atribut.
        verbose (bool): když True, vypíše odebraný atribut v každém kroku.

    Vrací:
        pandas.DataFrame: jeden řádek na krok se sloupci "n_features", "pr_auc" (výkon sady
        před odebráním), "removed" a "features".

    Výjimky:
        ValueError: když model po natrénování nemá coef_ ani feature_importances_.

    Příklad:
        >>> history = recursive_feature_elimination(GradientBoostingClassifier(), X_tr, y_tr, X_va, y_va)
    """
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score

    groups = groups or {column: [column] for column in X_train.columns}
    column_to_feature = {column: feature for feature, columns in groups.items() for column in columns}
    features, rows = list(groups), []
    while features:
        columns = [column for feature in features for column in groups[feature]]
        fitted = clone(model).fit(X_train[columns], y_train)
        pr_auc = average_precision_score(y_val, fitted.predict_proba(X_val[columns])[:, 1])
        if hasattr(fitted, "coef_"):
            weights = np.abs(fitted.coef_[0])  # záporná váha je stejně důležitá jako kladná
        elif hasattr(fitted, "feature_importances_"):
            weights = fitted.feature_importances_
        else:
            raise ValueError("Model nemá coef_ ani feature_importances_. RFE potřebuje důležitost atributů.")
        importance = pd.Series(weights, index=columns).groupby(column_to_feature).sum()
        weakest = importance.idxmin()
        rows.append({"n_features": len(features), "pr_auc": pr_auc, "removed": weakest,
                     "features": list(features)})
        if verbose:
            print(f"{len(features):>3} atributů: PR-AUC {pr_auc:.4f}, odebírám {weakest}")
        features.remove(weakest)
    return pd.DataFrame(rows)


def one_standard_error_rule(history, model, X_train, y_train, X_val, y_val,
                            groups: "dict | None" = None, n_bootstrap: int = 300,
                            random_state: int = 0) -> dict:
    """Vybere z historie výběru atributů nejmenší sadu, která je od nejlepší horší nejvýš o jednu SE.

    Malé rozdíly v PR-AUC mohou být jen náhoda konkrétního validačního vzorku. Směrodatnou chybu
    (SE) nejlepší sady odhadneme bootstrapem: validační vzorek mnohokrát převzorkujeme s
    opakováním a změříme, jak moc PR-AUC kolísá. Sady horší nejvýš o jednu SE považujeme za
    stejně dobré a vezmeme nejmenší z nich (Hastie et al., 2009).

    Argumenty:
        history (pandas.DataFrame): výstup forward_selection(), backward_elimination() nebo
            recursive_feature_elimination() se sloupci "n_features", "pr_auc" a "features".
        model, X_train, y_train, X_val, y_val, groups: stejné jako při výběru atributů. Nejlepší
            sada se natrénuje znovu, aby šlo PR-AUC převzorkovat.
        n_bootstrap (int): počet převzorkování, výchozí 300.
        random_state (int): semínko převzorkování.

    Vrací:
        dict: "features" (vybraná sada), "pr_auc" (její PR-AUC), "best_pr_auc", "standard_error"
        a "limit" (nejlepší PR-AUC − SE).

    Příklad:
        >>> choice = one_standard_error_rule(history, model, X_tr, y_tr, X_va, y_va)
        >>> choice["features"]
    """
    import numpy as np
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score

    groups = groups or {column: [column] for column in X_train.columns}
    best_row = history.loc[history["pr_auc"].idxmax()]
    columns = [column for feature in best_row["features"] for column in groups[feature]]
    probabilities = clone(model).fit(X_train[columns], y_train).predict_proba(X_val[columns])[:, 1]

    # Bootstrap: losujeme validační zákazníky s opakováním a pokaždé spočítáme PR-AUC znovu.
    rng = np.random.default_rng(random_state)
    y_array = np.asarray(y_val)
    scores = []
    for _ in range(n_bootstrap):
        index = rng.integers(0, len(y_array), len(y_array))
        scores.append(average_precision_score(y_array[index], probabilities[index]))
    standard_error = float(np.std(scores, ddof=1))

    limit = best_row["pr_auc"] - standard_error
    good_enough = history[history["pr_auc"] >= limit]
    chosen = good_enough.loc[good_enough["n_features"].idxmin()]  # nejmenší stejně dobrá sada
    return {"features": list(chosen["features"]), "pr_auc": float(chosen["pr_auc"]),
            "best_pr_auc": float(best_row["pr_auc"]), "standard_error": standard_error,
            "limit": float(limit)}


# ---------------------------------------------------------------------------------------------
# Notebook 3: velikost trénovacího vzorku
# ---------------------------------------------------------------------------------------------


def bisection_sample_size(model, X, y, X_val, y_val, target: float = 0.95,
                          criterion: str = "target", n_repeats: int = 10, min_n: int = 200,
                          max_n: "int | None" = None, precision: float = 0.02,
                          random_state: int = 0, verbose: bool = True) -> dict:
    """Najde velikost trénovacího vzorku bisekcí (půlením intervalu).

    Bisekce nejdřív natrénuje modely na největším vzorku (měřítko) a pak opakovaně zkouší střed
    intervalu: když je střed dost dobrý, hledá mezi menšími vzorky, jinak mezi většími. Skončí,
    když je horní mez nejvýš o `precision` větší než dolní. Hodí se, když si můžeme dovolit
    natrénovat model na všech datech (Olaniran et al., 2026).

    Argumenty:
        model: klasifikátor ze scikit-learn s metodou predict_proba(). Funkce si ho pro každé
            natrénování zkopíruje, původní model se nemění.
        X (pandas.DataFrame nebo numpy.ndarray): trénovací atributy, ze kterých se losují vzorky.
        y (pandas.Series nebo numpy.ndarray): cílová proměnná (0 a 1) k X.
        X_val, y_val: validační data, na kterých se měří PR-AUC. Nesmí se překrývat s X.
        target (float): u kritéria "target" podíl PR-AUC největšího vzorku, kterého musí střed
            dosáhnout, výchozí 0.95 (rozumně 0.90 až 0.99). U kritéria "ttest" hladina
            významnosti, výchozí 0.05.
        criterion (str): "target" (cíl: aspoň target × průměr na maximu), nebo "ttest" (střed je
            dost dobrý, když jednostranný Welchův t-test neprokáže, že je horší než maximum).
        n_repeats (int): počet modelů na každé velikosti vzorku (κ), výchozí 10.
        min_n (int): nejmenší vzorek, dolní mez intervalu, výchozí 200.
        max_n (int nebo None): největší vzorek, horní mez. None znamená všechna data v X.
        precision (float): požadovaná přesnost, výchozí 0.02 (horní mez nejvýš o 2 % nad dolní).
        random_state (int): semínko losování. Stejné semínko dá stejné vzorky.
        verbose (bool): když True, vypíše jeden řádek za každý krok.

    Vrací:
        dict: "sample_size" (int, doporučená velikost vzorku = poslední horní mez),
        "n_models" (int, počet natrénovaných modelů) a "steps" (list slovníků s průběhem).

    Výjimky:
        ValueError: když min_n není menší než max_n nebo když kritérium neznáme.

    Příklad:
        >>> from sklearn.ensemble import HistGradientBoostingClassifier
        >>> result = bisection_sample_size(HistGradientBoostingClassifier(), X, y, X_val, y_val)
        >>> result["sample_size"]
    """
    import numpy as np
    from scipy.stats import ttest_ind
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score
    from sklearn.utils import resample

    max_n = len(y) if max_n is None else max_n
    if not min_n < max_n <= len(y):
        raise ValueError(f"Musí platit min_n < max_n <= počet řádků v X. Teď min_n = {min_n}, "
                         f"max_n = {max_n}, řádků {len(y)}.")
    if criterion not in ("target", "ttest"):
        raise ValueError(f'Kritérium musí být "target", nebo "ttest", ne "{criterion}".')

    def scores(n: int) -> np.ndarray:
        """Natrénuje n_repeats modelů na náhodných vzorcích velikosti n a vrátí jejich PR-AUC."""
        values = []
        for repeat in range(n_repeats):
            # Vzorek losujeme stratifikovaně (stratify=y), aby měl stejný podíl odcházejících
            # zákazníků jako celá data. Každé opakování má jiné semínko, a tedy jiné zákazníky.
            X_sample, y_sample = resample(X, y, n_samples=n, replace=False, stratify=y,
                                          random_state=random_state + repeat)
            fitted = clone(model).fit(X_sample, y_sample)
            probabilities = fitted.predict_proba(X_val)[:, 1]  # pravděpodobnost třídy 1
            values.append(average_precision_score(y_val, probabilities))  # PR-AUC
        return np.array(values)

    def is_good_enough(values: np.ndarray) -> bool:
        """Rozhodne podle zvoleného kritéria, jestli je vzorek dost dobrý."""
        if criterion == "target":
            return values.mean() >= target * top.mean()
        # Welchův t-test (equal_var=False) nepředpokládá stejný rozptyl obou skupin.
        # alternative="less" se ptá jen na to, jestli je vzorek HORŠÍ než maximum.
        p_value = ttest_ind(values, top, equal_var=False, alternative="less").pvalue
        return p_value >= target  # zhoršení se nepodařilo prokázat

    # Krok 1 (v tabulkách krok 0): modely na největším vzorku jsou měřítko, se kterým porovnáváme
    # všechny menší vzorky. Nejmenší vzorek ohraničuje interval zdola: kdyby už on byl dost
    # dobrý, nebylo by co hledat.
    top = scores(max_n)
    bottom = scores(min_n)
    lower, upper = min_n, max_n
    steps = [{"step": 0, "n": (max_n, min_n), "mean_pr_auc": (top.mean(), bottom.mean()),
              "lower": lower, "upper": upper}]
    if verbose:
        print(f"krok 0: největší vzorek {max_n} (PR-AUC {top.mean():.4f}), "
              f"nejmenší {min_n} (PR-AUC {bottom.mean():.4f})")
    if is_good_enough(bottom):
        return {"sample_size": min_n, "n_models": 2 * n_repeats, "steps": steps}

    # Krok 4: půlíme, dokud horní mez není nejvýš o `precision` větší než dolní.
    while upper / lower > 1 + precision:
        # Krok 2: modely na středu intervalu.
        midpoint = (lower + upper) // 2
        values = scores(midpoint)
        good_enough = is_good_enough(values)

        # Krok 3: dost dobrý střed se stane horní mezí, nedost dobrý dolní mezí.
        if good_enough:
            upper = midpoint
        else:
            lower = midpoint
        steps.append({"step": len(steps), "n": midpoint, "mean_pr_auc": values.mean(),
                      "good_enough": bool(good_enough), "lower": lower, "upper": upper})
        if verbose:
            verdict = "dost dobrý" if good_enough else "horší"
            print(f"krok {len(steps) - 1}: střed {midpoint}, PR-AUC {values.mean():.4f}, {verdict}, "
                  f"interval {lower} až {upper}")

    # Horní mez bereme jako výsledek: o ní jako jediné víme, že pravidlo splnila.
    # Modely: na maximu, na minimu a na každém středu (krok 0 má dvě velikosti).
    return {"sample_size": upper, "n_models": (len(steps) + 1) * n_repeats, "steps": steps}


def progressive_sampling(model, X, y, X_val, y_val, n0: int = 500, factor: float = 2,
                         width: float = 1.25, gain_threshold: float = 0.05,
                         criterion: str = "gain", n_repeats: int = 10,
                         max_n: "int | None" = None, verify: bool = True,
                         random_state: int = 0, verbose: bool = True) -> dict:
    """Zvětšuje trénovací vzorek, dokud se další data vyplácejí (progresivní vzorkování).

    Metoda trénuje na vzorcích geometrické řady n0, factor·n0, factor²·n0, … V každém bodu řady
    natrénuje modely na třech velikostech v okolí bodu, proloží je přímkou a ze sklonu odhadne
    zisk: o kolik procent by se PR-AUC zlepšilo, kdybychom data zdvojnásobili. Nepotřebuje
    model na všech datech, a proto se hodí, když data teprve přibývají (Provost et al., 1999).

    Argumenty:
        model: klasifikátor ze scikit-learn s metodou predict_proba(). Funkce si ho pro každé
            natrénování zkopíruje, původní model se nemění.
        X (pandas.DataFrame nebo numpy.ndarray): trénovací atributy, ze kterých se losují vzorky.
        y (pandas.Series nebo numpy.ndarray): cílová proměnná (0 a 1) k X.
        X_val, y_val: validační data, na kterých se měří PR-AUC. Nesmí se překrývat s X.
        n0 (int): první bod řady, výchozí 500.
        factor (float): kolikrát se vzorek v každém kroku zvětší, výchozí 2.
        width (float): okolí bodu: menší vzorek je n / width, větší n × width, výchozí 1.25 (±25 %).
        gain_threshold (float): hranice zisku jako podíl, výchozí 0.05 (5 %). Spočítá se jako
            náklad na další krok ÷ výnos z 1 % zlepšení PR-AUC.
        criterion (str): "gain" (zastav, když je zisk pod hranicí), nebo "zero" (zastav, když
            95% interval sklonu obsahuje nulu, původní kritérium Provosta et al.).
        n_repeats (int): počet modelů na každé velikosti v okolí bodu, výchozí 10.
        max_n (int nebo None): největší možný vzorek. None znamená všechna data v X.
        verify (bool): kontrolní krok proti falešnému platu, výchozí True. Když se metoda
            zastaví v bodě n, natrénuje ještě n_repeats modelů na čtyřnásobku dat (4n). Když jsou
            lepší o víc než dvojnásobek hranice (dva kroky řady, každý smí přinést až hranici),
            zastavení bylo předčasné a metoda pokračuje. Původní metoda kontrolu nedělá.
        random_state (int): semínko losování. Stejné semínko dá stejné vzorky.
        verbose (bool): když True, vypíše jeden řádek za každý bod řady.

    Vrací:
        dict: "sample_size" (int, bod řady, kde se metoda zastavila), "stopped" (bool, False
        znamená, že došla data dřív, než se zastavila), "n_models" (int, včetně kontrolních
        modelů) a "steps" (list slovníků s průběhem. Kontrolní krok má klíč "check").

    Výjimky:
        ValueError: když n0 je moc velké pro data nebo když kritérium neznáme.

    Příklad:
        >>> from sklearn.ensemble import HistGradientBoostingClassifier
        >>> result = progressive_sampling(HistGradientBoostingClassifier(), X, y, X_val, y_val)
        >>> result["sample_size"]
    """
    import numpy as np
    from scipy.stats import linregress, t
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score
    from sklearn.utils import resample

    max_n = len(y) if max_n is None else max_n
    if round(n0 * width) > max_n:
        raise ValueError(f"Okolí prvního bodu (n0 × width = {round(n0 * width)}) je větší než "
                         f"max_n = {max_n}. Zmenšete n0 nebo width.")
    if criterion not in ("gain", "zero"):
        raise ValueError(f'Kritérium musí být "gain", nebo "zero", ne "{criterion}".')

    def scores(size: int) -> list:
        """Natrénuje n_repeats modelů na náhodných vzorcích velikosti size a vrátí jejich PR-AUC."""
        result = []
        for repeat in range(n_repeats):
            # Stratifikovaný vzorek: stejný podíl třídy 1 jako v celých datech.
            X_sample, y_sample = resample(X, y, n_samples=size, replace=False, stratify=y,
                                          random_state=random_state + repeat)
            fitted = clone(model).fit(X_sample, y_sample)
            result.append(average_precision_score(y_val, fitted.predict_proba(X_val)[:, 1]))
        return result

    steps, n, n_models = [], n0, 0
    while True:
        # Krok 1: modely na třech velikostech v okolí bodu n (menší, stejná, větší).
        sizes, values = [], []
        for size in (round(n / width), n, round(n * width)):
            sizes += [size] * n_repeats
            values += scores(size)
        n_models += 3 * n_repeats

        # Krok 2: přímka proložená modely ukáže, o kolik PR-AUC roste na 1 000 zákazníků (sklon).
        fit = linregress(np.array(sizes) / 1000, values)
        t_quantile = t.ppf(0.975, len(values) - 2)  # kvantil Studentova rozdělení pro 95% interval
        slope_interval = (fit.slope - t_quantile * fit.stderr, fit.slope + t_quantile * fit.stderr)

        # Zisk při zdvojnásobení: dalších n zákazníků přidá sklon × (n ÷ 1 000) PR-AUC. Vydělením
        # průměrným PR-AUC dostaneme zlepšení jako podíl. Přímka předpokládá, že křivka roste
        # stejně rychle po celé zdvojnásobení. Křivka se ale ohýbá, a tak zisk spíš přeceňuje.
        gain = fit.slope * (n / 1000) / np.mean(values)

        # Krok 3: rozhodnutí podle zvoleného kritéria.
        if criterion == "gain":
            stop = gain < gain_threshold
        else:
            stop = slope_interval[0] <= 0 <= slope_interval[1]  # růst nejde prokázat
        steps.append({"n": n, "mean_pr_auc": float(np.mean(values)), "slope": fit.slope,
                      "slope_interval": slope_interval, "gain": gain, "stop": bool(stop)})
        if verbose:
            print(f"bod {n}: PR-AUC {np.mean(values):.4f}, zisk {100 * gain:.1f} %, "
                  f"{'zastavit' if stop else 'pokračovat'}")

        # Kontrolní krok: zastavení ověříme na čtyřnásobku dat. Nestabilní model může na malém
        # vzorku náhodou vypadat, že se přestal zlepšovat (falešné plato).
        if stop and verify and 4 * n <= max_n:
            mean_here = np.mean(values[n_repeats:2 * n_repeats])  # modely přesně na velikosti n
            mean_check = np.mean(scores(4 * n))
            n_models += n_repeats
            improvement = mean_check / mean_here - 1
            false_plateau = improvement > 2 * gain_threshold
            steps[-1]["check"] = {"n": 4 * n, "improvement": improvement, "false_plateau": false_plateau}
            if verbose:
                print(f"  kontrola na {4 * n}: PR-AUC o {100 * improvement:.1f} % vyšší, "
                      f"{'falešné plato, pokračujeme' if false_plateau else 'zastavení potvrzeno'}")
            stop = not false_plateau

        # Konec: metoda se zastavila, nebo by okolí dalšího bodu přesáhlo dostupná data.
        out_of_data = round(n * factor * width) > max_n
        if stop or out_of_data:
            return {"sample_size": n, "stopped": bool(stop), "n_models": n_models, "steps": steps}
        n = int(round(n * factor))


if __name__ == "__main__":
    # Ukázka na umělých datech: 9 % třídy 1, podobně jako odchod zákazníků v KKBox.
    # Pro vlastní data nahraďte make_classification svými X a y.
    import pandas as pd
    from sklearn.datasets import make_classification
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    X_all, y_all = make_classification(n_samples=60_000, n_features=12, n_informative=5, n_redundant=3,
                                       weights=[0.91], flip_y=0.05, random_state=42)
    X_all = pd.DataFrame(X_all, columns=[f"x{i}" for i in range(X_all.shape[1])])
    X_train, X_valid, y_train, y_valid = train_test_split(X_all, y_all, test_size=10_000,
                                                          stratify=y_all, random_state=42)

    print("Odstraňování atributů s vysokým VIF:")
    vif = remove_high_vif(X_train, threshold=10)
    print(f"ponecháno {len(vif['kept'])} atributů\n")

    print("Dopředná selekce s logistickou regresí:")
    lr = LogisticRegression(max_iter=1000)
    history = forward_selection(lr, X_train[:5_000], y_train[:5_000], X_valid, y_valid, verbose=False)
    choice = one_standard_error_rule(history, lr, X_train[:5_000], y_train[:5_000], X_valid, y_valid)
    print(f"pravidlo jedné SE vybralo atributy {', '.join(choice['features'])} (počet: {len(choice['features'])})\n")

    gb = HistGradientBoostingClassifier(early_stopping=True, random_state=0)
    print("Bisekce s cílem 95 % maxima:")
    bisection = bisection_sample_size(gb, X_train, y_train, X_valid, y_valid, n_repeats=5)
    print(f"doporučená velikost vzorku: {bisection['sample_size']}, "
          f"natrénováno {bisection['n_models']} modelů\n")

    print("Progresivní vzorkování s hranicí zisku 5 % a kontrolním krokem:")
    progressive = progressive_sampling(gb, X_train, y_train, X_valid, y_valid, n_repeats=5)
    print(f"zastavilo se u {progressive['sample_size']}, natrénováno {progressive['n_models']} modelů")
