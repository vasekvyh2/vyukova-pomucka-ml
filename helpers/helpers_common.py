"""Společné pomocné funkce všech notebooků výukové pomůcky (dataset KKBox churn).

Konstanty projektu (cesty, cílová proměnná, semínko), popisy atributů, formátování čísel, příprava dat
a vzorků zákazníků, modely a obecné úlohy pro studenty (Task, NumbersTask, GuidedTask, ChoiceTask).
Funkce jen pro jeden notebook jsou v helpers_01.py až helpers_04.py, společné třídy úloh v helpers_tasks.py.
Všechny tyto soubory leží ve složce helpers/.

Uspořádání složky (cesty jsou v konstantách *_DIR níže):
    data/       KKBOX_data.csv
    results/    předpočty (precompute_*.json, sample_size/) a nastavení, která si notebooky předávají
                (selected_features.json z notebooku 2, model_settings.json z notebooku 3)
    scripts/    skripty pro předpočty; spouštějí se z hlavní složky, např.
                python scripts/precompute_learning_curves.py
    thesis/     podklady pro text bakalářské práce (poznámky, grafy v PDF)
    extras/     ověřovací notebooky, které nejsou součástí výukové pomůcky
    backups/    zálohy

Názvy funkcí a proměnných jsou anglicky, popisy a výpisy česky.
"""
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import math
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import display
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Neškodné upozornění scikit-learn při paralelním trénování (random forest s n_jobs=-1) v některých
# verzích joblib: výsledky neovlivňuje, jen zahlcuje výstup buněk.
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*", category=UserWarning)

__all__ = [
    "check_precomputes",
    "code_block",
    "PROJECT_DIR",
    "DATA_DIR",
    "RESULTS_DIR",
    "DATA_PATH",
    "TARGET",
    "SEED",
    "CLASS_NAMES",
    "CLASS_COLORS",
    "CATEGORICAL_FEATURES",
    "FEATURE_DESCRIPTIONS",
    "fmt_number",
    "fmt_percent",
    "example_value",
    "plot_class_distribution",
    "TEST_SIZE",
    "MIN_CATEGORY_SHARE",
    "THRESHOLD",
    "SELECTED_FEATURES_FILE",
    "load_selected_features",
    "VALIDATION_SIZE",
    "MODEL_SETTINGS_FILE",
    "OFFER_COST",
    "CUSTOMER_VALUE",
    "CAMPAIGN_SUCCESS",
    "CAMPAIGN_THRESHOLD",
    "TEXT_REFERENCE_FILE",
    "save_text_reference",
    "Encoder",
    "prepare_split",
    "prepare_data",
    "training_sample",
    "sample_matrix",
    "MODELS",
    "make_model",
    "Task",
    "task_churn_count",
    "task_most_missing",
    "NumbersTask",
    "GuidedTask",
    "ChoiceTask",
    "ChoicesTask",
]

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)


# Parametry
PROJECT_DIR = Path(__file__).resolve().parent.parent  # hlavní složka s notebooky (helpers_*.py jsou v podsložce helpers/)


DATA_DIR = PROJECT_DIR / "data"  # KKBOX_data.csv


RESULTS_DIR = PROJECT_DIR / "results"  # předpočty a nastavení, která si notebooky předávají


DATA_PATH = DATA_DIR / "KKBOX_data.csv"
if not DATA_PATH.exists() and (DATA_DIR / "KKBOX_data.csv.xz").exists():
    DATA_PATH = DATA_DIR / "KKBOX_data.csv.xz"  # komprimovaná kopie z gitu (CSV má přes 100 MB), pd.read_csv() ji rozbalí sám


TARGET = "is_churn"   # binární cílová proměnná: 1 = churn, 0 = zůstal


SEED = 42                     # pevný náhodný seed kvůli reprodukovatelnosti


# Popisky a barvy tříd, stejné ve všech grafech
CLASS_NAMES = {0: "Zůstal (0)", 1: "Odešel, churn (1)"}


CLASS_COLORS = {CLASS_NAMES[0]: "#2a78d6", CLASS_NAMES[1]: "#eb6834"}


# Kategorické (textové) atributy datasetu
CATEGORICAL_FEATURES = ["gender", "city", "registered_via", "payment_method"]


# Popis atributů: skupina, původ a význam. „vznikl_z“ je vyplněné u atributů,
# které byly spočítané z jiných atributů datasetu nebo ze stejných záznamů (Část 2, kapitola 2.3).
#   převzatý   = hodnota byla přímo v původních datech KKBox
#   odvozený   = přepočet jedné hodnoty z původních dat nebo z jiných atributů
#   agregovaný = shrnutí mnoha záznamů zákazníka (plateb, dnů poslechu) do jednoho čísla
def _a(skupina, puvod, vyznam, vznikl_z=""):
    return {"skupina": skupina, "puvod": puvod, "vyznam": vyznam, "vznikl_z": vznikl_z}


FEATURE_DESCRIPTIONS = {
    "msno": _a("identifikátor", "převzatý", "Anonymizovaný identifikátor zákazníka."),
    "is_churn": _a("cílová proměnná", "převzatý", "1 = zákazník do 30 dnů po vypršení předplatného nekoupil nové (odešel), 0 = zůstal."),
    "age": _a("demografie", "převzatý", "Věk zákazníka. Hodnoty mimo rozmezí 1–99 let byly považovány za chybějící."),
    "gender": _a("demografie", "převzatý", "Pohlaví, chybějící hodnota = „unknown“."),
    "city": _a("demografie", "převzatý", "Město (anonymizovaný kód), chybějící = „unknown“."),
    "registered_via": _a("demografie", "převzatý", "Způsob registrace (anonymizovaný kód), chybějící = „unknown“."),
    "membership_len": _a("demografie", "odvozený", "Počet dní od registrace do 28. 2. 2017 (délka členství)."),
    "payment_method": _a("platby", "agregovaný", "Platební metoda poslední platby před 28. 2. 2017 (kód)."),
    "auto_renew": _a("platby", "agregovaný", "Zda měla poslední platba zapnuté automatické prodlužování (1 = ano)."),
    "last_paid": _a("platby", "agregovaný", "Skutečně zaplacená částka poslední platby (NT$), pomocný atribut."),
    "last_plan_days": _a("platby", "agregovaný", "Délka posledního tarifu ve dnech."),
    "last_list_price": _a("platby", "agregovaný", "Ceníková cena posledního tarifu (NT$), pomocný atribut."),
    "free_payments": _a("platby", "agregovaný", "Počet dní s platbou zdarma od 1. 1. 2016."),
    "monthly_price": _a("platby", "odvozený", "Poslední platba přepočtená na 30 dní, tedy kolik zákazník platí měsíčně.",
                        "last_paid ÷ last_plan_days × 30"),
    "discount": _a("platby", "odvozený", "Sleva u poslední platby: ceníková minus zaplacená cena.",
                   "last_list_price − last_paid"),
    "plan_changes": _a("platby", "agregovaný", "Kolikrát zákazník změnil délku placeného tarifu od 1. 1. 2016."),
    "num_of_canceled": _a("zrušení", "agregovaný", "Počet zrušení předplatného od 1. 1. 2016."),
    "days_since_canceled": _a("zrušení", "agregovaný", "Dní od posledního zrušení do 28. 2. 2017, 425 = nikdy nezrušil.",
                              "stejné záznamy o zrušení jako num_of_canceled (bez zrušení → 425)"),
    "active_days": _a("poslech", "agregovaný", "Počet dní v únoru 2017, kdy zákazník poslouchal."),
    "trend": _a("poslech", "agregovaný", "Relativní měsíční změna denního poslechu září 2016 až únor 2017 (sklon regresní přímky ÷ průměr)."),
    "hours_listened": _a("poslech", "agregovaný", "Hodiny poslechu v únoru 2017 (nejvýš 24 h denně)."),
    "finished_share": _a("poslech", "agregovaný", "Podíl skladeb dohraných do konce (únor 2017)."),
    "skip_share": _a("poslech", "agregovaný", "Podíl skladeb přeskočených před 25 % délky (únor 2017).",
                     "stejný jmenovatel (počet přehrání) jako finished_share"),
    "variety": _a("poslech", "agregovaný", "Podíl různých skladeb na všech přehráních, tedy pestrost poslechu (únor 2017)."),
    "days_since_last_active": _a("poslech", "agregovaný", "Dní od posledního poslechu do 28. 2. 2017, 790 = neposlouchal od 1. 1. 2015."),
    "weekend_share": _a("poslech", "agregovaný", "Podíl poslechu připadající na sobotu a neděli (únor 2017)."),
    "listening_variability": _a("poslech", "agregovaný", "Variační koeficient denního poslechu v únoru 2017: jak nepravidelně poslouchá."),
    "no_payment": _a("příznak", "odvozený", "1 = od 1. 1. 2016 žádná platba.", "chybějící platební atributy (payment_method = „unknown“)"),
    "no_listening": _a("příznak", "odvozený", "1 = v únoru 2017 neposlouchal.", "active_days = 0 (a chybějící podíly poslechu)"),
}


def fmt_number(n):
    """Celé číslo s mezerami mezi tisíci, např. 969 903."""
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    return f"{n:,}".replace(",", " ")


def fmt_percent(podil, decimals_=1):
    """Podíl (0–1) jako procenta s desetinnou čárkou, např. 8,9 %."""
    return f"{100 * podil:.{decimals_}f} %".replace(".", ",")


def example_value(column):
    """První nechybějící hodnota ve sloupci."""
    values_ = column.dropna()
    return values_.iloc[0] if len(values_) > 0 else None


def plot_class_distribution(counts_, shares_):
    """Vodorovný sloupcový graf počtu a podílu zákazníků v obou třídách."""
    fig = go.Figure(go.Bar(
        x=100 * shares_.to_numpy(),
        y=shares_.index,
        orientation="h",
        marker_color=[CLASS_COLORS[t] for t in shares_.index],
        text=[f"{fmt_number(counts_[t])} zákazníků ({fmt_percent(shares_[t], decimals_=2)})" for t in shares_.index],
        textposition="auto",
        hovertemplate="%{y}<br>%{text}<extra></extra>",
    ))
    fig.update_layout(
        title="Rozložení cílové proměnné",
        xaxis_title="podíl zákazníků (%)",
        yaxis_autorange="reversed",  # větší třída nahoře, stejně jako v tabulce
        template="plotly_white",
        height=280,
    )
    fig.show()


def svg_class_distribution(counts_, shares_, width_=720):
    """Stejný graf jako plot_class_distribution, ale jako obrázek SVG (do widgetu HTML v úlohách)."""
    vl, vp, vh, row_ = 150, 20, 40, 46
    height_ = vh + row_ * len(shares_) + 50
    x = lambda v: vl + v / 100 * (width_ - vl - vp)
    svg = [f"<svg width='{width_}' height='{height_}' style='font-family:sans-serif;font-size:13px'>",
           f"<text x='{vl}' y='22' font-size='16'>Rozložení cílové proměnné</text>"]
    for t in range(0, 101, 10):
        svg.append(f"<line x1='{x(t):.1f}' x2='{x(t):.1f}' y1='{vh}' y2='{height_ - 50}' stroke='#eee'/>"
                   f"<text x='{x(t):.1f}' y='{height_ - 34}' text-anchor='middle' fill='#555'>{t}</text>")
    for i, t in enumerate(shares_.index):
        y = vh + i * row_ + 6
        bar_width = x(100 * shares_[t]) - vl
        caption = f"{fmt_number(counts_[t])} zákazníků ({fmt_percent(shares_[t], decimals_=2)})"
        inside_ = bar_width > 260
        svg.append(f"<text x='{vl - 8}' y='{y + 22}' text-anchor='end'>{t}</text>"
                   f"<rect x='{vl}' y='{y}' width='{bar_width:.1f}' height='{row_ - 12}' fill='{CLASS_COLORS[t]}'/>"
                   f"<text x='{vl + bar_width - 8 if inside_ else vl + bar_width + 6:.1f}' y='{y + 22}' "
                   f"text-anchor='{'end' if inside_ else 'start'}' fill='{'white' if inside_ else '#333'}'>{caption}</text>")
    svg.append(f"<text x='{(vl + width_ - vp) / 2:.1f}' y='{height_ - 10}' text-anchor='middle' fill='#555'>"
               f"podíl zákazníků (%)</text></svg>")
    return "".join(svg)


TEST_SIZE = 100_000          # testovací vzorek pro závěrečné vyhodnocení modelů (kapitola 3)


MIN_CATEGORY_SHARE = 0.01        # vzácnější kategorie se nerozkládají do vlastního sloupce


def _c(x, des=3):
    """Číslo s desetinnou čárkou (bez znaménka u nuly, např. „0,000“ místo „−0,000“)."""
    if abs(x) < 0.5 * 10 ** -des:
        x = 0.0
    return f"{x:.{des}f}".replace(".", ",").replace("-", "−")


THRESHOLD = 0.5   # rozhodovací práh: zákazník s pravděpodobností odchodu ≥ 0,5 je označen jako churn


SELECTED_FEATURES_FILE = RESULTS_DIR / "selected_features.json"


def load_selected_features(path_=SELECTED_FEATURES_FILE):
    """Načte sadu atributů uloženou v notebooku 2."""
    return json.loads(Path(path_).read_text(encoding="utf-8"))


VALIDATION_SIZE = 100_000   # validační vzorek: podle něj volíme velikost vzorku a nastavení (notebook 3)


MODEL_SETTINGS_FILE = RESULTS_DIR / "model_settings.json"


# Ekonomika kampaně (smyšlená, pro výukové účely): notebook 3 podle ní volí práh, notebook 4 ji používá v kapitole 5
OFFER_COST = 100          # Kč za osloveného zákazníka


CUSTOMER_VALUE = 1000     # Kč, které přinese udržený zákazník


CAMPAIGN_SUCCESS = 30     # % odcházejících, které nabídka opravdu udrží


CAMPAIGN_THRESHOLD = OFFER_COST / (CAMPAIGN_SUCCESS / 100 * CUSTOMER_VALUE)   # od této pravděpodobnosti se nabídka vyplatí (1/3)


TEXT_REFERENCE_FILE = RESULTS_DIR / "text_reference.json"   # stav projektu, se kterým sedí čísla v textu notebooků


# Další předpočty, ze kterých jsou čísla v textu: soubor → (popis, notebooky). Learning curves se hlídají zvlášť.
TRACKED_PRECOMPUTES = {
    "precompute_combinations.json": ("předpočet pomůcky výběru atributů", (2,)),
    "sample_size/reference_learning_curves.json": ("předpočet referenční křivky", (3,)),
    "sample_size/method_runs.json": ("předpočet metod odhadu velikosti vzorku", (3,)),
    "sample_size/sandbox_runs.json": ("předpočet pískoviště odhadu velikosti vzorku", (3,)),
    "test_check.json": ("soubor s uloženými časy ze závěrečné kontroly na testu", (3,)),
}


class Encoder:
    """Převod tabulky zákazníků na matici pro modely.

    - číselné atributy: chybějící hodnoty → 0,
    - kategorické atributy: one-hot kódování: každá kategorie s podílem aspoň 1 % dostane
      vlastní sloupec 0/1 (např. payment_method=41).
    Kategorie se určí jednou z celého datasetu, takže všechny vzorky mají stejné sloupce.
    """

    def __init__(self, df, atributy):
        self.atributy = list(atributy)
        self.kategoricke = [a for a in atributy if a in CATEGORICAL_FEATURES]
        self.numeric_features = [a for a in atributy if a not in CATEGORICAL_FEATURES]
        self.categories = {}
        for k in self.kategoricke:
            shares_ = df[k].value_counts(normalize=True)
            self.categories[k] = list(shares_[shares_ >= MIN_CATEGORY_SHARE].index)
        self.columns_ = self.numeric_features + [f"{k}={h}" for k in self.kategoricke for h in self.categories[k]]
        self.column_map_ = {s: (s.split("=")[0] if "=" in s else s) for s in self.columns_}

    def __call__(self, radky):
        X = radky[self.numeric_features].fillna(0).astype("float32")
        for k in self.kategoricke:
            for h in self.categories[k]:
                X[f"{k}={h}"] = (radky[k] == h).astype("float32")
        return X.reset_index(drop=True)


def prepare_split(df):
    """Rozdělení zákazníků, které sdílejí všechny notebooky: stratifikovaný testovací a validační
    vzorek (po 100 000 zákazníků) a zbytek jako zásobník pro trénovací vzorky (training_sample)."""
    y = df[TARGET].astype(int).to_numpy()
    idx = np.arange(len(df))
    zasobnik, idx_te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    zasobnik, idx_va = train_test_split(zasobnik, test_size=VALIDATION_SIZE, stratify=y[zasobnik],
                                        random_state=SEED)
    zasobnik = np.random.RandomState(SEED).permutation(zasobnik)
    return SimpleNamespace(y=y, idx_te=idx_te, idx_va=idx_va, podil=y.mean(), max_velikost=len(zasobnik),
                           churn=zasobnik[y[zasobnik] == 1], stayed_=zasobnik[y[zasobnik] == 0])


def prepare_data(df, atributy):
    """Testovací a validační vzorek (po 100 000 zákazníků, stratifikované) a „zásobník“ pro trénování.

    Trénovací vzorky se berou ze zásobníku jako **vnořené a stratifikované**: menší vzorek
    je vždy začátkem většího a podíl churnu je v každém vzorku stejný jako v celém datasetu.
    """
    data = prepare_split(df)
    encoder_ = Encoder(df, atributy)
    data.df, data.encoder_, data.atributy = df, encoder_, list(atributy)
    data.X_va, data.y_va = encoder_(df.iloc[data.idx_va]), data.y[data.idx_va]
    data.X_te, data.y_te = encoder_(df.iloc[data.idx_te]), data.y[data.idx_te]
    idx_te, idx_va = data.idx_te, data.idx_va
    print(f"Testovací vzorek: {fmt_number(len(idx_te))}, validační vzorek: {fmt_number(len(idx_va))} zákazníků. "
          f"Pro trénování zbývá {fmt_number(data.max_velikost)} zákazníků.")
    print(f"{len(atributy)} atributů → {len(encoder_.columns_)} sloupců po one-hot kódování.")
    return data


_PORADI = {}                                     # náhodná pořadí zákazníků pro jednotlivá opakování


def _customer_order(data, posun):
    """Pořadí zákazníků pro jedno opakování. Posun 0 je základní náhodné pořadí zásobníku,
    každý další posun má vlastní nezávislé náhodné pořadí (vlastní semínko)."""
    if posun == 0:
        return data.churn, data.stayed_
    key_ = (id(data), posun)
    if key_ not in _PORADI:
        if len(_PORADI) > 40:                   # pořadí jsou velká, v paměti držíme jen posledních pár
            _PORADI.clear()
        rng = np.random.default_rng([SEED, posun])
        _PORADI[key_] = (rng.permutation(data.churn), rng.permutation(data.stayed_))
    return _PORADI[key_]


def training_sample(data, n, posun=0):
    """Indexy vnořeného stratifikovaného trénovacího vzorku velikosti n.

    Vzorky se stejným `posun` se vnořují: vzorek 2 000 obsahuje celý vzorek 1 000 a přidá dalších 1 000
    zákazníků, jako když analytik přidává data. Různé hodnoty `posun` jsou nezávislá opakování pokusu:
    každé má vlastní náhodné pořadí zákazníků, takže se vzorky překrývají jen náhodou.
    """
    churn_count = round(n * data.podil)
    churn, stayed_ = _customer_order(data, posun)
    return np.concatenate([churn[:churn_count], stayed_[:n - churn_count]])


def sample_matrix(data, idx):
    return data.encoder_(data.df.iloc[idx]), data.y[idx]


MODELS = {
    "logistická regrese": lambda **k: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **k)),
    "rozhodovací strom": lambda **k: DecisionTreeClassifier(min_samples_leaf=20, random_state=SEED, **k),
    "random forest": lambda **k: RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1,
                                                        random_state=SEED, **k),
    # early_stopping=True: bez něj scikit-learn zapne zastavení učení až nad 10 000 zákazníků a křivka by tam měla schod
    "gradient boosting": lambda **k: HistGradientBoostingClassifier(early_stopping=True, random_state=SEED, **k),
    "neuronová síť": lambda vrstvy=(32, 32), **k: make_pipeline(
        StandardScaler(), MLPClassifier(hidden_layer_sizes=vrstvy, early_stopping=True, max_iter=200,
                                        random_state=SEED, **k)),
}


def make_model(nazev, hloubka=None):
    """Model z MODELY s danou hloubkou stromu (u logistické regrese se hloubka ignoruje)."""
    if nazev == "logistická regrese":
        return MODELS[nazev]()
    if nazev == "neuronová síť":
        vrstvy, neurons = (int(x) for x in str(hloubka or "2 × 32").split("×"))
        return MODELS[nazev](vrstvy=(neurons,) * vrstvy)
    return MODELS[nazev](max_depth=hloubka)


def _number_from_text(text):
    """Text z políčka úkolu na číslo: „0,8“, „86 820“ i „86820“; prázdné nebo nečíselné = None.
    Uzná i číslo zkopírované z výstupu buňky, například „np.float64(-2.9967)“, „−3,00“ nebo „95,1 %“.
    Když je v textu víc čísel (třeba celá n-tice), vrátí None, protože není jasné, které platí."""
    original = str(text).strip().replace("\u00a0", " ").replace("\u2212", "-")
    try:
        return float(original.replace(" ", "").replace(",", "."))
    except ValueError:
        pass
    # v původním textu s mezerami, aby se „(1, 2)“ nespojilo do jednoho čísla 1,2
    numbers = re.findall(r"-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?", re.sub(r"(?:float|int)(?:16|32|64)\(", "(", original))
    if len(numbers) != 1:
        return None
    return float(numbers[0].replace(",", "."))


def _number_pattern(decimal_places):
    """Šedý vzor v prázdném políčku: na kolik desetinných míst číslo zadat („x,xxx“, „celé číslo“)."""
    if decimal_places is None:
        return "číslo"
    return "celé číslo" if decimal_places == 0 else "x," + "x" * decimal_places


def _decimal_count(text):
    """Kolik desetinných míst má číslo napsané v políčku („41,1“ → 1, „86 820“ → 0); None, když to nejde určit."""
    if text is None:
        return None
    original = str(text).strip().replace("\u00a0", "").replace(" ", "").replace("\u2212", "-")
    numbers = re.findall(r"-?\d+(?:[.,](\d+))?(?:[eE][-+]?\d+)?", original)
    if len(numbers) != 1 or re.search(r"[eE][-+]?\d", original):
        return None
    return len(numbers[0])


def _places_word(n):
    return {1: "jedno desetinné místo", 2: "dvě desetinná místa", 3: "tři desetinná místa",
            4: "čtyři desetinná místa"}.get(n, f"{n} desetinných míst")


def _precision_message(value_, text, correct, decimal_places, percents=False):
    """Pobídka, když student zadá správné číslo jen s menším počtem desetinných míst, než úloha chce
    (zaokrouhlené i useknuté). Vrátí text pobídky, nebo None. U políček v procentech uzná i podíl."""
    if value_ is None or correct is None or not decimal_places:
        return None
    k = _decimal_count(text)
    if not k:    # celé číslo (k = 0) bývá jiná chyba, ne málo desetinných míst
        return None
    kandidati = [(float(correct), decimal_places)]
    if percents:
        kandidati.append((float(correct) / 100, decimal_places + 2))
    for j, (cil, d) in enumerate(kandidati):
        if k >= d:
            continue
        if abs(value_ - cil) < 10 ** -(d + 3):      # číslo je přesné i s menším počtem míst (např. 0,5)
            return None
        half = 0.5 * 10 ** -d     # správná odpověď bývá sama zaokrouhlená, skutečné číslo leží v cil ± pul
        options_ = [round(x, k) for x in (cil - half, cil, cil + half)]
        options_ += [math.floor(abs(x) * 10 ** k + 1e-9) / 10 ** k * (1 if x >= 0 else -1)
                     for x in (cil - half, cil, cil + half)]
        if any(abs(value_ - m) < 10 ** -(k + 3) for m in options_):
            if percents:
                return (f"Číslo sedí, jen ho zadejte přesněji, v procentech na {_places_word(decimal_places)}, "
                        f"nebo jako podíl na {_places_word(decimal_places + 2)}.")
            return f"Číslo sedí, jen ho zadejte přesněji, na {_places_word(d)}."
    return None


MICHANI_SUL = "1"   # semínko míchání možností; jiný text = jiné pořadí ve všech úlohách s výběrem


class Task:
    """Úkol pro studenta s tlačítkem „Zkontrolovat“.

    kind:
      - "number": číselná odpověď; `tolerance` = správně, `near` = blízko (absolutní rozdíl,
        nebo relativní, když `relative=True`),
      - "choice": výběr jedné možnosti z `options`; `near` = seznam možností, které jsou „blízko“,
      - "choices": několik rozbalovacích seznamů (`options` = {popisek: možnosti}); odpověď je
        n-tice v pořadí popisků, „blízko“ = aspoň jedna položka správně.
    Po dvou nesprávných pokusech se ukáže řešení. Nápověda je k dispozici kdykoli.
    """

    def __init__(self, kind, answer, options=None, tolerance=0.0, near=None, relative=False,
                 hint="", solution="", unit="", label="vaše odpověď:", shuffle_seed=None, reveal=None, decimals=None):
        self.kind, self.answer, self.options = kind, answer, options
        self.decimals = decimals   # na kolik desetinných míst se číslo zadává (vzor v políčku), None = „číslo“
        self.reveal = reveal     # funkce vracející HTML (tabulka, graf SVG), které se po vyřešení úlohy ukáže pod ní
        self.shuffle_seed = shuffle_seed   # vlastní semínko míchání možností pro tento úkol (jinak MICHANI_SUL)
        self.tolerance, self.near, self.relative = tolerance, near, relative
        self.hint, self.solution, self.unit, self.label = hint, solution, unit, label
        self.wrong = 0

    def _evaluate(self, value):
        if callable(self.answer):            # odpověď závisí na stavu pomůcky (např. parametry kampaně)
            self.answer = self.answer()
        if self.kind == "number":
            if value is None:
                return "chybí"
            self._zprava = _precision_message(value, getattr(self, "_text", None), self.answer, self.decimals) or ""
            if self._zprava:
                return "blízko"
            d = abs(value - self.answer) / (abs(self.answer) if self.relative and self.answer else 1)
            if d <= self.tolerance:
                return "správně"
            return "blízko" if self.near is not None and d <= self.near else "špatně"
        if self.kind == "choice":
            if value == self.answer:
                return "správně"
            return "blízko" if self.near and value in self.near else "špatně"
        if self.kind == "set":
            correct, chosen_values = set(self.answer), set(value)
            if chosen_values == correct:
                return "správně"
            if not chosen_values:
                return "chybí"
            overlap = len(correct & chosen_values) / len(correct | chosen_values)
            return "blízko" if overlap >= 0.5 else "špatně"
        agreement = sum(v == a for v, a in zip(value, self.answer))
        return "správně" if agreement == len(self.answer) else "blízko" if agreement else "špatně"

    def _message(self, verdict):
        if verdict == "blízko" and getattr(self, "_zprava", "") and type(self)._evaluate is Task._evaluate:
            # pobídka na přesnost: nepočítá se jako nesprávný pokus
            return f"<b style='color:#b7791f'>Skoro.</b><div style='margin-top:4px'>{self._zprava}</div>"
        colours = {"správně": "#1b7f4c", "blízko": "#b7791f", "špatně": "#c0392b", "chybí": "#c0392b"}
        texts = {"správně": "Správně.", "blízko": "Jste blízko, ještě to upřesněte.",
                 "špatně": "Zatím ne, zkuste to znovu.", "chybí": "Nejdřív zadejte nebo zvolte odpověď."}
        html = f"<b style='color:{colours[verdict]}'>{texts[verdict]}</b>"
        if verdict == "správně" and self.solution:
            html += f"<div style='margin-top:4px'>{self.solution}</div>"
        elif verdict in ("blízko", "špatně"):
            self.wrong += 1
            if self.wrong >= 2 and self.solution:
                html += f"<div style='margin-top:4px'><b>Řešení:</b> {self.solution}</div>"
        return html

    def _shuffled(self, salt=None):
        """Možnosti v zamíchaném pořadí, aby správná odpověď nebyla vždy nahoře.

        Pořadí je pevné (semínko z textu možností), takže je po každém spuštění stejné."""
        import random
        import zlib
        options_ = list(self.options)
        salt = salt or self.shuffle_seed or MICHANI_SUL
        seed_ = zlib.crc32(("|".join(map(str, options_)) + salt).encode("utf-8"))
        random.Random(seed_).shuffle(options_)
        return options_

    def show(self):
        import ipywidgets as w
        if self.kind == "number":
            input_ = w.Text(value="", placeholder=_number_pattern(self.decimals), description=self.label,
                           style={"description_width": "initial"},
                           layout=w.Layout(width=f"{max(260, 130 + 8 * len(str(self.label)))}px"))  # dlouhý popisek nezúží políčko
            def read_value():   # přijme i desetinnou čárku a mezery mezi tisíci
                self._text = input_.value
                return _number_from_text(input_.value)
            widgets = [input_] + ([w.HTML(self.unit)] if self.unit else [])
        elif self.kind == "choice":
            input_ = w.RadioButtons(options=self._shuffled(), value=None, layout=w.Layout(width="auto"))
            read_value = lambda: input_.value
            widgets = [input_]
        elif self.kind == "set":
            input_boxes = [w.Checkbox(value=False, description=str(m), indent=False, layout=w.Layout(width="auto"))
                       for m in self.options]
            read_value = lambda: {p.description for p in input_boxes if p.value}
            widgets = [w.VBox(input_boxes)]
        else:
            # popisky v jednom sloupci, seznamy ve druhém: všechny stejně široké a zarovnané pod sebou
            width_ = max(len(str(m)) for options_ in self.options.values() for m in options_) + 6
            lists = [w.Dropdown(options=options_, value=None, layout=w.Layout(width=f"{width_}ch"))
                       for options_ in self.options.values()]
            captions = [w.HTML(caption) for caption in self.options]
            read_value = lambda: tuple(s.value for s in lists)
            widgets = [w.GridBox([widget for pair_list in zip(captions, lists) for widget in pair_list],
                               layout=w.Layout(grid_template_columns="max-content max-content",
                                               grid_gap="6px 12px", align_items="center"))]
        button = w.Button(description="Zkontrolovat", button_style="primary")
        hint_text = w.Button(description="Nápověda")
        output = w.HTML("")
        revealed = w.HTML("")   # po vyřešení úlohy sem jednou přijde HTML z `reveal` (widget Output ve VS Code
                                # vykresluje výstup dvakrát, proto HTML)

        original = self.answer

        def with_error(actions):
            """VS Code chyby z tlačítek nezobrazuje, vypíšeme je proto přímo pod úkol."""
            def wrapper_box(*args):
                try:
                    actions(*args)
                except Exception as chyba:
                    import traceback
                    output.value = (f"<pre style='color:#c0392b;white-space:pre-wrap'>Chyba v úkolu: "
                                    f"{type(chyba).__name__}: {chyba}\n\n{traceback.format_exc()}</pre>")
            return wrapper_box

        @with_error
        def verify(_=None):
            self.answer = original
            verdict_ = self._evaluate(read_value())
            output.value = self._message(verdict_)
            if self.reveal and not revealed.value and (verdict_ == "správně" or self.wrong >= 2):
                revealed.value = self.reveal()

        @with_error
        def show_hint(_=None):
            output.value = f"<i>Nápověda: {self.hint}</i>"

        button.on_click(verify)
        hint_text.on_click(show_hint)
        buttons = [button] + ([hint_text] if self.hint else [])
        display(w.VBox([w.HBox(widgets), w.HBox(buttons), output, revealed]))


def check_precomputes(notebook):
    """Porovná otisky předpočtů (data, sada atributů, semínko, verze scikit-learn) se současným stavem
    a při nesouladu ukáže nahoře v notebooku velké červené upozornění. Nic nepřepočítává."""
    import sklearn
    from IPython.display import HTML, display

    problems, version = [], []
    header_html = pd.read_csv(DATA_PATH, nrows=0).columns
    pocet_radku = _data_counts()[0]
    vsechny_atributy = set(header_html) - {"msno", TARGET}
    vybrane = load_selected_features()["atributy"] if SELECTED_FEATURES_FILE.exists() else None

    def verify(file_, popis, script, atributy=None):
        if not file_.exists():
            problems.append(f"Chybí soubor <code>{file_.relative_to(PROJECT_DIR)}</code> ({popis}). Vytvoří ho {script}.")
            return
        meta = json.loads(file_.read_text(encoding="utf-8")).get("meta", {})
        otisk = meta.get("otisk") or {}
        differences = []
        if otisk.get("pocet_radku") not in (None, pocet_radku):
            differences.append(f"jiná data ({fmt_number(otisk['pocet_radku'])} zákazníků místo {fmt_number(pocet_radku)})")
        if otisk.get("seed") not in (None, SEED):
            differences.append(f"jiné semínko SEED ({otisk['seed']} místo {SEED})")
        if atributy is not None and "atributy" in otisk:
            old_values = otisk["atributy"]
            if (set(old_values) != set(atributy)) if isinstance(atributy, set) else (list(old_values) != list(atributy)):
                differences.append("jiná sada atributů")
        if differences:
            problems.append(f"<code>{file_.relative_to(PROJECT_DIR)}</code> ({popis}) vznikl z jiného stavu: "
                            f"{', '.join(differences)}. Aby čísla seděla, spusťte znovu {script}.")
        sk = meta.get("scikit_learn")
        if sk and sk != sklearn.__version__ and sk not in version:
            version.append(sk)

    precomputes_nb3 = "skript <code>bash scripts/spust_predpocty.sh --znovu</code> (běží několik hodin)"
    if notebook == 2:
        verify(RESULTS_DIR / "precompute_combinations.json", "pomůcka výběru atributů",
                   "skript <code>python scripts/precompute_combinations.py --znovu</code>", vsechny_atributy)
    if notebook in (3, 4):
        if vybrane is None:
            problems.append("Chybí soubor <code>results/selected_features.json</code> se sadou atributů. "
                            "Vytvoří ho poslední buňka notebooku 2.")
        verify(RESULTS_DIR / "precompute_learning_curves.json", "learning curves a volba kombinací",
                   precomputes_nb3, vybrane)
    if notebook in (3, 4):
        problems += _learning_curves_settings_problems(pocet_radku, precomputes_nb3)
    if notebook == 3:
        for nazev in ("reference_learning_curves", "method_runs", "sandbox_runs"):
            verify(RESULTS_DIR / "sample_size" / f"{nazev}.json", "odhad velikosti vzorku", precomputes_nb3, vybrane)
    if notebook == 4 and not MODEL_SETTINGS_FILE.exists():
        problems.append("Chybí soubor <code>results/model_settings.json</code> s nastavením modelů. "
                        "Vytvoří ho poslední buňka notebooku 3.")

    _show_text_changes(notebook, kroky=not problems)   # pořadí přepočtů ukáže jen jedno z upozornění
    if not problems and not version:
        return
    body = "".join(f"<li>{p}</li>" for p in problems)
    if version:
        body += (f"<li>Předpočty vznikly se scikit-learn {', '.join(version)}, vy máte {sklearn.__version__}. "
                 "Živé buňky vám proto mohou dát trochu jiná čísla, než ukazují pomůcky a text.</li>")
    poradi = _fix_steps_html() if problems else ""
    count_ = len(problems) + (1 if version else 0)
    display(HTML(_collapsible_warning(
        f"Pozor: předpočty nesedí se současným stavem ({_count_text(count_, 'problém', 'problémy', 'problémů')})",
        "<p style='margin:6px 0 0'>Notebook poběží, ale pomůcky, úlohy a čísla v textu se mohou lišit od výsledků, "
        f"které vám dají živé buňky.</p><ul style='margin:6px 0 0'>{body}</ul>{poradi}",
        border="#c0392b", background="#fdecea", color="#7b241c")))


def _fix_steps_html():
    """Co dělat, když stav nesedí: pořadí přepočtů a návrat k původní verzi (společné pro obě upozornění)."""
    return ("<p style='margin:8px 0 0'>Po změně dat spusťte všechno znovu v tomto pořadí.</p>"
            "<ol style='margin:4px 0 0'>"
            "<li>předpočet notebooku 2: <code>python scripts/precompute_combinations.py --znovu</code></li>"
            "<li>notebook 2 (uloží sadu atributů)</li>"
            "<li>předpočty notebooku 3: <code>bash scripts/spust_predpocty.sh --znovu</code> (běží několik hodin)</li>"
            "<li>notebook 3 (uloží nastavení modelů)</li>"
            "<li>notebook 4</li></ol>"
            "<p style='margin:4px 0 0'>Po změně sady atributů začněte bodem 3, po změně ekonomiky kampaně nebo "
            "pravidla výběru bodem 4. Původní verzi projektu vrátíte tak, že si ho znovu stáhnete z gitu, nebo "
            "v gitu vrátíte změněné soubory (například <code>git restore results/</code>).</p>")


def _count_text(n, one_, two_to_four, five_plus):
    """Počet s českým tvarem slova: 1 změna, 2 změny, 5 změn."""
    return f"{n} {one_ if n == 1 else two_to_four if 2 <= n <= 4 else five_plus}"


def _collapsible_warning(heading, content, border, background, color):
    """Upozornění jako jeden řádek, který se kliknutím rozbalí (HTML <details>, funguje v JupyterLabu
    i ve VS Code bez JavaScriptu)."""
    return (f"<details style='border:1px solid {border};border-left:5px solid {border};background:{background};"
            f"color:{color};padding:5px 12px;border-radius:4px;margin:4px 0'>"
            f"<summary style='cursor:pointer;font-weight:bold'>{heading}. Podrobnosti zobrazíte kliknutím.</summary>"
            f"{content}</details>")


def _learning_curves_settings_problems(pocet_radku, script):
    """Porovná nastavení, se kterým vznikl předpočet learning curves (velikosti vzorků, hloubky, počet
    opakování, ekonomika kampaně), se současnými konstantami v helpers_03.py a helpers_common.py."""
    file_ = RESULTS_DIR / "precompute_learning_curves.json"
    if not file_.exists():
        return []
    try:
        import helpers_03 as nb3
    except Exception:
        return []
    otisk = json.loads(file_.read_text(encoding="utf-8")).get("meta", {}).get("otisk") or {}
    max_n = pocet_radku - TEST_SIZE - VALIDATION_SIZE
    now_ = {"velikosti": [n for n in nb3.PRECOMPUTE_SIZES if n <= max_n],
           "hloubky": {m: [nb3.complexity_label(m, h) for h in hs] for m, hs in nb3.COMPLEXITY_OPTIONS.items()},
           "opakovani": nb3.PRECOMPUTE_REPEATS,
           "kampan": [OFFER_COST, CUSTOMER_VALUE, CAMPAIGN_SUCCESS]}
    descriptions = {"velikosti": "velikosti vzorků (PRECOMPUTE_SIZES)", "hloubky": "hloubky stromů (COMPLEXITY_OPTIONS)",
              "opakovani": "počet opakování (PRECOMPUTE_REPEATS)",
              "kampan": "ekonomika kampaně (OFFER_COST, CUSTOMER_VALUE, CAMPAIGN_SUCCESS)"}
    different = [descriptions[k] for k in now_ if k in otisk and otisk[k] != now_[k]]
    if not different:
        return []
    return [f"<code>results/precompute_learning_curves.json</code> vznikl s jiným nastavením skriptu, než je teď "
            f"v pomocných souborech: {', '.join(different)}. Aby čísla seděla, spusťte znovu {script}."]


_DATA_MD5 = {}


def _data_md5(path_=None):
    """MD5 obsahu CSV s daty. U komprimované kopie .xz se počítá z rozbaleného obsahu, takže vyjde stejně
    jako u původního CSV. Výsledek si pamatujeme, dokud se soubor nezmění (rozbalení trvá pár sekund)."""
    import hashlib
    import lzma
    path_ = Path(path_ or DATA_PATH)
    info = path_.stat()
    key_ = (str(path_), info.st_size, info.st_mtime_ns)
    if key_ not in _DATA_MD5:
        h = hashlib.md5()
        open_ = lzma.open if path_.suffix == ".xz" else open
        with open_(path_, "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        _DATA_MD5[key_] = h.hexdigest()
    return _DATA_MD5[key_]


_DATA_COUNTS = {}


def _data_counts():
    """(počet zákazníků, počet odchodů) v datech; pamatujeme si je, dokud se soubor nezmění."""
    info = Path(DATA_PATH).stat()
    key_ = (str(DATA_PATH), info.st_size, info.st_mtime_ns)
    if key_ not in _DATA_COUNTS:
        y = pd.read_csv(DATA_PATH, usecols=[TARGET])[TARGET]
        _DATA_COUNTS[key_] = (int(len(y)), int(y.sum()))
    return _DATA_COUNTS[key_]


def current_state():
    """Současný stav projektu, na kterém závisí čísla napsaná v textu notebooků: data, rozdělení dat,
    sada atributů, verze scikit-learn, ekonomika kampaně, předpočet learning curves, pravidlo výběru
    kombinací, kombinace, které z něj vycházejí, a uložené nastavení modelů."""
    import hashlib
    import sklearn
    zakazniku, churns = _data_counts()
    state_ = {"data": {"zákazníků": zakazniku, "odchodů": churns, "md5": _data_md5()},
            "rozdělení": {"SEED": SEED, "TEST_SIZE": TEST_SIZE, "VALIDATION_SIZE": VALIDATION_SIZE},
            "atributy": load_selected_features()["atributy"] if SELECTED_FEATURES_FILE.exists() else None,
            "scikit-learn": sklearn.__version__,
            "kampaň": {"OFFER_COST": OFFER_COST, "CUSTOMER_VALUE": CUSTOMER_VALUE,
                       "CAMPAIGN_SUCCESS": CAMPAIGN_SUCCESS},
            "learning curves": None, "pravidlo výběru": None, "výběr kombinací": None,
            "model_settings.json": None}
    file_ = RESULTS_DIR / "precompute_learning_curves.json"
    if file_.exists():
        content = file_.read_bytes()
        state_["learning curves"] = {"md5": hashlib.md5(content).hexdigest(),
                                   "vytvořeno": json.loads(content).get("meta", {}).get("vytvoreno")}
    try:
        import helpers_03 as nb3
        state_["pravidlo výběru"] = {"OPTIMUM_SHARE": nb3.OPTIMUM_SHARE, "TIME_TOLERANCE": nb3.TIME_TOLERANCE}
        if file_.exists():
            solution_ = nb3.optimal_settings(nb3.load_learning_curves(file_), nb3.OPTIMUM_SHARE)
            state_["výběr kombinací"] = {m: {"velikost": int(r["velikost vzorku"]), "hloubka": str(r["hloubka"])}
                                       for m, r in solution_.iterrows()}
    except Exception:   # bez helpers_03 (třeba chybí knihovna) tuto část vynecháme
        pass
    if MODEL_SETTINGS_FILE.exists():
        state_["model_settings.json"] = json.loads(MODEL_SETTINGS_FILE.read_text(encoding="utf-8"))
    state_["předpočty"] = {}
    for nazev in TRACKED_PRECOMPUTES:
        path_ = RESULTS_DIR / nazev
        if path_.exists():
            content = path_.read_bytes()
            try:
                vytvoreno = json.loads(content).get("meta", {}).get("vytvoreno")
            except Exception:
                vytvoreno = None
            state_["předpočty"][nazev] = {"md5": hashlib.md5(content).hexdigest(), "vytvořeno": vytvoreno}
        else:
            state_["předpočty"][nazev] = None
    return state_


def save_text_reference(path_=TEXT_REFERENCE_FILE):
    """Uloží současný stav projektu jako stav, se kterým sedí čísla v textu notebooků.

    Spusťte ji (v kterémkoli notebooku nebo v Pythonu z hlavní složky) až poté, co po změně dat, atributů,
    předpočtů nebo nastavení zkontrolujete a opravíte čísla v textu. Oranžové upozornění nahoře
    v notebookách pak zmizí."""
    from datetime import datetime
    state_ = current_state()
    state_["uloženo"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    Path(path_).write_text(json.dumps(state_, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Stav projektu uložen do {Path(path_).relative_to(PROJECT_DIR)} ({state_['uloženo']}).")


def _settings_text(v):
    if not isinstance(v, dict):
        return "chybí"
    hloubka = v.get("hloubka")
    velikost = f"{fmt_number(int(v.get('velikost', 0)))} zákazníků"
    if hloubka in ("–", "-"):
        return velikost
    if isinstance(hloubka, str) and "×" in hloubka:
        return f"{velikost}, síť {hloubka}"
    return f"{velikost}, hloubka {'bez omezení' if hloubka in (None, 'None', 'bez omezení') else hloubka}"


def _text_changes():
    """Rozdíly mezi uloženým stavem (results/text_reference.json) a současným stavem.
    Vrací [(popis změny, notebooky, jejichž text může přestat sedět)]."""
    if not TEXT_REFERENCE_FILE.exists():
        return [("Chybí soubor <code>results/text_reference.json</code> se stavem projektu, se kterým sedí čísla "
                 "v textu. Vytvoří ho funkce <code>save_text_reference()</code>.", (1, 2, 3, 4))], None
    ref = json.loads(TEXT_REFERENCE_FILE.read_text(encoding="utf-8"))
    now_ = current_state()
    changes_ = []

    a, b = ref.get("data") or {}, now_["data"]
    if a.get("md5") != b["md5"]:
        if (a.get("zákazníků"), a.get("odchodů")) != (b["zákazníků"], b["odchodů"]):
            detail = (f"{fmt_number(a.get('zákazníků', 0))} → {fmt_number(b['zákazníků'])} zákazníků, "
                      f"{fmt_number(a.get('odchodů', 0))} → {fmt_number(b['odchodů'])} odchodů")
        else:
            detail = "počet zákazníků i odchodů zůstal stejný, změnil se obsah"
        changes_.append((f"Změnila se data v souboru <code>{DATA_PATH.relative_to(PROJECT_DIR)}</code> ({detail}).",
                      (1, 2, 3, 4)))
    for k, nb in (("SEED", (1, 2, 3, 4)), ("TEST_SIZE", (2, 3, 4)), ("VALIDATION_SIZE", (2, 3, 4))):
        old_values, new_ = (ref.get("rozdělení") or {}).get(k), now_["rozdělení"][k]
        if old_values != new_:
            changes_.append((f"Změnila se konstanta <code>{k}</code> v helpers_common.py ({old_values} → {new_}).", nb))
    if ref.get("atributy") != now_["atributy"]:
        old_values, new_ = ref.get("atributy") or [], now_["atributy"] or []
        added = [x for x in new_ if x not in old_values]
        removed = [x for x in old_values if x not in new_]
        detail = "; ".join(filter(None, [f"přibylo {', '.join(added)}" if added else "",
                                         f"ubylo {', '.join(removed)}" if removed else ""])) or "jiné pořadí"
        changes_.append((f"Změnila se sada atributů z notebooku 2 (<code>results/selected_features.json</code>: "
                      f"{detail}).", (2, 3, 4)))
    if ref.get("scikit-learn") != now_["scikit-learn"]:
        changes_.append((f"Máte jinou verzi scikit-learn ({ref.get('scikit-learn')} → {now_['scikit-learn']}). "
                      f"Modely mohou dát trochu jiná čísla.", (2, 3, 4)))
    if (ref.get("kampaň") or {}) != now_["kampaň"]:
        old_ = ref.get("kampaň") or {}
        popis = {"OFFER_COST": "cena nabídky", "CUSTOMER_VALUE": "hodnota udrženého zákazníka",
                 "CAMPAIGN_SUCCESS": "úspěšnost nabídky (%)"}
        detail = ", ".join(f"{popis[k]} {old_.get(k)} → {v}" for k, v in now_["kampaň"].items() if old_.get(k) != v)
        threshold_ = ""
        if all(k in old_ for k in popis):
            threshold_z = lambda k: k["OFFER_COST"] / (k["CAMPAIGN_SUCCESS"] / 100 * k["CUSTOMER_VALUE"])
            threshold_ = f", práh kampaně {_c(threshold_z(old_), 2)} → {_c(threshold_z(now_['kampaň']), 2)}"
        changes_.append((f"Změnila se ekonomika kampaně v helpers_common.py ({detail}{threshold_}).", (3, 4)))
    if ref.get("learning curves") != now_["learning curves"]:
        old_one, new_one = ref.get("learning curves") or {}, now_["learning curves"] or {}
        changes_.append((f"Předpočet learning curves (<code>results/precompute_learning_curves.json</code>) je jiný "
                      f"(vytvořen {old_one.get('vytvořeno', '?')} → {new_one.get('vytvořeno', 'chybí')}).", (3, 4)))
    if now_["pravidlo výběru"] is not None and ref.get("pravidlo výběru") != now_["pravidlo výběru"]:
        old_values = ref.get("pravidlo výběru") or {}
        casti = []
        for k, popis in (("OPTIMUM_SHARE", "potřebný podíl nejlepšího PR-AUC"),
                         ("TIME_TOLERANCE", "tolerance času")):
            if old_values.get(k) != now_["pravidlo výběru"][k]:
                casti.append(f"{popis} {fmt_percent(old_values[k], 0) if k in old_values else '?'} → "
                             f"{fmt_percent(now_['pravidlo výběru'][k], 0)}")
        changes_.append((f"Změnilo se pravidlo výběru kombinací v helpers_03.py ({', '.join(casti)}).", (3, 4)))
    if now_["výběr kombinací"] is not None and ref.get("výběr kombinací") != now_["výběr kombinací"]:
        old_one = ref.get("výběr kombinací") or {}
        different = [f"{m}: {_settings_text(old_one.get(m))} → {_settings_text(v)}"
                for m, v in now_["výběr kombinací"].items() if old_one.get(m) != v]
        changes_.append(("Výběr kombinací v notebooku 3 teď dává jiné nastavení (" + "; ".join(different or ["jiné modely"])
                      + "). Notebook 3 ho uloží do <code>results/model_settings.json</code>.", (3, 4)))
    for nazev, (popis, nb) in TRACKED_PRECOMPUTES.items():
        old_one, new_one = (ref.get("předpočty") or {}).get(nazev), now_["předpočty"][nazev]
        if old_one == new_one:
            continue
        if new_one is None:
            detail = "soubor chybí"
        elif old_one is None:
            detail = "soubor přibyl"
        elif old_one.get("vytvořeno") != new_one.get("vytvořeno"):
            detail = f"vytvořen {old_one.get('vytvořeno')} → {new_one.get('vytvořeno')}"
        else:
            detail = "obsah se změnil"
        changes_.append((f"Změnil se {popis} (<code>results/{nazev}</code>, {detail}).", nb))
    old_values, new_ = ref.get("model_settings.json"), now_["model_settings.json"]
    if new_ is None:
        changes_.append(("Chybí soubor <code>results/model_settings.json</code>. Vytvoří ho poslední buňka "
                      "notebooku 3.", (4,)))
    elif not all(isinstance(new_.get("gradient boosting"), dict) and k in new_["gradient boosting"]
                 for k in ("velikost", "hloubka")):
        changes_.append(("V souboru <code>results/model_settings.json</code> chybí klíč <code>gradient boosting</code> "
                      "s položkami <code>velikost</code> a <code>hloubka</code>, které notebook 4 načítá.", (4,)))
    elif old_values != new_:
        different = [f"{m}: {_settings_text((old_values or {}).get(m))} → {_settings_text(v)}"
                for m, v in new_.items() if (old_values or {}).get(m) != v]
        changes_.append(("Změnilo se uložené nastavení modelů v <code>results/model_settings.json</code> ("
                      + "; ".join(different or ["jiné modely"]) + ").", (4,)))
    return changes_, ref.get("uloženo")


def _show_text_changes(notebook, kroky=True):
    """Oranžové upozornění nahoře v notebooku, když se od kontroly čísel v textu změnilo něco,
    na čem čísla závisí. Ukáže se ve všech notebookách, u každé změny je napsané, kterých se týká."""
    from IPython.display import HTML, display
    try:
        vysledek = _text_changes()
    except Exception as chyba:   # kontrola nesmí notebook zastavit
        vysledek = ([(f"Stav projektu se nepodařilo porovnat ({type(chyba).__name__}: {chyba}).", (notebook,))],
                    None)
    changes_, saved = vysledek
    if not changes_:
        return

    def notebooks(nb):
        texts = [f"<b>{n} (tento)</b>" if n == notebook else str(n) for n in nb]
        return ("notebooku " if len(nb) == 1 else "notebooků ") + (", ".join(texts[:-1]) + " a " + texts[-1]
                                                                   if len(texts) > 1 else texts[0])

    body = "".join(f"<li>{text} Týká se {notebooks(nb)}.</li>" for text, nb in changes_)
    all_values = sorted({n for _, nb in changes_ for n in nb})
    nb4 = (" V notebooku 4 se navíc může změnit vysvětlovaný model, a s ním výběr ukázkových zákazníků "
           "a pointy některých úloh.") if 4 in all_values else ""
    when = f" ({saved})" if saved else ""
    intro = (f"Od poslední kontroly čísel v textu notebooků{when} se změnilo, na čem čísla závisí." if saved else
            "Není uložený stav projektu, se kterým byla čísla v textu notebooků zkontrolovaná.")
    display(HTML(_collapsible_warning(
        f"Pozor: čísla v textu nemusí sedět ({_count_text(len(changes_), 'změna', 'změny', 'změn')})",
        f"<p style='margin:6px 0 0'>{intro}</p><ul style='margin:6px 0 0'>{body}</ul><p style='margin:6px 0 0'>Výstupy "
        f"buněk, pomůcky a úlohy se přepočítají samy. Nesedět mohou čísla napsaná v textových buňkách.{nb4} Až čísla "
        "v textu zkontrolujete a opravíte, uložte nový stav příkazem <code>save_text_reference()</code> "
        "a upozornění zmizí.</p>" + (_fix_steps_html() if kroky else ""),
        border="#d68910", background="#fef5e7", color="#7e5109")))


def code_block(text):
    """Kód v nápovědě nebo řešení úlohy jako barevné okno (zvýraznění syntaxe knihovnou pygments,
    kterou instaluje Jupyter; bez ní stejné okno bez barev)."""
    import html
    try:
        from pygments import highlight
        from pygments.formatters import HtmlFormatter
        from pygments.lexers import PythonLexer
        content = highlight(text, PythonLexer(), HtmlFormatter(noclasses=True, style="monokai", nowrap=True))
    except ImportError:
        content = html.escape(text)
    # tlačítko Kopírovat v pravém horním rohu: zkopíruje kód do schránky (navigator.clipboard, a kde ho
    # prostředí nepovolí, záložní document.execCommand); kód pro schránku je ve skrytém textarea
    copy_js = ("(function(b){var t=b.parentNode.querySelector('textarea').value;"
               "function ok(){b.textContent='Zkopírováno';setTimeout(function(){b.textContent='Kopírovat';},1500);}"
               "function zaloha(){var a=document.createElement('textarea');a.value=t;a.style.position='fixed';"
               "a.style.opacity='0';document.body.appendChild(a);a.focus();a.select();"
               "try{document.execCommand('copy');ok();}catch(e){b.textContent='Označte kód myší';}"
               "document.body.removeChild(a);}"
               "if(navigator.clipboard&&window.isSecureContext){navigator.clipboard.writeText(t).then(ok,zaloha);}"
               "else{zaloha();}})(this)")
    button = ("<button type='button' onclick=\"" + copy_js + "\" style='position:absolute;top:6px;right:6px;"
                "font-size:11px;padding:2px 8px;border:1px solid #75715e;border-radius:4px;background:#3e3d32;"
                "color:#f8f8f2;cursor:pointer'>Kopírovat</button>")
    return ("<div style='position:relative'>" + button
            + f"<textarea style='display:none'>{html.escape(text)}</textarea>"
            + "<pre style='background:#272822;color:#f8f8f2;padding:10px 12px;padding-right:90px;border-radius:6px;"
              "font-style:normal;font-size:12px;line-height:1.45;overflow-x:auto;white-space:pre;user-select:text'>"
            + content + "</pre></div>")


def task_churn_count(df):
    count_ = int(df[TARGET].sum())
    classes_ = df[TARGET].astype(int).map(CLASS_NAMES)
    counts_, shares_ = classes_.value_counts(), classes_.value_counts(normalize=True)

    def table_and_chart():
        tabulka = pd.DataFrame({"počet zákazníků": counts_.map(fmt_number), "podíl (%)": (100 * shares_).map(lambda v: f"{v:.2f}".replace(".", ","))})
        remained = len(df) - count_
        text = (f"<p style='margin-top:10px'>Odešlo <b>{fmt_number(count_)}</b> zákazníků, tedy "
                f"<b>{fmt_percent(count_ / len(df), 2)}</b>, a zůstalo {fmt_number(remained)} "
                f"({fmt_percent(remained / len(df), 2)}). Na jednoho odcházejícího připadá zhruba "
                f"{round(remained / count_)} zákazníků, kteří zůstali.</p>")
        return tabulka.to_html(border=0) + svg_class_distribution(counts_, shares_) + text

    return Task("number", count_, tolerance=0, near=0.02, relative=True, unit="zákazníků", label="odešlo:",
                hint="Spočítejte, kolikrát má sloupec <code>is_churn</code> hodnotu 1, například takto."
                     + code_block('df["is_churn"].value_counts()'),
                solution="<code>df[\"is_churn\"].value_counts()</code> spočítá, kolikrát se každá hodnota ve sloupci "
                         "vyskytuje. Stejný počet odcházejících dá <code>df[\"is_churn\"].sum()</code>, protože součet "
                         "sloupce s hodnotami 0 a 1 je počet jedniček. S parametrem <code>normalize=True</code> vrátí "
                         "<code>value_counts()</code> podíly místo počtů. Tabulka a graf níže ukazují obojí, hodnoty 0 a 1 "
                         "jsou v nich přeložené slovníkem <code>CLASS_NAMES</code>.",
                reveal=table_and_chart).show()


def task_most_missing(df):
    podil = df.isna().mean().sort_values(ascending=False)
    answer_ = podil.index[0]
    options_ = list(podil.index[:4]) + ["auto_renew", "monthly_price"]
    return Task("choice", answer_, options=options_,
                hint="Seřaďte přehled atributů podle sloupce „chybějící (%)“ od největšího podílu."
                     + code_block('overview.sort_values("chybějící (%)", ascending=False).head()'),
                solution=f"<code>overview.sort_values(\"chybějící (%)\", ascending=False).head()</code> ukáže, že "
                         f"nejvíc chybí <b>{answer_}</b> ({fmt_percent(podil.iloc[0], 1)}). Věk mnoho zákazníků při "
                         f"registraci nevyplnilo. Následují atributy poslechu, například <code>{podil.index[1]}</code> "
                         f"({fmt_percent(podil.iloc[1], 1)}).").show()


def _num(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


class MultiTask(Task):
    """Úkol s několika odpověďmi (políčka nebo rozbalovací seznamy). Tlačítko je jedno, ale každá
    odpověď se hodnotí zvlášť.

    `field_feedback` = pro každou odpověď seznam (hodnota, vysvětlení) typických chyb. U čísel může
        být hodnota i interval (od, do). Typická chyba dostane vysvětlení a nepočítá se jako nesprávný pokus.
    `parts` = pro každou odpověď vysvětlení správného výsledku; ukáže se po správné odpovědi
        i v řešení po dvou nesprávných pokusech. `solution` je společný závěr pod nimi.

    Zpráva: nahoře „Správně.“, „Skoro.“ (jen typické chyby) nebo „Zatím ne, zkuste to znovu.“,
    pod tím odrážka pro každou odpověď: „správně.“, nebo rovnou vysvětlení typické chyby.
    Odpověď úplně vedle se v odrážkách nevypíše."""

    def __init__(self, kind, answer, labels, field_feedback=None, parts=None, **kw):
        super().__init__(kind, answer, options=labels, **kw)
        self.labels = [str(l).rstrip(":") for l in labels]
        self.field_feedback = field_feedback or [[] for _ in self.labels]
        self.parts = parts or ["" for _ in self.labels]
        self._states = []

    def _is_correct(self, i, v):
        raise NotImplementedError

    def _agreement(self, v, h):
        return v == h

    def _evaluate(self, value):
        if callable(self.answer):
            self.answer = self.answer()
        if any(v is None for v in value):
            return "chybí"
        self._states = []
        texts = getattr(self, "_texty", None) or [None] * len(value)
        decimal_places = self.decimals if isinstance(self.decimals, (list, tuple)) else [None] * len(value)
        percents = getattr(self, "percent_fields", ())
        for i, v in enumerate(value):
            if self.kind == "numbers" and isinstance(self.answer, (list, tuple)):
                presnost = _precision_message(v, texts[i], self.answer[i], decimal_places[i], i in percents)
                if presnost:
                    self._states.append(("skoro", presnost))
                    continue
            if self._is_correct(i, v):
                self._states.append(("ok", ""))
                continue
            message_ = next((z for h, z in self.field_feedback[i] if self._agreement(v, h)), None)
            self._states.append(("skoro", message_) if message_ else ("vedle", ""))
        kinds = {d for d, _ in self._states}
        if kinds == {"ok"}:
            return "správně"
        return "špatně" if "vedle" in kinds else "pobídka"

    def _bullets(self, show_parts, mark_correct):
        items_ = []
        for i, caption in enumerate(self.labels):
            if show_parts:
                badge = "<span style='color:#1b7f4c'>správně.</span> " if mark_correct else ""
                items_.append(f"<li><b>{caption}:</b> {badge}{self.parts[i]}</li>")
                continue
            kind_, message_ = self._states[i]
            if kind_ == "ok":
                items_.append(f"<li><b>{caption}:</b> <span style='color:#1b7f4c'>správně.</span></li>")
            elif kind_ == "skoro":
                items_.append(f"<li><b>{caption}:</b> {message_}</li>")
        return f"<ul style='margin:4px 0'>{''.join(items_)}</ul>" if items_ else ""

    def _message(self, verdict):
        conclusion = f"<div style='margin-top:4px'>{self.solution}</div>" if self.solution else ""
        if verdict == "chybí":
            return "<b style='color:#c0392b'>Nejdřív vyplňte nebo zvolte všechny odpovědi.</b>"
        if verdict == "správně":
            return "<b style='color:#1b7f4c'>Správně.</b>" + self._bullets(True, True) + conclusion
        if verdict == "pobídka":
            return "<b style='color:#b7791f'>Skoro.</b>" + self._bullets(False, False)
        self.wrong += 1
        if self.wrong >= 2:
            return "<b style='color:#c0392b'>Řešení:</b>" + self._bullets(True, False) + conclusion
        return "<b style='color:#c0392b'>Zatím ne, zkuste to znovu.</b>" + self._bullets(False, False)

    def _inputs(self, w):
        raise NotImplementedError

    def show(self):
        import ipywidgets as w
        fields, read_value = self._inputs(w)
        captions = [w.HTML(f"{p}:") for p in self.labels]
        grid_lines = w.GridBox([x for pair_list in zip(captions, fields) for x in pair_list],
                           layout=w.Layout(grid_template_columns="max-content max-content",
                                           grid_gap="6px 12px", align_items="center"))
        button = w.Button(description="Zkontrolovat", button_style="primary")
        hint_text = w.Button(description="Nápověda")
        output = w.HTML("")
        revealed = w.HTML("")   # po správné odpovědi sem jednou přijde HTML z `reveal`
        self._revealed = revealed   # úloha ho může doplnit později (např. když se tabulka počítá na pozadí)
        original = self.answer

        def verify(_=None):
            try:
                self.answer = original
                verdict_ = self._evaluate(read_value())
                output.value = self._message(verdict_)
                if self.reveal and verdict_ == "správně" and not revealed.value:
                    revealed.value = self.reveal()
            except Exception as chyba:
                import traceback
                output.value = (f"<pre style='color:#c0392b;white-space:pre-wrap'>Chyba v úkolu: "
                                f"{type(chyba).__name__}: {chyba}\n\n{traceback.format_exc()}</pre>")

        def show_hint(_=None):
            output.value = f"<i>Nápověda: {self.hint}</i>"

        button.on_click(verify)
        hint_text.on_click(show_hint)
        question_ = [w.HTML(f"<b>{self.question}</b>")] if getattr(self, "question", "") else []
        display(w.VBox(question_ + [grid_lines, w.HBox([button] + ([hint_text] if self.hint else [])), output, revealed]))


class NumbersTask(MultiTask):
    """Několik číselných políček; `answer` = n-tice čísel, `labels` = popisky políček.
    `tolerance` = povolená odchylka od správné hodnoty, `feedback_tol` = jak blízko typické chybě
    (zadané číslem) musí odpověď být."""

    def __init__(self, answer, labels, tolerance=0.0, feedback_tol=0.5, **kw):
        super().__init__("numbers", answer, labels, tolerance=tolerance, **kw)
        self.feedback_tol = feedback_tol

    def _is_correct(self, i, v):
        return abs(v - self.answer[i]) <= self.tolerance

    def _agreement(self, v, h):
        if isinstance(h, tuple):
            return h[0] < v <= h[1]
        return abs(v - h) < self.feedback_tol

    def _inputs(self, w):
        decimal_places = self.decimals or [None] * len(self.labels)
        fields = [w.Text(value="", placeholder=_number_pattern(d), layout=w.Layout(width="14ch")) for d in decimal_places]
        def read_value():
            self._texty = [p.value for p in fields]
            return tuple(_number_from_text(t) for t in self._texty)
        return fields, read_value


class ChoicesTask(MultiTask):
    """Několik rozbalovacích seznamů; `options` = {popisek: možnosti}, `answer` = n-tice správných možností.
    `feedback` = seznam (pořadí seznamu, možnost, vysvětlení) typických omylů."""

    def __init__(self, answer, options, feedback=None, **kw):
        labels = list(options)
        field_feedback = [[] for _ in labels]
        for i, option, message_ in feedback or []:
            field_feedback[i].append((option, message_))
        super().__init__("choices", answer, labels, field_feedback=field_feedback, **kw)
        self.options_ = [list(m) for m in options.values()]

    def _is_correct(self, i, v):
        return v == self.answer[i]

    def _inputs(self, w):
        width_ = max(len(str(m)) for options_ in self.options_ for m in options_) + 6
        fields = [w.Dropdown(options=m, value=None, layout=w.Layout(width=f"{width_}ch")) for m in self.options_]
        return fields, lambda: tuple(s.value for s in fields)


class GuidedTask(Task):
    """Číselný úkol, který na typické chyby odpoví vlastní zprávou.
    `ranges` = seznam (od, do, verdikt, zpráva): odpověď v intervalu (od, do] dostane daný verdikt a zprávu."""

    def __init__(self, ranges, **kw):
        super().__init__("number", None, **kw)
        self.ranges = ranges
        self._zprava = ""

    def _correct_value(self):
        """Střed prvního intervalu „správně“ (intervaly vznikají jako odpověď ± tolerance)."""
        return next(((od + do) / 2 for od, do, verdict_, _ in self.ranges if verdict_ == "správně"), None)

    def _evaluate(self, value):
        if value is None:
            return "chybí"
        presnost = _precision_message(value, getattr(self, "_text", None), self._correct_value(), self.decimals)
        if presnost:
            self._zprava = presnost
            return "blízko"
        for od, do, verdict_, message_ in self.ranges:
            if od < value <= do:
                self._zprava = message_
                return verdict_
        self._zprava = ""
        return "špatně"

    def _message(self, verdict):
        if verdict == "blízko" and self._zprava:   # typická chyba: pobídka, nepočítá se jako nesprávný pokus
            return f"<b style='color:#b7791f'>Skoro.</b><div style='margin-top:4px'>{self._zprava}</div>"
        html = super()._message(verdict)
        return html + (f"<div style='margin-top:4px'>{self._zprava}</div>" if self._zprava else "")


def _exact(x):
    return (x - 0.5, x + 0.5)


class ChoiceTask(Task):
    """Výběr jedné možnosti; `feedback` = {možnost: pobídka} pro typické omyly, pobídka se nepočítá jako nesprávný pokus."""

    def __init__(self, answer, options, feedback=None, **kw):
        super().__init__("choice", answer, options=options, **kw)
        self.feedback = feedback or {}
        self._volba = None

    def _evaluate(self, value):
        self._volba = value
        return "pobídka" if value in self.feedback else super()._evaluate(value)

    def _message(self, verdict):
        if verdict == "pobídka":
            return f"<b style='color:#b7791f'>Skoro.</b><div style='margin-top:4px'>{self.feedback[self._volba]}</div>"
        return super()._message(verdict)
