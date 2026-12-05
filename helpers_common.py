"""Společné pomocné funkce všech notebooků výukové pomůcky (dataset KKBox churn).

Konstanty projektu (cesty, cílová proměnná, semínko), popisy atributů, formátování čísel, příprava dat
a vzorků zákazníků, modely a obecné úlohy pro studenty (Task, NumbersTask, GuidedTask, ChoiceTask).
Funkce jen pro jeden notebook jsou v helpers_02.py, helpers_03.py a helpers_04.py; postupy, které si
student může zkopírovat a použít, jsou v ml_toolkit.py.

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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import HTML, display
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

__all__ = [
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
    "Encoder",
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
PROJECT_DIR = Path(__file__).parent  # hlavní složka: notebooky a soubory helpers_*.py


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


def fmt_percent(podil, desetin=1):
    """Podíl (0–1) jako procenta s desetinnou čárkou, např. 8,9 %."""
    return f"{100 * podil:.{desetin}f} %".replace(".", ",")


def example_value(sloupec):
    """První nechybějící hodnota ve sloupci."""
    hodnoty = sloupec.dropna()
    return hodnoty.iloc[0] if len(hodnoty) > 0 else None


def plot_class_distribution(pocty, podily):
    """Vodorovný sloupcový graf počtu a podílu zákazníků v obou třídách."""
    fig = go.Figure(go.Bar(
        x=100 * podily.to_numpy(),
        y=podily.index,
        orientation="h",
        marker_color=[CLASS_COLORS[t] for t in podily.index],
        text=[f"{fmt_number(pocty[t])} zákazníků ({fmt_percent(podily[t], desetin=2)})" for t in podily.index],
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


TEST_SIZE = 100_000          # testovací vzorek pro závěrečné vyhodnocení modelů (kapitola 3)


MIN_CATEGORY_SHARE = 0.01        # vzácnější kategorie se nerozkládají do vlastního sloupce


def _c(x, des=3):
    """Číslo s desetinnou čárkou (bez znaménka u nuly, např. „0,000“ místo „−0,000“)."""
    if abs(x) < 0.5 * 10 ** -des:
        x = 0.0
    return f"{x:.{des}f}".replace(".", ",").replace("-", "−")


THRESHOLD = 0.5   # rozhodovací práh: zákazník s pravděpodobností odchodu ≥ 0,5 je označen jako churn


SELECTED_FEATURES_FILE = RESULTS_DIR / "selected_features.json"


def load_selected_features(cesta=SELECTED_FEATURES_FILE):
    """Načte sadu atributů uloženou v notebooku 2."""
    return json.loads(Path(cesta).read_text(encoding="utf-8"))


VALIDATION_SIZE = 100_000   # validační vzorek: podle něj volíme velikost vzorku a nastavení (notebook 3)


MODEL_SETTINGS_FILE = RESULTS_DIR / "model_settings.json"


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
        self.ciselne = [a for a in atributy if a not in CATEGORICAL_FEATURES]
        self.kategorie = {}
        for k in self.kategoricke:
            podily = df[k].value_counts(normalize=True)
            self.kategorie[k] = list(podily[podily >= MIN_CATEGORY_SHARE].index)
        self.sloupce = self.ciselne + [f"{k}={h}" for k in self.kategoricke for h in self.kategorie[k]]
        self.mapa = {s: (s.split("=")[0] if "=" in s else s) for s in self.sloupce}

    def __call__(self, radky):
        X = radky[self.ciselne].fillna(0).astype("float32")
        for k in self.kategoricke:
            for h in self.kategorie[k]:
                X[f"{k}={h}"] = (radky[k] == h).astype("float32")
        return X.reset_index(drop=True)


def prepare_data(df, atributy):
    """Testovací a validační vzorek (po 100 000 zákazníků, stratifikované) a „zásobník“ pro trénování.

    Trénovací vzorky se berou ze zásobníku jako **vnořené a stratifikované**: menší vzorek
    je vždy začátkem většího a podíl churnu je v každém vzorku stejný jako v celém datasetu.
    """
    y = df[TARGET].astype(int).to_numpy()
    idx = np.arange(len(df))
    zasobnik, idx_te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    zasobnik, idx_va = train_test_split(zasobnik, test_size=VALIDATION_SIZE, stratify=y[zasobnik],
                                        random_state=SEED)
    rng = np.random.RandomState(SEED)
    zasobnik = rng.permutation(zasobnik)
    kod = Encoder(df, atributy)
    data = SimpleNamespace(
        df=df, y=y, kod=kod, atributy=list(atributy),
        churn=zasobnik[y[zasobnik] == 1], zustal=zasobnik[y[zasobnik] == 0], podil=y.mean(),
        idx_va=idx_va, idx_te=idx_te,
        X_va=kod(df.iloc[idx_va]), y_va=y[idx_va], X_te=kod(df.iloc[idx_te]), y_te=y[idx_te],
    )
    data.max_velikost = len(zasobnik)
    print(f"Testovací vzorek: {fmt_number(len(idx_te))}, validační vzorek: {fmt_number(len(idx_va))} zákazníků. "
          f"Pro trénování zbývá {fmt_number(len(zasobnik))} zákazníků.")
    print(f"{len(atributy)} atributů → {len(kod.sloupce)} sloupců po one-hot kódování.")
    return data


_PORADI = {}                                     # náhodná pořadí zákazníků pro jednotlivá opakování


def _poradi_zakazniku(data, posun):
    """Pořadí zákazníků pro jedno opakování. Posun 0 je základní náhodné pořadí zásobníku,
    každý další posun má vlastní nezávislé náhodné pořadí (vlastní semínko)."""
    if posun == 0:
        return data.churn, data.zustal
    klic = (id(data), posun)
    if klic not in _PORADI:
        if len(_PORADI) > 40:                   # pořadí jsou velká, v paměti držíme jen posledních pár
            _PORADI.clear()
        rng = np.random.default_rng([SEED, posun])
        _PORADI[klic] = (rng.permutation(data.churn), rng.permutation(data.zustal))
    return _PORADI[klic]


def training_sample(data, n, posun=0):
    """Indexy vnořeného stratifikovaného trénovacího vzorku velikosti n.

    Vzorky se stejným `posun` se vnořují: vzorek 2 000 obsahuje celý vzorek 1 000 a přidá dalších 1 000
    zákazníků, jako když analytik přidává data. Různé hodnoty `posun` jsou nezávislá opakování pokusu:
    každé má vlastní náhodné pořadí zákazníků, takže se vzorky překrývají jen náhodou.
    """
    pocet_churn = round(n * data.podil)
    churn, zustal = _poradi_zakazniku(data, posun)
    return np.concatenate([churn[:pocet_churn], zustal[:n - pocet_churn]])


def sample_matrix(data, idx):
    return data.kod(data.df.iloc[idx]), data.y[idx]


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
        vrstvy, neurony = (int(x) for x in str(hloubka or "2 × 32").split("×"))
        return MODELS[nazev](vrstvy=(neurony,) * vrstvy)
    return MODELS[nazev](max_depth=hloubka)


def _cislo_z_textu(text):
    """Text z políčka úkolu na číslo: „0,8“, „86 820“ i „86820“; prázdné nebo nečíselné = None."""
    text = str(text).strip().replace("\u00a0", "").replace(" ", "").replace(",", ".")
    try:
        return float(text)
    except ValueError:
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
                 hint="", solution="", unit="", label="vaše odpověď:", michani=None):
        self.kind, self.answer, self.options = kind, answer, options
        self.michani = michani   # vlastní semínko míchání možností pro tento úkol (jinak MICHANI_SUL)
        self.tolerance, self.near, self.relative = tolerance, near, relative
        self.hint, self.solution, self.unit, self.label = hint, solution, unit, label
        self.wrong = 0

    def _evaluate(self, value):
        if callable(self.answer):            # odpověď závisí na stavu pomůcky (např. parametry kampaně)
            self.answer = self.answer()
        if self.kind == "number":
            if value is None:
                return "chybí"
            d = abs(value - self.answer) / (abs(self.answer) if self.relative and self.answer else 1)
            if d <= self.tolerance:
                return "správně"
            return "blízko" if self.near is not None and d <= self.near else "špatně"
        if self.kind == "choice":
            if value == self.answer:
                return "správně"
            return "blízko" if self.near and value in self.near else "špatně"
        if self.kind == "set":
            spravne, zvolene = set(self.answer), set(value)
            if zvolene == spravne:
                return "správně"
            if not zvolene:
                return "chybí"
            prekryv = len(spravne & zvolene) / len(spravne | zvolene)
            return "blízko" if prekryv >= 0.5 else "špatně"
        shoda = sum(v == a for v, a in zip(value, self.answer))
        return "správně" if shoda == len(self.answer) else "blízko" if shoda else "špatně"

    def _message(self, verdict):
        barvy = {"správně": "#1b7f4c", "blízko": "#b7791f", "špatně": "#c0392b", "chybí": "#c0392b"}
        texty = {"správně": "Správně.", "blízko": "Jste blízko, ještě to upřesněte.",
                 "špatně": "Zatím ne, zkuste to znovu.", "chybí": "Nejdřív zadejte nebo zvolte odpověď."}
        html = f"<b style='color:{barvy[verdict]}'>{texty[verdict]}</b>"
        if verdict == "správně" and self.solution:
            html += f"<div style='margin-top:4px'>{self.solution}</div>"
        elif verdict in ("blízko", "špatně"):
            self.wrong += 1
            if self.wrong >= 2 and self.solution:
                html += f"<div style='margin-top:4px'><b>Řešení:</b> {self.solution}</div>"
        return html

    def _zamichane(self, sul=None):
        """Možnosti v zamíchaném pořadí, aby správná odpověď nebyla vždy nahoře.

        Pořadí je pevné (semínko z textu možností), takže je po každém spuštění stejné."""
        import random
        import zlib
        moznosti = list(self.options)
        sul = sul or self.michani or MICHANI_SUL
        semeno = zlib.crc32(("|".join(map(str, moznosti)) + sul).encode("utf-8"))
        random.Random(semeno).shuffle(moznosti)
        return moznosti

    def show(self):
        import ipywidgets as w
        if self.kind == "number":
            vstup = w.Text(value="", placeholder="číslo", description=self.label,
                           style={"description_width": "initial"}, layout=w.Layout(width="260px"))
            precti = lambda: _cislo_z_textu(vstup.value)   # přijme i desetinnou čárku a mezery mezi tisíci
            prvky = [vstup] + ([w.HTML(self.unit)] if self.unit else [])
        elif self.kind == "choice":
            vstup = w.RadioButtons(options=self._zamichane(), value=None, layout=w.Layout(width="auto"))
            precti = lambda: vstup.value
            prvky = [vstup]
        elif self.kind == "set":
            policka = [w.Checkbox(value=False, description=str(m), indent=False, layout=w.Layout(width="auto"))
                       for m in self.options]
            precti = lambda: {p.description for p in policka if p.value}
            prvky = [w.VBox(policka)]
        else:
            # popisky v jednom sloupci, seznamy ve druhém: všechny stejně široké a zarovnané pod sebou
            sirka = max(len(str(m)) for moznosti in self.options.values() for m in moznosti) + 6
            seznamy = [w.Dropdown(options=moznosti, value=None, layout=w.Layout(width=f"{sirka}ch"))
                       for moznosti in self.options.values()]
            popisky = [w.HTML(popisek) for popisek in self.options]
            precti = lambda: tuple(s.value for s in seznamy)
            prvky = [w.GridBox([prvek for dvojice in zip(popisky, seznamy) for prvek in dvojice],
                               layout=w.Layout(grid_template_columns="max-content max-content",
                                               grid_gap="6px 12px", align_items="center"))]
        tlacitko = w.Button(description="Zkontrolovat", button_style="primary")
        napoveda = w.Button(description="Nápověda")
        vystup = w.HTML("")

        puvodni = self.answer

        def s_chybou(akce):
            """VS Code chyby z tlačítek nezobrazuje, vypíšeme je proto přímo pod úkol."""
            def obal(*args):
                try:
                    akce(*args)
                except Exception as chyba:
                    import traceback
                    vystup.value = (f"<pre style='color:#c0392b;white-space:pre-wrap'>Chyba v úkolu: "
                                    f"{type(chyba).__name__}: {chyba}\n\n{traceback.format_exc()}</pre>")
            return obal

        @s_chybou
        def zkontroluj(_=None):
            self.answer = puvodni
            vystup.value = self._message(self._evaluate(precti()))

        @s_chybou
        def ukaz_napovedu(_=None):
            vystup.value = f"<i>Nápověda: {self.hint}</i>"

        tlacitko.on_click(zkontroluj)
        napoveda.on_click(ukaz_napovedu)
        tlacitka = [tlacitko] + ([napoveda] if self.hint else [])
        display(w.VBox([w.HBox(prvky), w.HBox(tlacitka), vystup]))


def task_churn_count(df):
    pocet = int(df[TARGET].sum())
    return Task("number", pocet, tolerance=0, near=0.02, relative=True, unit="zákazníků", label="odešlo:",
                hint="Sloupec is_churn má hodnoty 0 a 1, takže jeho součet je počet odcházejících.",
                solution=f"<code>df[\"is_churn\"].sum()</code> sečte jedničky ve sloupci, tedy odcházející zákazníky: "
                         f"<b>{fmt_number(pocet)}</b> zákazníků, {fmt_percent(pocet / len(df), 2)} všech. Stejný "
                         "trik funguje u každého sloupce s hodnotami 0 a 1: součet je počet jedniček, průměr jejich "
                         "podíl.").show()


def task_most_missing(df):
    podil = df.isna().mean().sort_values(ascending=False)
    odpoved = podil.index[0]
    moznosti = list(podil.index[:4]) + ["auto_renew", "monthly_price"]
    return Task("choice", odpoved, options=moznosti,
                hint="Seřaďte sloupec „chybějící (%)“ v přehledu atributů: overview.sort_values(\"chybějící (%)\").",
                solution=f"<code>overview.sort_values(\"chybějící (%)\", ascending=False).head()</code> ukáže, že "
                         f"nejvíc chybí <b>{odpoved}</b> ({fmt_percent(podil.iloc[0], 1)}). Věk mnoho zákazníků při "
                         f"registraci nevyplnilo. Následují atributy poslechu, například <code>{podil.index[1]}</code> "
                         f"({fmt_percent(podil.iloc[1], 1)}).").show()


def _cislo(v, d=3):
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
        self._stavy = []

    def _spravne(self, i, v):
        raise NotImplementedError

    def _shoda(self, v, h):
        return v == h

    def _evaluate(self, value):
        if callable(self.answer):
            self.answer = self.answer()
        if any(v is None for v in value):
            return "chybí"
        self._stavy = []
        for i, v in enumerate(value):
            if self._spravne(i, v):
                self._stavy.append(("ok", ""))
                continue
            zprava = next((z for h, z in self.field_feedback[i] if self._shoda(v, h)), None)
            self._stavy.append(("skoro", zprava) if zprava else ("vedle", ""))
        druhy = {d for d, _ in self._stavy}
        if druhy == {"ok"}:
            return "správně"
        return "špatně" if "vedle" in druhy else "pobídka"

    def _odrazky(self, ukaz_casti, oznac_spravne):
        polozky = []
        for i, popisek in enumerate(self.labels):
            if ukaz_casti:
                znacka = "<span style='color:#1b7f4c'>správně.</span> " if oznac_spravne else ""
                polozky.append(f"<li><b>{popisek}:</b> {znacka}{self.parts[i]}</li>")
                continue
            druh, zprava = self._stavy[i]
            if druh == "ok":
                polozky.append(f"<li><b>{popisek}:</b> <span style='color:#1b7f4c'>správně.</span></li>")
            elif druh == "skoro":
                polozky.append(f"<li><b>{popisek}:</b> {zprava}</li>")
        return f"<ul style='margin:4px 0'>{''.join(polozky)}</ul>" if polozky else ""

    def _message(self, verdict):
        zaver = f"<div style='margin-top:4px'>{self.solution}</div>" if self.solution else ""
        if verdict == "chybí":
            return "<b style='color:#c0392b'>Nejdřív vyplňte nebo zvolte všechny odpovědi.</b>"
        if verdict == "správně":
            return "<b style='color:#1b7f4c'>Správně.</b>" + self._odrazky(True, True) + zaver
        if verdict == "pobídka":
            return "<b style='color:#b7791f'>Skoro.</b>" + self._odrazky(False, False)
        self.wrong += 1
        if self.wrong >= 2:
            return "<b style='color:#c0392b'>Řešení:</b>" + self._odrazky(True, False) + zaver
        return "<b style='color:#c0392b'>Zatím ne, zkuste to znovu.</b>" + self._odrazky(False, False)

    def _vstupy(self, w):
        raise NotImplementedError

    def show(self):
        import ipywidgets as w
        pole, precti = self._vstupy(w)
        popisky = [w.HTML(f"{p}:") for p in self.labels]
        mrizka = w.GridBox([x for dvojice in zip(popisky, pole) for x in dvojice],
                           layout=w.Layout(grid_template_columns="max-content max-content",
                                           grid_gap="6px 12px", align_items="center"))
        tlacitko = w.Button(description="Zkontrolovat", button_style="primary")
        napoveda = w.Button(description="Nápověda")
        vystup = w.HTML("")
        puvodni = self.answer

        def zkontroluj(_=None):
            try:
                self.answer = puvodni
                vystup.value = self._message(self._evaluate(precti()))
            except Exception as chyba:
                import traceback
                vystup.value = (f"<pre style='color:#c0392b;white-space:pre-wrap'>Chyba v úkolu: "
                                f"{type(chyba).__name__}: {chyba}\n\n{traceback.format_exc()}</pre>")

        def ukaz_napovedu(_=None):
            vystup.value = f"<i>Nápověda: {self.hint}</i>"

        tlacitko.on_click(zkontroluj)
        napoveda.on_click(ukaz_napovedu)
        display(w.VBox([mrizka, w.HBox([tlacitko] + ([napoveda] if self.hint else [])), vystup]))


class NumbersTask(MultiTask):
    """Několik číselných políček; `answer` = n-tice čísel, `labels` = popisky políček.
    `tolerance` = povolená odchylka od správné hodnoty, `feedback_tol` = jak blízko typické chybě
    (zadané číslem) musí odpověď být."""

    def __init__(self, answer, labels, tolerance=0.0, feedback_tol=0.5, **kw):
        super().__init__("numbers", answer, labels, tolerance=tolerance, **kw)
        self.feedback_tol = feedback_tol

    def _spravne(self, i, v):
        return abs(v - self.answer[i]) <= self.tolerance

    def _shoda(self, v, h):
        if isinstance(h, tuple):
            return h[0] < v <= h[1]
        return abs(v - h) < self.feedback_tol

    def _vstupy(self, w):
        pole = [w.Text(value="", placeholder="číslo", layout=w.Layout(width="14ch")) for _ in self.labels]
        return pole, lambda: tuple(_cislo_z_textu(p.value) for p in pole)


class ChoicesTask(MultiTask):
    """Několik rozbalovacích seznamů; `options` = {popisek: možnosti}, `answer` = n-tice správných možností.
    `feedback` = seznam (pořadí seznamu, možnost, vysvětlení) typických omylů."""

    def __init__(self, answer, options, feedback=None, **kw):
        labels = list(options)
        field_feedback = [[] for _ in labels]
        for i, moznost, zprava in feedback or []:
            field_feedback[i].append((moznost, zprava))
        super().__init__("choices", answer, labels, field_feedback=field_feedback, **kw)
        self.moznosti = [list(m) for m in options.values()]

    def _spravne(self, i, v):
        return v == self.answer[i]

    def _vstupy(self, w):
        sirka = max(len(str(m)) for moznosti in self.moznosti for m in moznosti) + 6
        pole = [w.Dropdown(options=m, value=None, layout=w.Layout(width=f"{sirka}ch")) for m in self.moznosti]
        return pole, lambda: tuple(s.value for s in pole)


class GuidedTask(Task):
    """Číselný úkol, který na typické chyby odpoví vlastní zprávou.
    `ranges` = seznam (od, do, verdikt, zpráva): odpověď v intervalu (od, do] dostane daný verdikt a zprávu."""

    def __init__(self, ranges, **kw):
        super().__init__("number", None, **kw)
        self.ranges = ranges
        self._zprava = ""

    def _evaluate(self, value):
        if value is None:
            return "chybí"
        for od, do, verdikt, zprava in self.ranges:
            if od < value <= do:
                self._zprava = zprava
                return verdikt
        self._zprava = ""
        return "špatně"

    def _message(self, verdict):
        if verdict == "blízko" and self._zprava:   # typická chyba: pobídka, nepočítá se jako nesprávný pokus
            return f"<b style='color:#b7791f'>Skoro.</b><div style='margin-top:4px'>{self._zprava}</div>"
        html = super()._message(verdict)
        return html + (f"<div style='margin-top:4px'>{self._zprava}</div>" if self._zprava else "")


def _presne(x):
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
