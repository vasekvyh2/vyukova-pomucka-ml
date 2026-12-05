# Interaktivní výuková pomůcka pro strojové učení

Bakalářská práce, Vysoká škola ekonomická v Praze, Fakulta informatiky a statistiky.
Autor: Václav Vyhnálek. Vedoucí práce: Ing. Václav Zeman, Ph.D.

Pomůcka se skládá ze čtyř Jupyter notebooků, které na datech hudební služby KKBox provedou studenta úlohou předpovědi odchodu zákazníků (*churn*). Každý notebook vysvětluje pojmy na příkladech, ukazuje kód a obsahuje interaktivní pomůcky a úlohy s vyhodnocením.

| notebook | obsah |
|---|---|
| `01_dataset.ipynb` | představení dat: co je jeden řádek, atributy, rozložení tříd |
| `02_feature_selection.ipynb` | výběr atributů: korelace, Cramérovo V, VIF, filtrační, wrapper a embedded metody, výběr finální sady |
| `03_sampling.ipynb` | rozdělení dat, stratifikace, nevyvážené třídy, rozhodovací práh, metody odhadu velikosti vzorku (pravidlo událostí na atribut, learning curves, bisekce, progresivní vzorkování) |
| `04_explainability.ipynb` | vysvětlitelnost modelu metodou SHAP |

Notebooky je nejlepší procházet v pořadí 1 až 4. Notebook 2 ukládá vybranou sadu atributů do `results/selected_features.json` a notebook 3 nastavení modelů do `results/model_settings.json`. Oba soubory jsou už v repozitáři, takže jde otevřít kterýkoli notebook i samostatně.

Text práce je v souboru `prace.pdf` a notebooky na jeho kapitoly odkazují.

## Instalace

Potřebujete Python 3.10 nebo novější (notebooky vznikly v Pythonu 3.12). Postup je stejný na Windows, macOS i Linuxu, liší se jen aktivace virtuálního prostředí. Všechny příkazy spouštějte v hlavní složce repozitáře.

```bash
python -m venv .venv
```

Aktivace prostředí:

- **macOS a Linux:** `source .venv/bin/activate`
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **Windows (příkazový řádek):** `.venv\Scripts\activate.bat`

Pak nainstalujte knihovny:

```bash
pip install -r requirements.txt
```

Na macOS a Linuxu může být místo `python` potřeba psát `python3`.

## Spuštění

- **JupyterLab:** příkaz `jupyter lab` otevře prohlížeč, v něm otevřete notebook.
- **VS Code:** nainstalujte rozšíření *Python* a *Jupyter*, otevřete notebook a vpravo nahoře zvolte kernel z prostředí `.venv`.

Notebook spouštějte shora dolů (v JupyterLabu *Run → Run All Cells*). Interaktivní pomůcky potřebují knihovnu `ipywidgets`, která je v `requirements.txt`.

## Data

Data pocházejí ze soutěže *WSDM: KKBox's Churn Prediction Challenge* na Kaggle. Jsou agregovaná na jeden řádek za zákazníka (969 903 zákazníků, 29 sloupců), postup agregace popisuje příloha textu práce. Repozitář je soukromý a data nejsou určená k dalšímu šíření.

Soubor CSV má přes 100 MB, a proto je v repozitáři jen komprimovaná kopie `data/KKBOX_data.csv.xz` (77 MB). Notebooky ji načtou samy, `pd.read_csv()` ji rozbalí. Načtení je asi o tři sekundy pomalejší. Kdo chce, může si soubor rozbalit jednou předem (funguje na všech systémech):

```bash
python -c "import lzma, shutil; shutil.copyfileobj(lzma.open('data/KKBOX_data.csv.xz'), open('data/KKBOX_data.csv', 'wb'))"
```

Když `data/KKBOX_data.csv` existuje, notebooky použijí ten.

## Předpočty

Některé výpočty trvají desítky minut až hodiny, a proto proběhly předem a notebooky načítají jejich výsledky ze složky `results/`. Znovu je spouštět není potřeba. Kdybyste změnili data nebo sadu atributů, spusťte v hlavní složce:

| skript | pro co | výstup |
|---|---|---|
| `python scripts/precompute_combinations.py` | notebook 2, kapitola 2.7 | `results/precompute_combinations.json` |
| `python scripts/precompute_learning_curves.py` | notebook 3, kapitola 4.3 | `results/precompute_learning_curves.json` |
| `python scripts/precompute_sample_size_methods.py` | notebook 3, kapitoly 4.4 až 4.8 | `results/sample_size/*.json` |
| `python scripts/make_thesis_figures.py` | grafy pro text práce | `thesis/figures/*.pdf` |

Skripty po přerušení pokračují tam, kde skončily. Parametr `--zkouska` udělá rychlou zkoušku do jiného souboru. U `precompute_combinations.py` a `precompute_learning_curves.py` spustí parametr `--znovu` výpočet od začátku. Na macOS a Linuxu spustí oba předpočty notebooku 3 najednou `bash scripts/spust_predpocty.sh`. Časy trénování v předpočtech platí pro počítač, na kterém skript běžel. Na jiném počítači budou jiné, poměry mezi modely ale bývají podobné.

## Další soubory

- `helpers_common.py`, `helpers_02.py` až `helpers_04.py`: grafy, interaktivní pomůcky, úlohy a načítání předpočtů pro jednotlivé notebooky.
- `ml_toolkit.py`: samostatné funkce s probranými metodami (VIF po jednom, dopředná selekce, zpětná eliminace, RFE, pravidlo jedné směrodatné chyby, bisekce, progresivní vzorkování), které jde použít na vlastních datech. Popis najdete v docstringu každé funkce (`help(nazev_funkce)`).
- `extras/wrapper_all_models.ipynb`: doplněk k notebooku 2, wrapper metody se všemi modely.
- `thesis/`: poznámky k textu práce a grafy, které text práce vkládá.
