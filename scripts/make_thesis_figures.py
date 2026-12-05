"""Grafy pro text práce (kapitola 6): kalibrace modelů a Paretova hranice.

Notebook 3 tyto grafy nezobrazuje; text práce je vkládá ze složky thesis/figures.
Spuštění v hlavní složce (kde jsou soubory helpers_*.py), po dokončení předpočtu learning curves:

    python scripts/make_thesis_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # soubory helpers_*.py jsou v hlavní složce
import helpers_common as common
import helpers_03 as nb3


def main():
    df = pd.read_csv(common.DATA_PATH)
    data = common.prepare_data(df, common.load_selected_features()["atributy"])
    _, pravdepodobnosti = nb3.compare_imbalance_methods(data)
    print(nb3.plot_calibration(data.y_va, pravdepodobnosti).to_string())
    nb3.plot_pareto_front(nb3.load_learning_curves())


if __name__ == "__main__":
    main()
