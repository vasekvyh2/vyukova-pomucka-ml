"""
Úlohy notebooku 1 (verze 2): představení datasetu.

Každá úloha nechá studenta něco spočítat nebo zjistit dřív, než text vysvětlí pojem.
Pojem (únik informace z budoucnosti, nevyvážené třídy, chybějící hodnota jako informace)
přichází až v řešení ve widgetu po správné odpovědi.
"""

import pandas as pd

from helpers_common import TARGET, CLASS_NAMES, fmt_number, fmt_percent, svg_class_distribution
from helpers_tasks import (
    _CodeNumbers,
    _MethodNumbersTask,
    _SwapHintMixin,
    _method,
    _pre,
)

__all__ = [
    "task_aggregate_customer",
    "task_churn_and_naive_model",
    "task_missing_means",
    "task_auto_renew_churn",
]


class _PercentFields:
    """Políčka v procentech uznají i desetinný tvar (41,1 i 0,411)."""

    percent_fields = ()
    tolerances = None

    def _is_correct(self, i, v):
        tol = self.tolerances[i] if self.tolerances else self.tolerance
        if abs(v - self.answer[i]) <= tol:
            return True
        return i in self.percent_fields and abs(100 * v - self.answer[i]) <= tol


# ---------------------------------------------------------------------------------------------------
# Kapitola 1: Původní data KKBox
# ---------------------------------------------------------------------------------------------------

def task_aggregate_customer():
    """Úloha 1.a: z vymyšlených záznamů jednoho zákazníka spočítat tři atributy jako agregace.
    Past: platba z 3. 3. 2017 je až po 28. 2. 2017 a do atributů nepatří."""
    method = _method(
        "berte jen záznamy do 28. 2. 2017. <code>monthly_price</code> je poslední platba přepočtená na 30 dní, "
        "tedy zaplaceno ÷ délka tarifu × 30. <code>num_of_canceled</code> je počet záznamů „zrušení“. "
        "<code>plan_changes</code> spočítáte tak, že projdete platby v pořadí podle data a počítáte, kolikrát "
        "má platba jinou délku tarifu než ta před ní. Zrušení předplatného do <code>plan_changes</code> "
        "nepatří, to je jen v <code>num_of_canceled</code>.")
    return _MethodNumbersTask(
        (129, 1, 1), ["monthly_price (NT$)", "num_of_canceled", "plan_changes"], tolerance=0.5,
        decimals=(0, 0, 0), method=method,
        field_feedback=[
            [(149, "To je platba z 3. 3. 2017. Zákazníci se ale rozhodují v březnu a atributy smí znát jen to, co "
                   "bylo do 28. 2. 2017."),
             (387, "To je zaplacená částka za 90 dní. <code>monthly_price</code> ji přepočítá na 30 dní."),
             (43, "Přepočítali jste na 10 dní. Měsíc má u nás 30 dní: zaplaceno ÷ 90 × 30."),
             (1161, "Násobili jste, místo abyste dělili. Za 90 dní zaplatil 387, kolik je to za 30 dní?")],
            [(0, "Záznam z 14. 9. 2016 je zrušení předplatného. Zákazník pak předplatné zase obnovil, zrušení se "
                 "ale počítá."),
             (5, "To je počet všech záznamů do 28. 2. 2017. Ptáme se jen na zrušení.")],
            [(2, "Buď jste započítali platbu z 3. 3. 2017, která je až po 28. 2. 2017, nebo jste za změnu "
                 "považovali zrušení předplatného. <code>plan_changes</code> porovnává jen délky tarifů "
                 "u plateb, zrušení se počítá zvlášť v <code>num_of_canceled</code>."),
             (0, "Podívejte se na délku tarifu u platby z 2. 1. 2017."),
             (3, "Délka tarifu se mění jen tehdy, když je jiná než u předchozí platby. Mezi stejně dlouhými tarify "
                 "žádná změna není.")],
        ],
        parts=["Poslední platba do 28. 2. 2017 je z 2. 1. 2017: 387 NT$ za 90 dní, tedy 387 ÷ 90 × 30 = "
               "<b>129 NT$</b> měsíčně.",
               "Zákazník předplatné zrušil jednou (<b>1</b>), 14. 9. 2016, a za tři týdny se vrátil.",
               "Tarify měly délku 30, 30, 30 a 90 dní, délka se změnila <b>jednou</b>. Zrušení z 14. 9. 2016 "
               "změnou tarifu není, zákazník se po něm vrátil ke stejnému 30dennímu tarifu."],
        hint="Pozor na datum. Zákazníci v datech se rozhodují v březnu 2017 a my chceme předpovědět, co udělají.",
        solution="Platba z 3. 3. 2017 do atributů nepatří. Model má předpovídat, co zákazník udělá v březnu, a "
                 "v okamžiku předpovědi tuhle platbu ještě nikdo nezná. Kdybychom ji započítali, model by "
                 "„viděl do budoucnosti“. Na historických datech by vypadal skvěle, ale v provozu by takovou "
                 "informaci nikdy nedostal. Tomu se říká <b>únik informace</b> (<i>data leakage</i>) a je to "
                 "jedna z nejčastějších chyb při přípravě dat. Proto všechny atributy v datasetu počítáme jen "
                 "ze záznamů do 28. 2. 2017. Stejně vznikly ze stovek řádků i ostatní atributy plateb a "
                 "poslechu. Ze stejného důvodu jsme z dat vyřadili i 1 057 zákazníků, kteří se zaregistrovali "
                 "až po 28. 2. 2017, protože o jejich chování před rozhodnutím nic nevíme.").show()


# ---------------------------------------------------------------------------------------------------
# Kapitola 3: Cílová proměnná
# ---------------------------------------------------------------------------------------------------

class _ChurnTask(_PercentFields, _CodeNumbers):
    percent_fields = (1,)
    tolerances = (0, 0.006)


def task_churn_and_naive_model(df):
    """Úloha 3.a: počet odcházejících a úspěšnost „modelu“, který o každém řekne, že zůstane."""
    churned = int(df[TARGET].sum())
    stayed = len(df) - churned
    accuracy = 100 * stayed / len(df)
    counts = df[TARGET].astype(int).map(CLASS_NAMES).value_counts()
    shares = df[TARGET].astype(int).map(CLASS_NAMES).value_counts(normalize=True)
    skeleton = '''churned = ___                # kolik zákazníků má is_churn = 1
share_stayed = ___           # jaký podíl zákazníků zůstal (is_churn = 0)
churned, 100 * share_stayed'''
    full = '''churned = df["is_churn"].sum()                  # kolik zákazníků má is_churn = 1
share_stayed = (df["is_churn"] == 0).mean()       # jaký podíl zákazníků zůstal (is_churn = 0)
churned, 100 * share_stayed'''

    def reveal():
        table = pd.DataFrame({"počet zákazníků": counts.map(fmt_number),
                              "podíl (%)": (100 * shares).map(lambda v: f"{v:.2f}".replace(".", ","))})
        return table.to_html(border=0) + svg_class_distribution(counts, shares)

    task = _ChurnTask(
        (churned, round(accuracy, 2)), ["odešlo zákazníků", "„nikdo neodejde“ má pravdu u (%)"],
        decimals=(0, 2), reveal=reveal,
        field_feedback=[
            [(stayed, "To jsou zákazníci, kteří zůstali (is_churn = 0). Ptáme se na ty, kteří odešli."),
             ((0.05, 0.15), "To je podíl odcházejících. Zadejte počet zákazníků.")],
            [(100 * churned / len(df), "To je podíl odcházejících. „Model“ má pravdu u každého, kdo zůstal."),
             (100, "„Model“ má pravdu jen u těch, kteří opravdu zůstali. U odcházejících se splete.")]],
        parts=[f"Odešlo <b>{fmt_number(churned)}</b> zákazníků, tedy {fmt_percent(churned / len(df), 2)}.",
               f"„Model“, který o každém řekne „zůstane“, má pravdu u <b>{fmt_percent(stayed / len(df), 2)}</b> "
               f"zákazníků, a přitom nenajde jediného, který odchází."],
        hint="Hodnota 1 ve sloupci <code>is_churn</code> znamená odchod, takže součet sloupce je počet "
             "odcházejících. Podíl zákazníků se splněnou podmínkou dá <code>(podmínka).mean()</code>. "
             "Zkopírujte kód do nové buňky pod úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
        solution="Odcházejících je jen necelá desetina. Když je jedna třída mnohem početnější než druhá, mluvíme "
                 "o <b>nevyvážených třídách</b>. Mají past, kterou jste právě spočítali: podíl správných "
                 "odpovědí (<b>accuracy</b>) vychází vysoko i u „modelu“, který je k ničemu, protože se nikdy "
                 "nesplete u většinové třídy. Stejně tak lékař, který každému řekne „jste zdravý“, má pravdu "
                 "u většiny pacientů, ale nenajde ani jednoho nemocného. Proto v dalších notebookách nehodnotíme "
                 "modely podle accuracy, ale metrikami, které se soustředí na odcházející zákazníky "
                 "(notebook 2, kapitola 2.5). Na nevyváženost tříd budeme myslet i při trénování: co s ní "
                 "dělat, vyzkoušíme v notebooku 3.")
    task.full_code = full
    return task.show()


# ---------------------------------------------------------------------------------------------------
# Kapitola 4: Přehled atributů
# ---------------------------------------------------------------------------------------------------

class _MissingTask(_PercentFields, _CodeNumbers):
    percent_fields = (1,)
    tolerances = (0.5, 0.006)


def task_missing_means(df):
    """Úloha 4.a: chybějící finished_share = zákazník v únoru neposlouchal; takoví zákazníci odcházejí méně."""
    missing = df["finished_share"].isna()
    listened_but_missing = int((missing & (df["no_listening"] == 0)).sum())
    share_missing = 100 * df.loc[missing, TARGET].mean()
    share_rest = 100 * df.loc[~missing, TARGET].mean()
    share_all = 100 * df[TARGET].mean()
    auto_missing = df.loc[missing, "auto_renew"].mean()
    auto_rest = df.loc[~missing, "auto_renew"].mean()
    skeleton = '''missing = df["finished_share"].isna()           # True u zákazníků bez hodnoty finished_share
listened = ___                                  # True u zákazníků, kteří v únoru poslouchali
print((missing & listened).sum())               # chybí hodnota, a přesto poslouchali
print(100 * df.loc[missing, "is_churn"].___)    # kolik procent zákazníků bez hodnoty odešlo'''
    full = '''missing = df["finished_share"].isna()           # True u zákazníků bez hodnoty finished_share
listened = df["no_listening"] == 0              # True u zákazníků, kteří v únoru poslouchali
print((missing & listened).sum())               # chybí hodnota, a přesto poslouchali
print(100 * df.loc[missing, "is_churn"].mean()) # kolik procent zákazníků bez hodnoty odešlo'''
    task = _MissingTask(
        (listened_but_missing, round(share_missing, 2)),
        ["kolik zákazníků bez finished_share v únoru poslouchalo", "kolik procent všech zákazníků bez finished_share odešlo"], decimals=(0, 2), feedback_tol=0.006,
        field_feedback=[
            [(int(missing.sum()), "To jsou všichni zákazníci s chybějící hodnotou. Ptáme se jen na ty z nich, "
                                  "kteří v únoru poslouchali (<code>no_listening</code> = 0).")],
            [*[(v, "To je podíl odchodů u zákazníků, kteří hodnotu mají. Ptáme se na ty, kterým chybí.")
               for v in (round(share_rest, 2), round(share_rest, 1))],
             *[(v, "To je podíl odchodů v celém datasetu. Ptáme se jen na zákazníky s chybějící hodnotou.")
               for v in (round(share_all, 2), round(share_all, 1))],
             (float(df.loc[missing, TARGET].sum()), "To je počet odcházejících. Převeďte ho na procenta."),
             (0, "Druhé políčko se ptá na všechny zákazníky s chybějící hodnotou <code>finished_share</code>, "
                 "ne jen na ty z prvního políčka. Kolik procent z nich odešlo?")]],
        parts=[f"Zákazníků s chybějícím <code>finished_share</code>, kteří přesto poslouchali, je <b>"
               f"{fmt_number(listened_but_missing)}</b>. Hodnota chybí přesně těm, kteří v únoru nepustili ani "
               f"jednu skladbu, a podíl dohraných skladeb se u nich spočítat nedá (dělilo by se nulou).",
               f"Ze zákazníků s chybějící hodnotou odešlo <b>{fmt_percent(share_missing / 100, 2)}</b>, méně než ze zákazníků, kteří "
               f"poslouchali ({fmt_percent(share_rest / 100, 2)})."],
        hint="Chybějící hodnoty najde metoda <code>isna()</code>, dvě podmínky spojíte operátorem "
             "<code>&amp;</code>. Podíl odchodů ve skupině je průměr sloupce <code>is_churn</code>. Zkopírujte "
             "kód do nové buňky pod úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
        solution=f"Chybějící hodnota tu tedy není chyba v datech, ale informace: zákazník neposlouchal. Proto "
                 f"chybí stejný podíl hodnot u všech podílů poslechu. A ještě jedno překvapení: zákazníci, kteří "
                 f"neposlouchali, odcházejí méně než ti, kteří poslouchali. Jedno z možných vysvětlení je "
                 f"v platbách: automatické prodlužování má zapnuté {fmt_percent(auto_missing, 1)} z nich, "
                 f"u posluchačů {fmt_percent(auto_rest, 1)}. Předplatné se jim tedy prodlouží samo, i když službu "
                 f"zrovna nepoužívají. Kdybychom chybějící hodnoty prostě smazali, přišli bychom o pětinu "
                 f"zákazníků i o tuhle informaci.")
    task.full_code = full
    return task.show()


# ---------------------------------------------------------------------------------------------------
# Kapitola 5: Několik různých zákazníků
# ---------------------------------------------------------------------------------------------------

class _AutoRenewTask(_SwapHintMixin, _PercentFields, _CodeNumbers):
    percent_fields = (0, 1)
    tolerances = (0.006, 0.006)


def task_auto_renew_churn(df):
    """Úloha 5.a: podíl odchodů podle auto_renew (41,15 % proti 4,48 %), na dvě desetinná místa."""
    g = df.groupby("auto_renew")[TARGET].agg(["count", "sum", "mean"])
    off, on = 100 * g.loc[0.0, "mean"], 100 * g.loc[1.0, "mean"]
    churned_off = float(g.loc[0.0, "sum"])
    skeleton = '''df.groupby(___)["is_churn"].___     # podíl odcházejících zvlášť pro auto_renew = 0 a 1'''
    full = '''df.groupby("auto_renew")["is_churn"].mean()     # podíl odcházejících zvlášť pro auto_renew = 0 a 1'''
    precision = "Skoro správně, jen výsledek zadejte na dvě desetinná místa."
    truncated = "Číslo jste useknuli, místo abyste ho zaokrouhlili. Zaokrouhlete na dvě desetinná místa."

    def precision_hints(value):
        """Pobídky na správné číslo zadané s menší přesností nebo useknuté, v procentech i jako podíl."""
        hints = []
        for v, text in ((round(value, 1), precision), (round(value), precision),
                        (int(value * 100) / 100, truncated)):
            if abs(v - round(value, 2)) > 0.004:
                hints += [(v, text), (v / 100, text)]
        return hints

    share_of_churned = 100 * g.loc[0.0, "sum"] / df[TARGET].sum()
    share_of_all = 100 * g.loc[0.0, "count"] / len(df)
    task = _AutoRenewTask(
        (round(off, 2), round(on, 2)), ["vypnuté prodlužování, odešlo (%)", "zapnuté prodlužování, odešlo (%)"],
        decimals=(2, 2), tolerance=0.006, feedback_tol=0.006,
        field_feedback=[
            precision_hints(off) + [
                (churned_off, "To je počet odcházejících. Převeďte ho na podíl ze zákazníků s vypnutým "
                              "prodlužováním."),
                *[(v, "To je podíl ze všech odcházejících. Ptáme se, kolik procent zákazníků s vypnutým "
                      "prodlužováním odešlo.") for v in (round(share_of_churned, 2), round(share_of_churned, 1))],
                *[(v, "To je podíl zákazníků s vypnutým prodlužováním ze všech zákazníků. Ptáme se, kolik "
                      "z nich odešlo.") for v in (round(share_of_all, 2), round(share_of_all, 1))]],
            precision_hints(on) + [
                (float(g.loc[1.0, "sum"]), "To je počet odcházejících. Převeďte ho na podíl."),
                *[(v, "To je podíl zákazníků s vypnutým prodlužováním, kteří zůstali. Ptáme se na zákazníky "
                      "se zapnutým prodlužováním.") for v in (round(100 - off, 2), round(100 - off, 1))]]],
        parts=[f"S vypnutým automatickým prodlužováním odešlo <b>{fmt_percent(off / 100, 2)}</b> zákazníků.",
               f"Se zapnutým jen <b>{fmt_percent(on / 100, 2)}</b>."],
        hint="Seskupte zákazníky podle <code>auto_renew</code> a v každé skupině spočítejte průměr sloupce "
             "<code>is_churn</code>. Průměr nul a jedniček je podíl jedniček. Zkopírujte kód do nové buňky pod "
             "úlohou, místo ___ doplňte, co chybí, a spusťte ho." + _pre(skeleton),
        solution=f"Zákazník s vypnutým prodlužováním odchází zhruba {off / on:.0f}× častěji. To, co jsme viděli "
                 f"u tří zákazníků, tedy platí i pro celých {fmt_number(len(df))}. Je to první silný signál "
                 f"pro model a uvidíme ho znovu: v notebooku 2 vyjde <code>auto_renew</code> mezi "
                 f"nejužitečnějšími atributy a v notebooku 4 bude nejčastějším důvodem vysokého rizika. Pozor "
                 f"ale na jedno: souvislost neříká, co je příčina. Zákazník, který se rozhodl odejít, si "
                 f"prodlužování nejspíš vypne sám. Zbylých {fmt_number(int(df['auto_renew'].isna().sum()))} "
                 f"zákazníků má <code>auto_renew</code> prázdné, protože od roku 2016 nic nezaplatili.")
    task.full_code = full
    return task.show()
