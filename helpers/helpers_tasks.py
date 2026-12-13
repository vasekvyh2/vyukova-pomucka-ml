"""Společné třídy úloh pro verzi 2 notebooků 1 až 3 (stejné jako v notebooku 4).

- _Code*: úloha, ke které student píše kód. Po dvou nesprávných pokusech dostane hotový kód, ne odpověď.
- _Method*: úloha na výpočet nebo úvahu. Po dvou nesprávných pokusech dostane postup (`method`), ne odpověď.
  Stejná pobídka zadaná podruhé se počítá jako nesprávný pokus.
- _SwapHintMixin: pozná správné číslo v jiném políčku.
"""
from helpers_common import ChoiceTask, ChoicesTask, GuidedTask, NumbersTask, fmt_percent

OK, NEAR, BAD = "#1b7f4c", "#b7791f", "#c0392b"


def _pattern(decimal_places):
    from helpers_common import _number_pattern
    return _number_pattern(decimal_places)


def _pre(text):
    from helpers_common import code_block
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


