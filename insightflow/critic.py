"""Checks that statements say only what the calculations support.

Every calculated number is stored as an ``Atom``: its value, unit, metric, group,
time period and role (highest, lowest, forecast and so on). A number in a sentence
is accepted only if one atom of the cited finding matches all of those. The check
is deliberately strict: wording it cannot interpret is rejected, not guessed at.

It reads English with rules, not understanding. See documentation/LLM_INTEGRATION.md
for what it cannot catch.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .semantic import chartable

SYNONYMS = {"revenue": ("sales", "turnover"), "quantity": ("units", "volume"),
            "units": ("quantity",), "sales": ("revenue", "turnover")}
MONTHS = ("january february march april may june july august september october november "
          "december").split()
_WORD_NUMBERS = "one two three four five six seven eight nine ten eleven twelve".split()

_UNSUPPORTED = re.compile(
    r"\b(because|caused?|causes|causing|due to|led to|leads to|driven by|results? in|proves?|"
    r"guarantee[sd]?|will|certainly|definitely|fraud(ulent)?)\b", re.I)
_NEGATION = re.compile(r"\b(not|no|never|neither|nor|without|except|excluding)\b|n't\b", re.I)
_DERIVED = re.compile(r"\b(half|halved|twice|double[ds]?|triple[ds]?|thrice|\w+fold|"
                      r"times (more|less|higher|lower|as)|majority|most of)\b", re.I)
_VAGUE_TIME = re.compile(
    r"\b(last|this|next|past|current|coming|recent) (day|week|month|quarter|year)s?\b|"
    r"\b(today|yesterday|currently|recently|nowadays)\b", re.I)
_CURRENCY = re.compile(r"[$£€¥₹]|\b(dollars?|pounds?|euros?|rupees?|usd|gbp|eur|inr)\b", re.I)

_TOP = re.compile(r"\b(highest|largest|biggest|greatest|most|top|best|leads?|leading|peak(ed)?|"
                  r"maximum)\b", re.I)
_BOTTOM = re.compile(r"\b(lowest|smallest|least|fewest|worst|bottom|weakest|minimum|trails?)\b", re.I)
_UP = re.compile(r"\b(up|rose|risen|rise|rising|increased?|increasing|grew|grown|growth|higher|"
                 r"gain(ed)?|climb(ed)?|improved?)\b", re.I)
_DOWN = re.compile(r"\b(down|fell|fallen|fall|falling|decreased?|decreasing|declined?|declining|"
                   r"drop(ped)?|lower|reduced|reduction|shrank|worsened)\b", re.I)
_FORECAST = re.compile(r"\b(forecasts?|forecasted|projected|projection|predict(s|ed|ion)?|"
                       r"expected|gives|outlook|estimate[sd]?)\b", re.I)
_TYPICAL = re.compile(r"\b(typical(ly)?|expected|usual(ly)?|normal(ly)?|baseline)\b", re.I)
_BASELINE_PREFIX = re.compile(r"(\bon|\bthan|\bfrom|\bagainst|\bversus|\bvs\.?|\bover|"
                              r"\bcompared (with|to)|\brelative to|\bafter)\s+(the )?$", re.I)
_NUMBER = re.compile(
    r"(?<![\w.])(?P<sign>-)?(?P<digits>\d[\d,]*(?:\.\d+)?)"
    r"(?P<percent>\s?%|\s?per ?cent\b)?"
    r"(?P<scale>\s?(?:thousand|million|billion|bn)\b|[kKmM]\b)?")
_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9}
_UNIT_NOUN = re.compile(r"\s*(?:complete |unusual |distinct |listed )?"
                        r"(rows?|records?|columns?|issues?|periods?|units?|items?|values?)\b", re.I)
_PERIOD = re.compile(r"\d{4}-\d{2}-\d{2}/\d{4}-\d{2}-\d{2}|\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|"
                     r"\d{4}Q[1-4]")
_YEAR = re.compile(r"(?:(?<=\bin )|(?<=\bfor )|(?<=\bduring )|(?<=\bof )|(?<=\bsince )|"
                   r"(?<=\byear ))(?:19|20)\d\d\b(?![-,.]?\d)")


@dataclass(frozen=True)
class Atom:
    """One calculated number and everything that must be true of a sentence quoting it."""
    value: float
    role: str = "value"          # value top bottom share best previous latest change ...
    kind: str = "amount"         # amount percent count score r
    measure: str | None = None
    agg: str | None = None       # sum | mean
    group: str | None = None
    period: str | None = None
    baseline: str | None = None  # the earlier period a change is measured from
    noun: str | None = None      # what a count counts: row, column, issue, period, value


@dataclass
class Mention:
    start: int
    end: int
    name: str


def vocabulary(model) -> dict:
    """Every name in the data a sentence could mention, so a wrong one is noticed."""
    groups = set()
    for column in chartable(model, 2000):
        for value in model.frame[column].dropna().unique():
            name = str(value).strip()
            if len(name) >= 3 and re.search("[A-Za-z]", name) and name.lower() not in (
                    "yes", "all", "none", "true", "false", "other", "total", "new"):
                groups.add(name)
    return {"groups": groups, "measures": list(model.measures),
            "columns": [str(c) for c in model.frame.columns], "currency": model.currency}


def normalise_periods(text: str) -> str:
    """'November 2011' -> '2011-11', 'Q3 2011' -> '2011Q3'."""
    names = "|".join(MONTHS + [m[:3] for m in MONTHS if m != "may"] + ["sept"])
    number_of = {m[:3]: i for i, m in enumerate(MONTHS, 1)}

    def month(value: str) -> int:
        return number_of[value.lower()[:3]]

    text = re.sub(rf"\b(\d{{1,2}})(?:st|nd|rd|th)? ({names})\.?,? (\d{{4}})\b",
                  lambda m: f"{m[3]}-{month(m[2]):02d}-{int(m[1]):02d}", text, flags=re.I)
    text = re.sub(rf"\b({names})\.? (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})\b",
                  lambda m: f"{m[3]}-{month(m[1]):02d}-{int(m[2]):02d}", text, flags=re.I)
    text = re.sub(rf"\b({names})\.?(?: of|,)? (\d{{4}})\b",
                  lambda m: f"{m[2]}-{month(m[1]):02d}", text, flags=re.I)
    return re.sub(r"\bQ([1-4])[ -](\d{4})\b", r"\2Q\1", text)


def _variants(measure: str) -> set[str]:
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", measure).replace("_", " ").lower()
    out = {measure.lower(), spaced}
    out.update(SYNONYMS.get(spaced, ()))
    if spaced.endswith("s"):
        out.add(spaced[:-1])
    else:
        out.add(spaced + "s")
    return out


def _find(text: str, names: dict[str, str]) -> tuple[str, list[Mention]]:
    """Locate names, longest first, and blank them out so their digits are not read again."""
    mentions = []
    for phrase in sorted(names, key=len, reverse=True):
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(phrase)}(?![A-Za-z0-9])", re.I)
        for match in list(pattern.finditer(text)):
            mentions.append(Mention(match.start(), match.end(), names[phrase]))
            text = text[:match.start()] + "#" * len(phrase) + text[match.end():]
    return text, sorted(mentions, key=lambda m: m.start)


def _clauses(masked: str) -> list[tuple[int, int]]:
    cuts = [0]
    for match in re.finditer(r";\s|,?\s\b(?:and|while|whereas|but)\b\s|[.!?](?=\s)", masked):
        cuts.append(match.end())
    cuts.append(len(masked))
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _bound(number_start: int, number_end: int, clause, mentions: list[Mention],
           masked: str) -> str | None:
    """Which group or period a number belongs to."""
    inside = [m for m in mentions if clause[0] <= m.start < clause[1]]
    for m in inside:  # "500 for Gamma" or "500 in 2024-06"
        if m.start >= number_end and re.fullmatch(r"[\s)]*(in|for|from|by|during)\s+(the )?",
                                                  masked[number_end:m.start], re.I):
            return m.name
    before = [m for m in inside if m.end <= number_start]
    if before:
        return before[-1].name
    after = [m for m in inside if m.start >= number_end]
    if after:
        return after[0].name
    names = {m.name for m in mentions}
    return names.pop() if len(names) == 1 else None


class Critic:
    def __init__(self, findings, words: dict | None = None):
        self.findings = {f.id: f for f in findings}
        self.words = words or {"groups": set(), "measures": [], "columns": []}

    def recompute(self, database) -> dict[str, str]:
        """Recalculate headline facts with SQL. Returns finding id -> problem."""
        failed = {}
        for finding in self.findings.values():
            for sql, parameters, expected in finding.checks:
                table = database.query(sql, parameters)
                actual = None if table.empty else table.iloc[0, 0]
                if isinstance(expected, str):
                    matches = str(actual) == expected
                else:
                    matches = actual is not None and not pd.isna(actual) and bool(
                        np.isclose(float(actual), float(expected), rtol=1e-9, atol=1e-6))
                if not matches:
                    failed[finding.id] = f"SQL gives {actual}, the analysis claimed {expected}."
                    break
        return failed

    def check(self, claim) -> str | None:
        """Why the claim must be rejected, or None if it is supported."""
        finding = self.findings.get(claim.finding_id)
        if finding is None:
            return "It does not refer to any calculated finding."
        atoms = finding.atoms
        text = normalise_periods(claim.text.replace("’", "'"))

        groups = set(self.words["groups"]) | {a.group.strip() for a in atoms if a.group}
        measures = set(self.words["measures"]) | {a.measure for a in atoms if a.measure}
        masked, _ = _find(text, {label: label for label in finding.labels})
        masked, group_mentions = _find(masked, {g: g for g in groups})
        columns = [c for c in self.words["columns"] if c not in measures]
        masked, _ = _find(masked, {c: c for c in columns})
        measure_names = {v: m for m in measures for v in _variants(m)}
        unmeasured, measure_mentions = _find(masked, measure_names)

        for pattern, message in (
                (_UNSUPPORTED, "'{}' asserts a cause or certainty the data cannot show."),
                (_NEGATION, "'{}' is a negation, which cannot be checked."),
                (_DERIVED, "'{}' is a comparison that was not calculated."),
                (_VAGUE_TIME, "'{}' does not say which period is meant.")):
            word = pattern.search(unmeasured)
            if word:
                return message.format(word.group(0))
        currency = _CURRENCY.search(unmeasured)
        stated = {"GBP": ("gbp", "£")}.get(self.words.get("currency"), ())
        if currency and currency.group(0).lower() not in stated and not any(
                currency.group(0).lower() in c.lower() for c in self.words["columns"]):
            return f"'{currency.group(0)}' is a unit the data does not state."

        allowed_groups = {a.group.strip().lower() for a in atoms if a.group}
        for mention in group_mentions:
            if mention.name.lower() not in allowed_groups:
                return f"'{mention.name}' is not part of finding {finding.id}."
        allowed_measures = {m for a in atoms if a.measure for m in a.measure.split("\x00")}
        for mention in measure_mentions:
            if allowed_measures and mention.name not in allowed_measures and not any(
                    _variants(mention.name) & _variants(m) for m in allowed_measures):
                return f"Finding {finding.id} is not about {mention.name}."
        unknown = self._unknown_name(unmeasured)
        if unknown:
            return f"'{unknown}' is not a name found in this finding."

        # Periods: found on the masked text so that names containing digits are left alone.
        periods = [Mention(m.start(), m.end(), m.group(0)) for m in _PERIOD.finditer(masked)]
        periods += [Mention(m.start(), m.end(), m.group(0)) for m in _YEAR.finditer(masked)]
        periods.sort(key=lambda m: m.start)
        for mention in periods:
            masked = masked[:mention.start] + "#" * (mention.end - mention.start) + masked[mention.end:]
        allowed_periods = {p for a in atoms for p in (a.period, a.baseline) if p}
        for mention in periods:
            if mention.name not in allowed_periods:
                return f"The period {mention.name} is not part of finding {finding.id}."
        month = re.search(r"\b(" + "|".join(m for m in MONTHS if m != "may") + r")\b", masked, re.I)
        if month:
            return f"'{month.group(0)}' is given without a year."

        masked = re.sub(
            r"\b(" + "|".join(_WORD_NUMBERS) + r")\b(?=\s+(?:of\b|complete |unusual |rows|columns|"
            r"issues|periods|values))",
            lambda m: str(_WORD_NUMBERS.index(m[1].lower()) + 1).ljust(len(m[1])), masked, flags=re.I)

        clauses = _clauses(masked)

        def clause_at(position):
            return next((c for c in clauses if c[0] <= position < c[1]), (0, len(masked)))

        context = {"masked": masked, "text": text, "groups": group_mentions, "periods": periods,
                   "measures": measure_mentions}
        numbers = list(_NUMBER.finditer(masked))
        for match in numbers:
            problem = self._check_number(match, atoms, clause_at(match.start()), context)
            if problem:
                return problem

        problem = self._check_wording(finding, masked, clauses, context)
        if problem:
            return problem
        if not numbers and claim.category == "LLM explanation":
            return "It states no calculated number, so there is nothing to verify."
        return None

    def _unknown_name(self, masked: str) -> str | None:
        """A capitalised word in mid-sentence that names nothing in the finding."""
        known = {"mae", "rmse", "mape", "sql", "total", "average", "i", "r"}
        known.add(str(self.words.get("currency") or "i").lower())
        known.update(w.lower() for c in self.words["columns"] for w in re.findall(r"[A-Za-z]+", c))
        known.update(MONTHS)
        for match in re.finditer(r"(?<![.!?:]\s)(?<!^)\b[A-Z][A-Za-z]+\b", masked):
            if match.group(0).lower() not in known:
                return match.group(0)
        return None

    def _check_number(self, match, atoms, clause, context) -> str | None:
        masked, start, end = context["masked"], match.start(), match.end()
        digits = match["digits"].replace(",", "").rstrip(".")
        places = len(digits.split(".")[1]) if "." in digits else 0
        scale = _SCALES.get((match["scale"] or "").strip().lower(), 1)
        value = float(digits) * scale
        tolerance = 0.5 * 10 ** -places * scale + 1e-9
        shown = match.group(0).strip()
        close = [a for a in atoms if abs(value - abs(a.value)) <= tolerance]
        if not close:
            return f"The number {shown} is not among the calculated values."
        percent = bool(match["percent"])
        close = [a for a in close if (a.kind == "percent") == percent]
        if not close:
            return f"{shown} has the wrong unit: " + (
                "it is not a percentage." if percent else "it is a percentage.")
        noun = _UNIT_NOUN.match(masked[end:])
        if noun is None:  # the noun may have been blanked as a measure name
            noun = _UNIT_NOUN.match(context["text"][end:])
        if noun:
            word = noun.group(1).lower().rstrip("s")
            word = {"record": "row", "item": "unit"}.get(word, word)
            if word == "unit":
                close = [a for a in close if a.measure and re.search("quantity|qty|unit", a.measure, re.I)
                         and "price" not in a.measure.lower()]
            elif word != "value":
                close = [a for a in close if a.noun == word]
            if not close:
                return f"{shown} has the wrong unit: it does not count {noun.group(1)}."
        problems = []
        for atom in close:
            problem = self._check_atom(atom, shown, match, clause, context)
            if problem is None:
                return None
            problems.append(problem)
        return problems[0]

    def _check_atom(self, atom, shown, match, clause, context) -> str | None:
        masked, start, end = context["masked"], match.start(), match.end()
        part = masked[clause[0]:clause[1]]
        whole = context["text"].lower()

        if atom.kind == "count" and atom.noun != "scale":
            words = {"row": "row|record", "value": "value|different|distinct|" + "across"}.get(atom.noun, atom.noun)
            if not re.search(words, whole):
                return f"{shown} counts {atom.noun}s, which the sentence does not say."
        if atom.kind == "score" and "score" not in whole and "quality" not in whole:
            return f"{shown} is the quality score, which the sentence does not say."
        if atom.measure:
            wanted = atom.measure.split("\x00")
            for measure in wanted:
                if not any(re.search(rf"(?<![a-z]){re.escape(v)}(?![a-z])", whole)
                           for v in _variants(measure)):
                    return f"{shown} is a {measure} figure, but the sentence does not say so."
            named = {m.name for m in context["measures"] if clause[0] <= m.start < clause[1]}
            if named and not any(_variants(n) & _variants(w) for n in named for w in wanted):
                return f"{shown} belongs to {wanted[0]}, not {sorted(named)[0]}."

        plain = re.sub(r"mean absolute( error)?|of (the )?total|of all", " ", part, flags=re.I)
        if atom.agg == "sum" and re.search(r"\b(average|mean|median)\b", plain, re.I):
            return f"{shown} is a total, not an average."
        if atom.agg == "mean" and re.search(r"\b(total|sum|combined|median)\b", plain, re.I):
            return f"{shown} is an average, not a total."

        about_all = atom.kind in ("count", "score")  # not tied to a group or a period
        group = _bound(start, end, clause, context["groups"], masked)
        if atom.group:
            if group is None:
                return f"{shown} belongs to {atom.group}, which the sentence does not name."
            if group.lower() != atom.group.strip().lower():
                return f"{shown} belongs to {atom.group}, not {group}."
        elif not about_all and any(
                clause[0] <= m.start < clause[1] for m in context["groups"]):
            return f"{shown} was calculated for all the data, not for one group."

        periods = context["periods"]
        if atom.baseline:
            baselines = [p for p in periods
                         if _BASELINE_PREFIX.search(masked[:p.start].rstrip("(") )]
            if any(p.name != atom.baseline for p in baselines):
                return f"The change of {shown} is measured from {atom.baseline}."
            periods = [p for p in periods if p not in baselines and p.name != atom.baseline]
        period = _bound(start, end, clause, periods, masked)
        if atom.period:
            if period is None:
                return f"{shown} is for {atom.period}, which the sentence does not state."
            if period != atom.period:
                return f"{shown} is for {atom.period}, not {period}."
        elif not about_all and any(clause[0] <= p.start < clause[1] for p in periods):
            return f"{shown} is not a figure for one period."

        if _TOP.search(plain) and atom.role == "bottom":
            return f"{shown} is the lowest value, described as the highest."
        if _BOTTOM.search(plain) and atom.role in ("top", "best"):
            return f"{shown} is the highest value, described as the lowest."

        near = masked[max(clause[0], start - 40):start]
        near = re.split(r"\d", near)[-1]  # words between the previous number and this one
        forecast_word = _FORECAST.search(context["text"])
        if atom.role in ("forecast", "lower", "upper"):
            if not forecast_word and "range" not in whole:
                return f"{shown} is a forecast, but the sentence presents it as fact."
            if atom.role != "upper" and re.search(r"\b(upper|high end|up to|at most)\b", near, re.I):
                return f"{shown} is not the upper end of the range."
            if atom.role != "lower" and re.search(r"\b(lower|low end|at least)\b", near, re.I):
                return f"{shown} is not the lower end of the range."
            if atom.role == "forecast" and re.search(r"\b(range|error|actual)\b", near, re.I):
                return f"{shown} is the central forecast, not the range or an error."
        elif atom.role == "error":
            if not re.search(r"\b(error|mae)\b", near, re.I):
                return f"{shown} is the forecast error and is not described as one."
        elif atom.role == "expected":
            if not _TYPICAL.search(near):
                return f"{shown} is the typical value, not the recorded one."
        else:
            if atom.role == "value" and atom.kind == "amount" and _TYPICAL.search(near):
                return f"{shown} is a recorded value, not the typical one."
            if re.search(r"\b(forecast|projected|predicted)\b", near, re.I):
                return f"{shown} is recorded data, not a forecast."

        if atom.role == "share" and not re.search(r"share|of (the )?total|of all|proportion", whole):
            return f"{shown} is a share of the total, which the sentence does not say."
        if atom.role == "change":
            sign = -1 if match["sign"] else 0
            direction = sign or (1 if _UP.search(part) else 0) - (1 if _DOWN.search(part) else 0)
            expected = int(np.sign(atom.value))
            if expected and direction != expected:
                return f"{shown} was {'an increase' if expected > 0 else 'a fall'}; the sentence says otherwise."
        return None

    def _check_wording(self, finding, masked, clauses, context) -> str | None:
        """Superlatives, direction and strength words, with or without a number beside them."""
        roles = {a.group.strip().lower(): set() for a in finding.atoms if a.group}
        for atom in finding.atoms:
            if atom.group:
                roles[atom.group.strip().lower()].add(atom.role)
        if finding.kind == "group":
            for start, end in clauses:
                part = masked[start:end]
                for pattern, wanted, label in ((_TOP, "top", "highest"), (_BOTTOM, "bottom", "lowest")):
                    word = pattern.search(part)
                    if not word:
                        continue
                    named = _bound(start + word.start(), start + word.end(), (start, end),
                                   context["groups"], masked)
                    if named is None:
                        return f"It does not say which value is the {label}."
                    if wanted not in roles.get(named.lower(), set()):
                        return f"{named} does not have the {label} value."
        if finding.kind == "trend":
            change = next(a for a in finding.atoms if a.role == "change")
            up, down = _UP.search(masked), _DOWN.search(masked)
            if (up and change.value <= 0) or (down and change.value >= 0):
                return f"'{(up or down).group(0)}' contradicts the calculated change."
            best = next(a for a in finding.atoms if a.role == "best")
            if up or down or re.search(r"\b(unchanged|flat|same as|compared|versus|vs)\b", masked, re.I):
                for p in context["periods"]:
                    before = masked[:p.start].rstrip("(")
                    if _BASELINE_PREFIX.search(before) and p.name != change.baseline \
                            and not re.search(r"\bfrom\s+(the )?$", before, re.I):
                        return f"The comparison is with {change.baseline}, not {p.name}."
            for start, end in clauses:
                part = masked[start:end]
                named = [p for p in context["periods"] if start <= p.start < end]
                if named and _TOP.search(part) and named[0].name != best.period:
                    return f"The highest period was {best.period}, not {named[0].name}."
                if named and _BOTTOM.search(part):
                    return "No lowest period was calculated."
        if finding.kind == "correlation":
            value = finding.atoms[0].value
            strength = "strong" if abs(value) >= 0.7 else "moderate" if abs(value) >= 0.4 else "weak"
            for word in re.findall(r"\b(strong|moderate|weak)(?:ly)?\b", masked, re.I):
                if word.lower() != strength:
                    return f"The relationship is {strength}, not {word.lower()}."
            names = finding.atoms[0].measure.split("\x00")
            whole = context["text"].lower()
            if not all(any(v in whole for v in _variants(n)) for n in names):
                return f"It does not name both {names[0]} and {names[1]}."
        return None
