"""Questions in plain English -> a validated plan -> templated read-only SQL.

No model writes code here. Words the parser cannot account for make it refuse,
rather than answer a different question from the one asked.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import analytics, anomaly
from .database import TABLE, Database, quote
from .formatting import money, number
from .semantic import Model

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
STOPWORDS = set("""a an the is are was were be been of in on for to by per and or with from at
what which who whose how show me give list tell find display please can you do does did has have
had there any our my we i it its this that these those data dataset value values amount across
each all over time generated generate made make makes sold sell sells contribute contributes
contributed bring brings brought performance performing perform performed performer performers
changes change changed much many between among strongest strong most least than them their
happened happening get got see recorded overall""".split())
SYNONYMS = {
    "revenue": ["revenue", "sales", "turnover"], "quantity": ["quantity", "units", "volume"],
    "description": ["product", "item"], "product": ["product", "item"],
    "customer": ["customer", "client"], "invoice": ["invoice", "order", "transaction"],
    "country": ["country", "market"], "region": ["region", "area"],
}


_COUNT_WORDS = "one two three four five six seven eight nine ten".split()
_HOW_MANY = "(" + "|".join(_COUNT_WORDS) + r"|\d{1,2})"
_ASKED = [rf"\b(?:top|bottom|first|which|what|the|our)\s+{_HOW_MANY}\b",
          rf"\b{_HOW_MANY}\s+(?:best|top|highest|biggest|largest|worst|lowest|smallest|leading|weakest)\b"]


def requested_count(question: str) -> int:
    """How many results the question asks to have named ("top three"), or 0."""
    for pattern in _ASKED:
        found = re.search(pattern, question.lower())
        if found:
            word = found.group(1)
            return _COUNT_WORDS.index(word) + 1 if word in _COUNT_WORDS else int(word)
    return 0


def parts(value: str) -> list[str]:
    """A value and the names inside it: "Ireland (EIRE)" also answers to Ireland and EIRE."""
    found = re.fullmatch(r"(.+?) \((.+)\)", value)
    return [value, *found.groups()] if found else [value]


class CannotAnswer(ValueError):
    pass


@dataclass
class Plan:
    intent: str  # total | group | trend | correlation | anomaly | count
    measure: str | None = None
    agg: str = "sum"
    dimension: str | None = None
    filters: list[tuple[str, str, object]] = field(default_factory=list)
    limit: int = 10
    ascending: bool = False
    frequency: str = "Monthly"
    asked: int = 0  # how many the question wants named
    assumptions: list[str] = field(default_factory=list)


@dataclass
class Answer:
    text: str
    table: pd.DataFrame
    plan: Plan
    sql: str | None
    calculation: str
    verified: bool
    chart: str | None = None


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word


def _aliases(column: str) -> list[list[str]]:
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", column)
    words = [_singular(w) for w in _words(spaced)]
    aliases = [words]
    if words and words[-1] in ("id", "name", "code") and len(words) > 1:
        aliases.append(words[:-1])
    for key, synonyms in SYNONYMS.items():
        if key in words:
            aliases += [[_singular(s)] for s in synonyms]
    return aliases


class _Text:
    """Question tokens, with the ones already understood marked as used."""

    def __init__(self, question: str):
        self.raw = _words(question)
        self.words = [_singular(w) for w in self.raw]
        self.used = [False] * len(self.words)

    def take(self, phrase: list[str]) -> int | None:
        size = len(phrase)
        for start in range(len(self.words) - size + 1):
            if self.words[start:start + size] == phrase and not any(self.used[start:start + size]):
                self.used[start:start + size] = [True] * size
                return start
        return None

    def any(self, *options: str) -> bool:
        found = False
        for option in options:
            while self.take([_singular(w) for w in option.split()]) is not None:
                found = True
        return found

    def leftover(self) -> list[str]:
        return [r for r, w, used in zip(self.raw, self.words, self.used)
                if not used and r not in STOPWORDS and w not in STOPWORDS]


def quantity_column(model: Model) -> str | None:
    return next((c for c in model.measures
                 if re.search(r"quantity|qty|units?(_| |$)", str(c), re.I)
                 and not re.search(r"price|cost", str(c), re.I)), None)


def asks_quantity(question: str, model: Model) -> bool:
    """True when the question counts goods ("units sold"), not rows or different products."""
    text = question.lower()
    if re.search(r"\b(different|distinct|unique|kinds?|types?|revenue|money|price|cost|value|spend)\b", text):
        return False
    labels = " ".join(str(c).lower() for c in model.frame.columns if c not in model.measures)
    words = r"(?<!per )\b(units?|pieces|quantit(y|ies))\b(?! price)"
    if "unit" not in labels and re.search(words, text):
        return True
    return ("item" not in labels and bool(re.search(r"\b(items?|goods)\b", text))
            and bool(re.search(r"\b(sold|sell|bought|buy|shipped|ship|ordered|purchased|went)\b", text)))


def parse(question: str, model: Model) -> Plan:
    if not question.strip():
        raise CannotAnswer("Ask a question about the data.")
    text = _Text(question)
    data = model.frame
    plan = Plan(intent="total")

    # Filters first, so a value such as a country name is not read as something else.
    for column in model.dimensions:
        values = data[column].dropna().unique()
        if len(values) > 2000:
            continue
        for value in sorted((str(v) for v in values), key=len, reverse=True):
            for name in parts(value):
                phrase = [_singular(w) for w in _words(name)]
                if not phrase or all(w.isdigit() for w in phrase) or " ".join(phrase) in ("yes", "no"):
                    continue
                if text.take(phrase) is not None:
                    plan.filters.append((column, "=", value))
                    break

    # Columns, longest alias first. Numbers directly after "top"/"bottom" are a limit.
    candidates = sorted(((alias, c) for c in data.columns for alias in _aliases(c) if alias),
                        key=lambda item: (-len(item[0]), item[1] not in model.measures))
    measures, dimensions, positions = [], [], {}
    # "region" means the country column when there is no region column.
    if not any("region" in c.lower() for c in data.columns):
        country = next((c for c in data.columns if "country" in c.lower()), None)
        if country and "region" in text.words:
            candidates.insert(0, (["region"], country))
            plan.assumptions.append(f"There is no region column, so '{country}' is used.")
    for alias, column in candidates:
        if column in measures or column in dimensions:
            continue
        start = text.take(alias)
        if start is None and len(alias) == 1:
            continue
        if start is not None:
            (measures if column in model.measures else dimensions).append(column)
            positions[column] = start

    years, months = [], []
    for index, word in enumerate(text.raw):
        if re.fullmatch(r"(19|20)\d\d", word) and not text.used[index]:
            years.append(int(word))
            text.used[index] = True
        if word in MONTHS and not text.used[index] and (word != "may" or "in may" in question.lower()):
            months.append(MONTHS.index(word) + 1)
            text.used[index] = True
    if (years or months) and model.date is None:
        raise CannotAnswer("The question mentions a date, but the data has no date column.")
    if len(years) > 1 or len(months) > 1:
        raise CannotAnswer("Comparing two named periods in one question is not supported; "
                           "ask for the monthly or yearly trend instead.")
    if years:
        plan.filters.append((model.date, "year", years[0]))
    if months:
        plan.filters.append((model.date, "month", months[0]))

    limit = None
    for keyword in ("top", "bottom", "first"):
        for index, word in enumerate(text.words[:-1]):
            if word == keyword and text.words[index + 1].isdigit() and not text.used[index + 1]:
                limit = int(text.words[index + 1])
                text.used[index + 1] = True
    plan.asked = requested_count(question)
    if plan.asked:
        limit = limit or plan.asked
        for index, word in enumerate(text.raw):
            if word in (str(plan.asked), _COUNT_WORDS[plan.asked - 1] if plan.asked <= 10 else None):
                text.used[index] = True

    correlation = text.any("correlation", "correlated", "correlate", "relationship", "related")
    unusual = text.any("unusual", "anomaly", "anomalies", "anomalous", "spike", "outlier",
                       "strange", "abnormal")
    frequency = None
    for name, options in {"Daily": ("daily", "by day", "per day"), "Weekly": ("weekly", "by week", "per week"),
                          "Monthly": ("monthly", "by month", "per month", "month on month"),
                          "Quarterly": ("quarterly", "by quarter"),
                          "Yearly": ("yearly", "annual", "by year", "per year", "year on year")}.items():
        if text.any(*options):
            frequency = name
    trending = text.any("trend", "growth", "grow", "grown", "evolve", "over time")
    bottom = text.any("lowest", "worst", "bottom", "least", "smallest", "fewest", "weakest")
    top = text.any("top", "highest", "best", "largest", "biggest", "greatest", "leading", "most")
    average = text.any("average", "mean")
    median = text.any("median")
    counting = text.any("how many", "number of", "count")
    text.any("total", "sum", "overall")
    maximum = text.any("maximum", "max")
    minimum = text.any("minimum", "min")
    by_position = [i for i, w in enumerate(text.words) if w in ("by", "per", "each")]
    text.any("row", "record", "distinct", "unique", "different", "break", "down", "breakdown",
             "compare", "comparison", "versus", "vs")

    unknown = text.leftover()
    if unknown:
        raise CannotAnswer(
            f"I could not match '{', '.join(unknown)}' to this data. Columns available: "
            f"{', '.join(map(str, data.columns))}.")

    if correlation:
        plan.intent = "correlation"
        return plan

    plan.measure = measures[0] if measures else None
    if dimensions:
        after_by = [d for d in dimensions if any(positions[d] > p for p in by_position)]
        plan.dimension = (after_by or dimensions)[0]

    if counting and quantity_column(model) and asks_quantity(question, model):
        # "How many items were sold" counts goods, not rows or different products.
        plan.measure, plan.agg, plan.intent = quantity_column(model), "sum", "total"
        if plan.dimension and (by_position or text.words[0] == "which"):
            plan.intent = "group"
        else:
            plan.dimension = None
        plan.assumptions.append(f"Units are counted by adding up '{plan.measure}'.")
        return plan

    if counting:
        plan.intent = "count"
        if plan.measure and not plan.dimension:
            plan.agg = "sum"
            plan.intent = "total"  # "how many units" means the total quantity
        elif len(dimensions) > 1 or (plan.dimension and by_position):
            raise CannotAnswer("Counting one thing for each value of another is not supported.")
        else:
            return plan

    if plan.measure is None:
        plan.measure = model.primary
        if plan.measure is None:
            raise CannotAnswer("The data has no numeric column to calculate with.")
        plan.assumptions.append(f"No measure was named, so '{plan.measure}' is used.")
    plan.agg = ("median" if median else "avg" if average else "max" if maximum else
                "min" if minimum else "avg" if model.measures[plan.measure] == "mean" else "sum")

    if unusual or trending or frequency:
        if model.date is None:
            raise CannotAnswer("This needs a date column, and the data has none.")
        plan.intent = "anomaly" if unusual else "trend"
        plan.frequency = frequency or analytics.default_frequency(data[model.date].dropna())
        if plan.dimension:
            raise CannotAnswer("Trends split by category are not supported; filter to one "
                               "value instead, for example 'monthly revenue in France'.")
    elif plan.dimension:
        plan.intent = "group"
        plan.ascending = bottom
        singular = any(w == s and s == _words(plan.dimension)[-1] for w, s in zip(text.raw, text.words))
        which_one = bool(re.search(r"\bwhich\b|\bwhat\b", question.lower())) and singular
        plan.limit = limit or (1 if which_one and (top or bottom) else 10)
    elif top or bottom:
        if re.search(r"\bwhich\b|\bwho\b", question.lower()):
            raise CannotAnswer("Say what to rank, for example a product, country or customer column.")
        plan.agg = "min" if bottom else "max"
    plan.limit = max(1, min(plan.limit, 100))
    return plan


def _where(plan: Plan) -> tuple[str, list]:
    clauses, values = [], []
    for column, operator, value in plan.filters:
        if operator == "=":
            clauses.append(f"CAST({quote(column)} AS VARCHAR) = ?")
        else:
            clauses.append(f"date_part('{operator}', {quote(column)}) = ?")
        values.append(value)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", values


def _filtered(plan: Plan, data: pd.DataFrame) -> pd.DataFrame:
    """The same filters in pandas, used to check the SQL answer independently."""
    mask = pd.Series(True, index=data.index)
    for column, operator, value in plan.filters:
        if operator == "=":
            mask &= (data[column].astype("string") == value).fillna(False)
        else:
            mask &= (getattr(data[column].dt, operator) == value).fillna(False)
    return data[mask]


def _close(a, b) -> bool:
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-9, atol=1e-6,
                            equal_nan=True))


def _scope(plan: Plan) -> str:
    parts = []
    for column, operator, value in plan.filters:
        if operator == "month":
            parts.append(MONTHS[value - 1].title())
        else:
            parts.append(str(value))
    return f" for {', '.join(parts)}" if parts else ""


def execute(plan: Plan, model: Model, database: Database) -> Answer:
    where, values = _where(plan)
    subset = _filtered(plan, model.frame)
    if subset.empty:
        raise CannotAnswer("No rows match those conditions" + _scope(plan) + ".")
    words = {"sum": "total", "avg": "average", "median": "median", "max": "maximum", "min": "minimum"}
    pandas_agg = {"sum": "sum", "avg": "mean", "median": "median", "max": "max", "min": "min"}
    note = " ".join(plan.assumptions)
    unit = model.unit(plan.measure)

    if plan.intent == "correlation":
        filtered = Model(subset, model.types, model.measures, notes=model.notes)
        _, pairs = analytics.correlations(filtered)
        pairs = pairs[[not analytics.derived_from(model, a, b)
                       for a, b in zip(pairs["first"], pairs["second"])]]
        if pairs.empty:
            raise CannotAnswer("There are not two independent numeric columns to correlate.")
        top = pairs.iloc[0]
        text = (f"The strongest linear correlation{_scope(plan)} is between {top['first']} and "
                f"{top['second']} (r = {top['correlation']:.3f}). Correlation is not causation.")
        return Answer(text, pairs.head(10), plan, None, "Pearson correlation in pandas",
                      True, "correlation")

    if plan.intent == "anomaly":
        filtered = Model(subset, model.types, model.measures, date=model.date)
        try:
            table = anomaly.periods(filtered, plan.measure, plan.frequency)
        except ValueError as exc:
            raise CannotAnswer(str(exc)) from exc
        found = table[table["anomaly"]]
        listed = "; ".join(f"{r.period}: {money(r.value, unit)} against a typical {money(r.expected, unit)}"
                           for r in found.itertuples())
        text = (f"{len(found)} unusual {plan.frequency.lower()} period(s) in {plan.measure}"
                f"{_scope(plan)}." + (f" {listed}. {anomaly.CAVEAT}" if len(found) else ""))
        return Answer(text, table[["period", "value", "expected", "anomaly"]], plan, None,
                      "Difference from a rolling median, scored with a modified z-score",
                      True, "anomaly")

    if plan.intent == "trend":
        filtered = Model(subset, model.types, model.measures, date=model.date)
        agg = {"sum": "sum", "avg": "mean", "median": "median", "max": "max", "min": "min"}[plan.agg]
        table = analytics.trend(filtered, plan.measure, plan.frequency, agg)
        summary = analytics.trend_summary(table)
        code = {"Daily": "day", "Weekly": "week", "Monthly": "month", "Quarterly": "quarter",
                "Yearly": "year"}[plan.frequency]
        sql = (f"SELECT date_trunc('{code}', {quote(model.date)}) AS period, "
               f"{plan.agg}({quote(plan.measure)}) AS value FROM {TABLE}{where} GROUP BY 1 ORDER BY 1")
        check = database.query(sql, values).dropna(subset=["period"])
        # Compare period by period; pandas also lists empty periods, which SQL omits.
        ours = table.set_index("start")["value"].reindex(pd.to_datetime(check["period"]))
        verified = _close(check["value"], ours) and _close(check["value"].sum(), table["value"].sum())
        if summary and summary["change_pct"] is not None:
            text = (f"{words[plan.agg].title()} {plan.measure}{_scope(plan)} was "
                    f"{money(summary['latest_value'], unit)} in {summary['latest_period']}, "
                    f"{number(round(summary['change_pct'], 1))}% against {summary['previous_period']} "
                    f"({money(summary['previous_value'], unit)}).")
        else:
            text = f"{plan.frequency} {plan.measure}{_scope(plan)} is shown below; there are not two comparable complete periods."
        if table["partial"].any():
            text += " Incomplete edge periods are marked and left out of the comparison."
        return Answer(f"{text} {note}".strip(), table.drop(columns="start"), plan, sql,
                      f"{plan.agg}({plan.measure}) per {code}", verified, "line")

    if plan.intent == "count":
        if plan.dimension:
            sql = f"SELECT count(DISTINCT {quote(plan.dimension)}) AS value FROM {TABLE}{where}"
            expected, label = subset[plan.dimension].nunique(), f"distinct {plan.dimension} values"
        else:
            sql = f"SELECT count(*) AS value FROM {TABLE}{where}"
            expected, label = len(subset), "rows"
        table = database.query(sql, values)
        value = float(table["value"].iloc[0])
        return Answer(f"There are {number(value)} {label}{_scope(plan)}.", table, plan, sql,
                      f"Count of {label}", _close(value, expected))

    measure = quote(plan.measure)
    if plan.intent == "total":
        sql = f"SELECT {plan.agg}({measure}) AS value FROM {TABLE}{where}"
        table = database.query(sql, values)
        value = float(table["value"].iloc[0])
        expected = subset[plan.measure].agg(pandas_agg[plan.agg])
        text = f"The {words[plan.agg]} {plan.measure}{_scope(plan)} is {money(value, unit)}. {note}".strip()
        return Answer(text, table, plan, sql, f"{plan.agg}({plan.measure}) over {len(subset):,} rows",
                      _close(value, expected))

    dimension = quote(plan.dimension)
    order = "ASC" if plan.ascending else "DESC"
    sql = (f"SELECT {dimension} AS {dimension}, {plan.agg}({measure}) AS value, count(*) AS rows "
           f"FROM {TABLE}{where}{' AND' if where else ' WHERE'} {dimension} IS NOT NULL "
           f"GROUP BY 1 ORDER BY value {order} NULLS LAST, 1 LIMIT {plan.limit}")
    table = database.query(sql, values)
    expected = subset.groupby(plan.dimension, observed=True)[plan.measure].agg(pandas_agg[plan.agg])
    expected = expected.sort_values(ascending=plan.ascending).head(plan.limit)
    leader = table.iloc[0]
    tied = int((np.isclose(table["value"], leader["value"])).sum())
    rank = "lowest" if plan.ascending else "highest"
    text = (f"{leader[plan.dimension]} has the {rank} {words[plan.agg]} {plan.measure}{_scope(plan)}: "
            f"{money(leader['value'], unit)}.")
    wanted = min(plan.asked, len(table))
    if wanted > 1:  # "top three": name all of them
        named = [f"{row[plan.dimension]} ({money(row['value'], unit)})"
                 for _, row in table.head(wanted).iterrows()]
        text = (f"The {wanted} with the {rank} {words[plan.agg]} {plan.measure}{_scope(plan)} are "
                f"{', '.join(named[:-1])} and {named[-1]}.")
    if tied > 1:
        text += f" {tied} values tie at this level."
    missing = int(subset[plan.dimension].isna().sum())
    if missing:
        text += f" {missing:,} rows with no {plan.dimension} are excluded."
    return Answer(f"{text} {note}".strip(), table, plan, sql,
                  f"{plan.agg}({plan.measure}) grouped by {plan.dimension}",
                  _close(table["value"], expected), "bar")


def ask(question: str, model: Model, database: Database) -> Answer:
    return execute(parse(question, model), model, database)
