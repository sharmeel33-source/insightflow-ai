"""Checks that statements say only what the calculations support."""
from __future__ import annotations

import re

import numpy as np

_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_UNSUPPORTED = re.compile(
    r"\b(because|caused?|causes|causing|due to|led to|leads to|driven by|results? in|proves?|"
    r"guarantee[sd]?|will|certainly|definitely|fraud(ulent)?)\b", re.I)


def numbers_in(text: str) -> list[tuple[float, int]]:
    """Each number with the number of decimal places it was written to."""
    out = []
    for match in _NUMBER.findall(text):
        clean = match.replace(",", "").rstrip(".")
        out.append((float(clean), len(clean.split(".")[1]) if "." in clean else 0))
    return out


class Critic:
    def __init__(self, findings):
        self.findings = {f.id: f for f in findings}

    def recompute(self, database) -> dict[str, str]:
        """Independently recompute headline facts. Returns finding id -> problem."""
        failed = {}
        for finding in self.findings.values():
            if not finding.check:
                continue
            actual = database.query(finding.check["sql"]).iloc[0, 0]
            claimed = finding.facts[finding.check["fact"]]
            if not np.isclose(float(actual), float(claimed), rtol=1e-9, atol=1e-6):
                failed[finding.id] = f"SQL gives {actual}, the analysis claimed {claimed}."
        return failed

    def check(self, claim) -> str | None:
        """Why the claim must be rejected, or None if it is supported."""
        finding = self.findings.get(claim.finding_id)
        if finding is None:
            return "It does not refer to any calculated finding."
        allowed, labels = [], []
        for value in finding.facts.values():
            if isinstance(value, str):
                labels.append(value)
            elif value is not None:
                allowed.append(float(value))
        text = claim.text
        # Names and periods from the facts (which may contain digits) are not numeric claims.
        for label in sorted(labels, key=len, reverse=True):
            text = text.replace(label, " ")
        for value, places in numbers_in(text):
            tolerance = 0.5 * 10 ** -places + 1e-9
            if not any(abs(abs(value) - abs(a)) <= tolerance for a in allowed):
                return f"The number {value:g} is not among the calculated values."
        word = _UNSUPPORTED.search(text)
        if word:
            return f"'{word.group(0)}' asserts a cause or certainty the data cannot show."
        return None
