"""One number format everywhere, so the critic can match text against facts."""
import math


def money(value, unit: str | None = None) -> str:
    """A number, with its currency when the data states one."""
    text = number(value)
    return f"{unit} {text}" if unit and text != "n/a" else text


def number(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    value = float(value)
    if value.is_integer() and abs(value) < 1e15:
        return f"{int(value):,}"
    return f"{value:,.2f}" if abs(value) >= 1 else f"{value:.3f}"
