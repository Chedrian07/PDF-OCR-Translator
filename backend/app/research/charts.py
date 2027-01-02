"""Treat graph readings as model observations, never verified measurements."""

from math import isfinite

from .expressions import normalize


def _text(value):
    if isinstance(value, str) and len(value) <= 160:
        return normalize(value)
    if type(value) is int or type(value) is float and isfinite(value):
        return str(value)
    return ""


def _labels(values):
    if not isinstance(values, list) or len(values) > 48:
        return []
    return [_text(value) for value in values]


def observation(raw):
    if not isinstance(raw, dict) or not raw:
        return None
    horizontal = _labels(raw.get("x_labels"))
    vertical = _text(raw.get("y_label"))
    legend = _labels(raw.get("legend"))
    issues = []
    if not horizontal or not all(horizontal) or not vertical:
        issues.append("axes")
    if not legend or not all(legend) or len(set(legend)) != len(legend):
        issues.append("legend")
    data = raw.get("series")
    series = []
    if isinstance(data, list) and len(data) <= 48:
        for item in data:
            if not isinstance(item, dict):
                issues.append("series")
                continue
            name = _text(item.get("name"))
            values = _labels(item.get("values"))
            if (
                not name
                or name not in legend
                or any(row["name"] == name for row in series)
            ):
                issues.append("series")
                continue
            if len(values) != len(horizontal) or not all(values):
                issues.append("values")
                if len(values) != len(horizontal):
                    continue
            series.append({"name": name, "values": values})
    if not series:
        issues.append("values")
    return dict(
        x_labels=horizontal,
        y_label=vertical,
        legend=legend,
        series=series,
        issues=list(dict.fromkeys(issues)),
        value_check="needs_review",
    )


def reconcile(readings):
    """Keep the original crop reading and flag inconsistent segment observations."""
    if not readings:
        return None
    first = readings[0]
    if any(first != reading for reading in readings[1:]):
        return {**first, "issues": [*first["issues"], "inconsistent"]}
    return first
