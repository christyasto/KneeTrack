"""Drift reports for the Monitoring tab: read-only, from the folder an operator publishes to.

The app never runs the drift check itself. An operator runs ops/drift_check.py (or ops/drift_demo.py)
offline and writes NAME.json plus NAME.html into the drift folder (KNEE_DRIFT_DIR, mounted read-only in
Docker). This module lists those reports for physiotherapists and returns one HTML page by name.
Everything read here is treated as untrusted: names are checked, sizes capped, fields copied as plain text.
"""
import json
import re
from pathlib import Path

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
VERDICTS = ("Stable", "Changing", "Drift Detected", "Not enough data")
MAX_BYTES = 5_000_000
MAX_REPORTS = 24


def _text(value, limit):
    return None if value is None else str(value)[:limit]


def _count(data, side, key):
    try:
        return max(0, int(data.get(side, {}).get(key, 0)))
    except (TypeError, ValueError, AttributeError):
        return 0


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 3) if number == number and abs(number) != float("inf") else None


def summarise(path):
    """Plain-text summary of one drift_check.py JSON report, or None if it is not one."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("verdict") not in VERDICTS:
        return None
    checks = []
    for check in data.get("checks", [])[:6]:
        if isinstance(check, dict):
            level = check.get("level") if check.get("level") in VERDICTS else "Stable"
            checks.append({"key": _text(check.get("key"), 20), "name": _text(check.get("name"), 60), "level": level,
                           "headline": _text(check.get("headline"), 200), "action": _text(check.get("action"), 300)})
    return {"name": path.stem, "title": _text(data.get("title") or path.stem, 120),
            "generated_at": _text(data.get("generated_at"), 40), "verdict": data["verdict"],
            "summary": _text(data.get("summary"), 500), "note": _text(data.get("note"), 300),
            "series": _text(data.get("series"), 80), "period": _text(data.get("period"), 40),
            "demo": data.get("demo") is True, "group": _text(data.get("group"), 20),
            "sensor_creep_change": _number(data["sensors"].get("creep_change_pct_per_min") if isinstance(data.get("sensors"), dict) else None),
            "model_bundle_version": _text(data.get("model_bundle_version"), 120),
            "reference": {"recordings": _count(data, "reference", "recordings"),
                          "segments": _count(data, "reference", "segments")},
            "current": {"recordings": _count(data, "current", "recordings"),
                        "segments": _count(data, "current", "segments"),
                        "skipped_in_reference": _count(data, "current", "skipped_in_reference")},
            "checks": checks, "has_report": path.with_suffix(".html").is_file()}


def list_reports(folder):
    """Newest day first; within a day by name (so demo reports A-D and weeks T1-T7 stay in order)."""
    if folder is None or not Path(folder).is_dir():
        return []
    reports = []
    for path in Path(folder).glob("*.json"):
        if not NAME.match(path.stem) or not path.is_file() or path.stat().st_size > MAX_BYTES:
            continue
        try:
            summary = summarise(path)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if summary:
            reports.append(summary)
    reports.sort(key=lambda r: r["name"])
    reports.sort(key=lambda r: (r["generated_at"] or "")[:10], reverse=True)
    return reports[:MAX_REPORTS]


def report_html(folder, name):
    """The published HTML report called NAME, or None."""
    if folder is None or not NAME.match(name):
        return None
    root = Path(folder).resolve()
    path = (root / f"{name}.html").resolve()
    if path.parent != root or not path.is_file() or path.stat().st_size > MAX_BYTES:
        return None
    return path.read_text(encoding="utf-8")
