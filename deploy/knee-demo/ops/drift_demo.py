"""Build the drift-monitoring demo: four scenarios, one report each, and an index page with clickable cards.

Input is the monitoring folder written by knee-rehab-ml/scripts/build_app_model.py
(build/app_model/demo/monitoring/), which holds held-out test recordings split in two halves and the
validation recordings. The SIMULATED drift folders are created here with ops/make_drift_csv.py if missing.

    A. Same population        test half 1  -> test half 2                       expect Stable
    B. Sensor wear (SIMULATED) test half 1  -> test half 2, +10 %/min creep      expect Drift Detected
    C. New patient group      validation group (P07) -> test group (P08)         a different group, new unseen data
    D. Noisy sensor (SIMULATED) test half 1 -> test half 2, 3 % extra noise
    E. Sicker patients        milder test recordings -> severe ones (unseen data)the brace is fine, the model misreads

Each scenario has a group, shown by the app: "control" (A), "brace" (B, D: the model's input is damaged)
or "model" (C, E: the brace is fine, but the people differ from those the model was tested on, so its
answers can get worse even though the model itself never changes).

It also builds a SIMULATED weekly timeline (reports T1-T7, series "Weekly check"): the same held-out
recordings each week, with brace wear (resistance creep) that grows week by week until the brace is
replaced in week 7. The app's Monitoring tab shows it as a row of weeks. Nothing here changes the model:
the check only reads recordings, and the simulated copies are never uploaded as patient sessions.

Usage (from deploy/knee-demo; in the app image, see ops/README.md):
    python ops/drift_demo.py --release release --monitoring MONITORING_DIR --out MONITORING_DIR/reports
Then open MONITORING_DIR/reports/index.html.
"""
import argparse
import csv
import html
import shutil
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drift_check  # noqa: E402
import make_drift_csv  # noqa: E402



GROUPS = {"A": "control", "B": "brace", "C": "model", "D": "brace", "E": "model"}
TEST_HALVES = ("reference_test_half", "current_test_half")
# Synthetic recording names carry the simulated condition: V23B = baseline (healthy), M = moderate, S = severe.
MILDER, SEVERE = ("V23B", "V23M"), ("V23S",)


def scenarios(root):
    rows = [
        ("A", "Same population", "Nothing changed: two halves of the same test group.",
         [root / "reference_test_half"], [root / "current_test_half"], False),
        ("B", "Sensor wear", "Simulated brace wear: resistance creeps up 10 % per minute.",
         [root / "reference_test_half"], [root / "current_sensor_drift"], True),
        ("C", "New patient group", "New unseen data: people the model never saw (P07 vs P08).",
         [root / "reference_validation"], [root / "reference_test_half", root / "current_test_half"], False),
        ("D", "Noisy sensor", "Simulated sensor noise: 3 % extra random noise.",
         [root / "reference_test_half"], [root / "current_noise"], True),
    ]
    if severity_split(root):
        rows.append(("E", "Sicker patients", "New unseen data: severe vs milder patients, same brace. " + answer_key_note(root),
                     [root / "reference_milder"], [root / "current_severe"], False))
    return rows


def severity_split(root):
    """Copy the held-out test recordings into milder and severe folders; False if there are too few of either."""
    files = [path for half in TEST_HALVES if (root / half).is_dir() for path in sorted((root / half).glob("*.csv"))]
    milder = [path for path in files if path.name.startswith(MILDER)]
    severe = [path for path in files if path.name.startswith(SEVERE)]
    if len(milder) < drift_check.MIN_RECORDINGS or len(severe) < drift_check.MIN_RECORDINGS:
        return False
    for folder, chosen in (("reference_milder", milder), ("current_severe", severe)):
        (root / folder).mkdir(exist_ok=True)
        for path in chosen:
            if not (root / folder / path.name).is_file():
                shutil.copy2(path, root / folder / path.name)
    return True


def answer_key_note(root):
    """What the answer key says the model really did on each group (per_recording_summary.csv beside the folder)."""
    path = root.parent / "per_recording_summary.csv"
    if not path.is_file():
        return ""
    groups = {"milder": [], "severe": []}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["recording"]
            if name.startswith(MILDER + SEVERE):
                groups["severe" if name.startswith(SEVERE) else "milder"].append(row)
    if not all(groups.values()):
        return ""
    def found(rows):
        true = sum(int(r["sit_to_stand_true"]) for r in rows)
        return round(100 * sum(int(r["sit_to_stand_counted"]) for r in rows) / true) if true else 0
    return f"Sit-to-stands recognised fell from {found(groups['milder'])} to {found(groups['severe'])} out of 100."


SERIES = "Weekly check (SIMULATED brace wear)"
# (week, simulated creep added in % per minute, what happened that week)
WEEKS = [(1, 0.0, "New brace."), (2, 0.0, "No change."), (3, 0.5, "Slight wear begins."),
         (4, 1.0, "Wear continues."), (5, 2.0, "Wear continues."), (6, 4.0, "Heavy wear."),
         (7, 0.0, "Brace replaced after the alert.")]


def timeline(root):
    """Current folders for each simulated week (strength 0 = the unmodified recordings)."""
    weeks = []
    for week, strength, event in WEEKS:
        folder = root / "current_test_half"
        if strength:
            folder = root / f"timeline_creep_{strength:g}"
            if not folder.is_dir() or not any(folder.glob("*.csv")):
                make_drift_csv.main([str(root / "current_test_half"), str(folder), "--scenario", "sensor-drift",
                                     "--strength", str(strength)])
        note = f"{event} " + (f"Simulated wear: +{strength:g} % per minute creep." if strength else "No wear.")
        weeks.append((f"T{week}", f"Week {week}", note, folder))
    return weeks


def ensure_simulated(root):
    made = {"current_sensor_drift": ("sensor-drift", 10.0), "current_noise": ("noise", 0.03)}
    for folder, (scenario, strength) in made.items():
        if not (root / folder).is_dir() or not any((root / folder).glob("*.csv")):
            make_drift_csv.main([str(root / "current_test_half"), str(root / folder),
                                 "--scenario", scenario, "--strength", str(strength)])


def index_page(rows, release_id, weeks=()):
    e = html.escape

    def card(key, title, story, report, simulated):
        flagged = "".join(f"<li>{drift_check.badge(c['level'])} {e(c['name'])}</li>"
                          for c in report["checks"] if c["level"] != "Stable") or "<li>All six checks stable</li>"
        colour = drift_check.COLOURS[report["verdict"]][0]
        simulated = '<p class="sim">SIMULATED</p>' if simulated else ""
        return (f'<a class="card" href="{key}.html" style="border-color:{colour}">'
                f'<div class="head"><span class="key">{key}</span>{drift_check.badge(report["verdict"])}</div>'
                f"<h2>{e(title)}</h2><p>{e(story)}</p><ul>{flagged}</ul>{simulated}</a>")

    cards = "".join(card(*row) for row in rows)
    strip = "".join(
        f'<a class="week" href="{key}.html" style="background:{drift_check.COLOURS[r["verdict"]][1]};'
        f'border-color:{drift_check.COLOURS[r["verdict"]][0]};color:{drift_check.COLOURS[r["verdict"]][0]}">'
        f'<b>{e(period)}</b><span>{e(r["verdict"])}</span></a>' for key, period, r in weeks)
    timeline_html = (f'<h2>{e(SERIES)}</h2><p class="meta">The same check run once a week. Click a week for its report.</p>'
                     f'<div class="weeks">{strip}</div><h2>Four kinds of drift</h2>') if weeks else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Drift monitoring demo</title><style>body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#1d1d1f}}
main{{max-width:1000px;margin:0 auto;padding:1.5rem 1rem 3rem}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:1rem}}
.card{{display:block;background:#fff;border:1px solid;border-top-width:6px;border-radius:10px;padding:1rem;color:inherit;text-decoration:none}}.card:hover{{box-shadow:0 4px 14px #0002}}
.head{{display:flex;justify-content:space-between;align-items:center}}.key{{font-size:1.6rem;font-weight:800;color:#555}}h2{{font-size:1.1rem;margin:.4rem 0}}
.card p{{font-size:.92rem;color:#333}}ul{{padding-left:1rem;font-size:.88rem}}li{{margin:.2rem 0}}.sim{{color:#8a5a00;font-weight:700;font-size:.8rem}}
.weeks{{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:.5rem;margin-bottom:1.5rem}}
.week{{display:flex;flex-direction:column;gap:.2rem;border:2px solid;border-radius:10px;padding:.6rem;text-decoration:none;font-size:.85rem}}
.badge{{display:inline-block;border:1px solid;border-radius:999px;padding:0 .55rem;font-size:.75rem;font-weight:700}}.meta{{color:#555;font-size:.9rem}}</style></head>
<body><main><h1>Drift monitoring demo</h1>
<p class="meta">Model release <code>{e(release_id)}</code>. Each card compares a reference set of recordings with a current set,
through the app's own code. Verdict: Stable, Changing or Drift Detected. Click a card for the full report.</p>
{timeline_html}<div class="grid">{cards}</div></main></body></html>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", required=True)
    parser.add_argument("--monitoring", required=True, help="build/app_model/demo/monitoring folder")
    parser.add_argument("--out", required=True, help="Folder for the reports and index.html")
    parser.add_argument("--permutations", type=int, default=drift_check.PERMUTATIONS)
    parser.add_argument("--allow-test-release", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root, out = Path(args.monitoring), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ensure_simulated(root)
    cache, rows, release_id = {}, [], "n/a"
    for key, title, story, reference, current, simulated in scenarios(root):
        report = drift_check.run(reference, current, args.release, permutations=args.permutations,
                                 allow_test_release=args.allow_test_release, demo=True, title=f"{key}. {title}",
                                 note=story, cache=cache)
        report["group"] = GROUPS.get(key)
        release_id = report["model_bundle_version"]
        (out / f"{key}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / f"{key}.html").write_text(drift_check.html_report(report, release_id), encoding="utf-8")
        print(f"{key}. {title}: {report['verdict']}")
        rows.append((key, title, story, report, simulated))
    weeks = []
    for key, period, note, folder in timeline(root):
        report = drift_check.run([root / "reference_test_half"], [folder], args.release, permutations=args.permutations,
                                 allow_test_release=args.allow_test_release, demo=True, title=period, note=note,
                                 series=SERIES, period=period, cache=cache)
        (out / f"{key}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / f"{key}.html").write_text(drift_check.html_report(report, release_id), encoding="utf-8")
        print(f"{period}: {report['verdict']}")
        weeks.append((key, period, report))
    (out / "index.html").write_text(index_page(rows, release_id, weeks), encoding="utf-8")
    print(f"Open {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
