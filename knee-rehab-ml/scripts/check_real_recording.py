"""Replay a real two-knee recording (Live brace > Download recording) through the live model, as the page does.

    python scripts/check_real_recording.py RECORDING.csv --parts "2-13:heel_slide,23-33:seated_knee_extension,38-47:sit_to_stand"
        [--model build/live_both/live_both_model.npz] [--out build/real_check]

--parts gives what was done when, in seconds of recorded samples (the recording's row number / 100, as in the
per-second movement printout); everything outside the parts counts as none_detected. Lost Bluetooth samples are
filled exactly as live.js does (straight line, by the board's clock, gaps up to 0.2 s) before the model sees them.

Prints, for each part, the share of 0.1 s guesses that were right (model alone, and as shown with the memory) and
what was said instead; writes a timeline figure to --out (not committed: it is a real person's recording).
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "src"))
from kneeml import live_both as lb  # noqa: E402
from kneeml import live_window as lw  # noqa: E402

MAX_FILL_S = 0.2


def read(path):
    rows = list(csv.reader(open(path, encoding="utf-8")))[7:]
    knees = {}
    for leg, time, lateral in [("left", 2, 3), ("right", 12, 13)]:
        mine = [r for r in rows if len(r) > lateral + 2 and r[time] and all(r[lateral:lateral + 3])]   # rows this board sent
        t = np.array([float(r[time]) / 1000 for r in mine])
        knees[leg] = (t, np.array([[float(x) for x in r[lateral:lateral + 3]] for r in mine]))
    return knees


def even_samples(t, ohms):
    """live.js evenSamples: fill lost 10 ms samples by a straight line; drop repeated or backwards ones."""
    out_t, out_o = [t[0]], [ohms[0]]
    for x, o in zip(t[1:], ohms[1:]):
        steps = round((x - out_t[-1]) / 0.01)
        if steps < 1:
            continue
        if 1 < steps and steps * 0.01 <= MAX_FILL_S + 1e-9:
            for k in range(1, steps):
                out_t.append(out_t[-1] + 0.01)
                out_o.append(out_o[-1] + (o - out_o[-1]) / (steps - k + 1))
        out_t.append(x)
        out_o.append(o)
    return np.array(out_t), np.array(out_o)


def replay(model, knees):
    live = lb.LiveBoth(model)
    filled = {leg: even_samples(*knees[leg]) for leg in knees}
    guesses = []
    n = min(len(f[0]) for f in filled.values())
    for k in range(0, n, 8):
        for leg in ("left", "right"):
            guesses += live.push(leg, filled[leg][0][k:k + 8], filled[leg][1][k:k + 8])
    return guesses, {leg: len(filled[leg][0]) - len(knees[leg][0]) for leg in knees}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--parts", required=True)
    parser.add_argument("--model", type=Path, default=PKG / "build" / "live_both" / "live_both_model.npz")
    parser.add_argument("--out", type=Path, default=PKG / "build" / "real_check")
    args = parser.parse_args()
    knees = read(args.recording)
    model = lw.ForestArrays.load(args.model)
    guesses, filled = replay(model, knees)
    t_left = knees["left"][0]
    # Parts are given in recorded-sample seconds; convert to the left board's clock, which the guesses carry.
    parts = []
    for item in args.parts.split(","):
        span, label = item.split(":")
        a, b = (float(x) for x in span.split("-"))
        parts.append((t_left[min(int(a * 100), len(t_left) - 1)], t_left[min(int(b * 100), len(t_left) - 1)], label.strip()))
    times = np.array([g["time"] for g in guesses])
    truth = np.full(len(guesses), "none_detected", dtype=object)
    for a, b, label in parts:
        truth[(times >= a) & (times <= b)] = label
    print(f"{args.recording.name}: {len(guesses)} guesses; lost samples filled: {filled}")
    print(f"model: {args.model.name}, memory {model.meta.get('memory')}")
    for name, key in [("model alone", "model_label"), ("shown (with memory)", "label")]:
        said = np.array([g[key] for g in guesses], dtype=object)
        print(f"  {name}: right on {np.mean(said == truth):.0%} of all guesses")
        for label in ["heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"]:
            m = truth == label
            if m.any():
                other = Counter(said[m & (said != truth)]).most_common(2)
                print(f"    {label:22s} right {np.mean(said[m] == label):4.0%}   otherwise: "
                      + ", ".join(f"{k} {v / m.sum():.0%}" for k, v in other))
    figure(knees, guesses, truth, args.out, args.recording.stem + "_" + args.model.stem)


def figure(knees, guesses, truth, out, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"heel_slide": "#257de0", "seated_knee_extension": "#f47230", "sit_to_stand": "#00b894",
               "none_detected": "#c8c8c8"}
    out.mkdir(parents=True, exist_ok=True)
    t0 = knees["left"][0][0]
    fig, axes = plt.subplots(5, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 2, 0.5, 0.5, 0.5]})
    for ax, leg in zip(axes[:2], ("left", "right")):
        t, ohms = knees[leg]
        z = 100 * (ohms / np.median(ohms[:100], axis=0) - 1)
        for c, ls in zip(range(3), ["-", "--", ":"]):
            ax.plot(t - knees[leg][0][0], z[:, c], color="#191919", lw=0.8, ls=ls)
        ax.set_ylabel(f"{leg} knee\n% change")
    times = np.array([g["time"] for g in guesses]) - t0
    for ax, labels, title in [(axes[2], truth, "Done"), (axes[3], np.array([g["model_label"] for g in guesses]), "Model"),
                              (axes[4], np.array([g["label"] for g in guesses]), "Shown")]:
        for c, colour in colours.items():
            if np.any(labels == c):
                ax.fill_between(times, 0, 1, where=labels == c, color=colour, step="post", lw=0)
        ax.set_yticks([])
        ax.set_ylabel(title, rotation=0, ha="right", va="center")
    axes[-1].set_xlabel("Time (s, left board clock)")
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)
    print(f"figure: {out / (name + '.png')}")


if __name__ == "__main__":
    main()
