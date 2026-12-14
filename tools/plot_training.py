"""Training curves of the three learned parts (Sim), from the histories the training scripts saved:
PartNet (results/vision_offline.json), InspectNet (results/inspect_offline.json), the SAC grasp policy
(results/rl_training.json). Writes docs/images/training_curves.png.

    uv run python tools/plot_training.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE, INK, GRID = "#2a6fdb", "#d9822b", "#333333", "#e6e6e6"


def load(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return json.load(f)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=INK); ax.set_ylabel(ylabel, fontsize=9, color=INK)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(labelsize=8.5, colors=INK)


def best_marker(ax, x, y, text, dy=0):
    ax.plot([x], [y], "o", ms=6, color=INK, zorder=5)
    ax.annotate(text, (x, y), xytext=(6, 6 + dy), textcoords="offset points", fontsize=8.5, color=INK)


def main():
    v, ins, rl = load("vision_offline.json"), load("inspect_offline.json"), load("rl_training.json")
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True)
    fig.suptitle("HumanoidIQ: training curves (Sim, validation data the networks were not trained on)", fontsize=12,
                 color=INK, x=0.01, ha="left")

    h = v["history"]; ep = [r["epoch"] for r in h]; b = v["best_epoch"]
    ax = axs[0, 0]
    ax.plot(ep, [100 * r["val_acc"] for r in h], color=BLUE, lw=2)
    best_marker(ax, b, 100 * h[b - 1]["val_acc"], f"kept: epoch {b}", dy=-22)
    style(ax, "PartNet (head camera): which part is it?", "epoch", "class correct, %")

    ax = axs[0, 1]
    ax.plot(ep, [r["val_mm"] for r in h], color=BLUE, lw=2)
    best_marker(ax, b, h[b - 1]["val_mm"], f"kept: epoch {b}, {h[b - 1]['val_mm']:.1f} mm")
    ax.set_ylim(bottom=0)
    style(ax, "PartNet: where is its centre?", "epoch", "median centre error, mm")

    h = ins["history"]; ep = [r["epoch"] for r in h]; b = ins["best_epoch"]
    ax = axs[1, 0]
    ax.plot(ep, [100 * r["val_recall"] for r in h], color=BLUE, lw=2)
    ax.plot(ep, [100 * r["val_false_reject"] for r in h], color=ORANGE, lw=2)
    ax.text(7, 80, "defective parts caught", fontsize=8.5, color=INK)
    ax.annotate("good parts rejected (the threshold is set for at most 1 %)", (ep[-1], 100 * h[-1]["val_false_reject"]),
                xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    best_marker(ax, b, 100 * h[b - 1]["val_recall"], f"kept: epoch {b}", dy=-24)
    ax.set_ylim(-3, 103)
    style(ax, "InspectNet (wrist camera): is it defective?", "epoch", "%")

    c = rl["curve"]; st = [r["steps"] / 1000 for r in c]
    ax = axs[1, 1]
    ax.plot(st, [100 * r["eval_success"] for r in c], color=BLUE, lw=2, marker="o", ms=4)
    ax.annotate("behaviour cloning only", (0, 100 * c[0]["eval_success"]), xytext=(6, -14),
                textcoords="offset points", fontsize=8.5, color=INK)
    ax.annotate("first SAC updates", (st[1], 100 * c[1]["eval_success"]), xytext=(8, 12),
                textcoords="offset points", fontsize=8.5, color=INK)
    best = max(r["eval_success"] for r in c)
    k = next(i for i, r in enumerate(c) if r["eval_success"] >= best)        # the first best test is the one kept
    best_marker(ax, st[k], 100 * best, f"kept: {st[k]:.0f}k steps ({100 * best:.0f} %)", dy=-24)
    ax.set_ylim(min(50, 100 * min(r["eval_success"] for r in c)) - 3, 103)
    style(ax, "SAC grasp policy: grasps that hold after the lift", "training steps (thousands)",
          f"success, % ({200} test episodes)")

    out = os.path.join(ROOT, "docs", "images", "training_curves.png")
    fig.savefig(out, dpi=140)
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
