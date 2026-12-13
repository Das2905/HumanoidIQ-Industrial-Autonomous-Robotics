"""Interference check of the gripper CAD: every pair of parts is intersected at the smallest and the largest jaw
opening. The only overlap allowed is the press fit of the screw gear on its knurled seat.

    uv run python tools/check_interference.py      -> results/interference.txt (exit code 1 on a clash)
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from cad import gripper as GR  # noqa: E402

ALLOWED = {("lead_screw", "gear_screw"): "press fit, gear bore 8.8 on the knurled 9.0 seat"}
TOL_MM3 = 0.05


def main():
    G = P.GRIPPER
    lines, clashes = [], 0
    for opening in (G["min_opening"], G["max_opening"]):
        q = opening / 2
        parts = GR.static_parts()
        for side, tag in ((1, "_l"), (-1, "_r")):
            parts.update({k + tag: v for k, v in GR.moving_parts(q, side).items()})
        names = list(parts)
        lines.append(f"opening {opening:.0f} mm ({len(names)} parts, {len(names) * (len(names) - 1) // 2} pairs)")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                v = (parts[names[i]] & parts[names[j]]).volume
                if v <= TOL_MM3:
                    continue
                note = ALLOWED.get((names[i], names[j])) or ALLOWED.get((names[j], names[i]))
                lines.append(f"  {names[i]} / {names[j]}: {v:.2f} mm^3  " + (f"allowed ({note})" if note else "CLASH"))
                clashes += note is None
    lines.append("result: " + ("no clashes" if clashes == 0 else f"{clashes} clashes"))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "interference.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if clashes else 0)


if __name__ == "__main__":
    main()
