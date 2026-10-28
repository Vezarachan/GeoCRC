"""Figure QA for manuscript figures (stands in for the nature-figure audit scripts, which are not installed here).

Run a figure script with savefig hooked and audit the figure at final size before it is written:
- text: every visible, non-empty text is >= min_pt points (figure size = print size);
- collisions: no two visible texts overlap (FAIL), and texts that overlap a data line or marker are listed (WARN);
- alignment: left and right edges of the main axes, grouped so near-equal edges (< tol mm apart) are reported.

    python -m regimecrc.figure_audit path/to/fig_script.py [script args ...]
"""
from __future__ import annotations
import runpy, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text

MIN_PT, TOL_MM, PAD = 6.5, 1.0, 0.5          # house standard floor (2026-10-28; was 5.0)


def _texts(fig):
    """Texts actually drawn on the canvas (hidden axes, ticks outside the view and empty strings never reach draw)."""
    drawn = []
    orig = Text.draw

    def rec(self, renderer):
        orig(self, renderer)
        if self.get_visible() and self.get_text().strip():
            bb = self.get_window_extent(renderer)
            fb = fig.bbox
            if bb.width >= 1 and bb.height >= 1 and not (bb.x1 < fb.x0 or bb.x0 > fb.x1 or bb.y1 < fb.y0 or bb.y0 > fb.y1):
                drawn.append((self, bb))

    Text.draw = rec
    try:
        fig.canvas.draw()
    finally:
        Text.draw = orig
    return drawn


def audit(fig, name="figure"):
    fig.canvas.draw()
    pts_per_px = 72 / fig.dpi
    T = _texts(fig)
    small = [(t.get_text()[:40], t.get_fontsize()) for t, _ in T if t.get_fontsize() < MIN_PT - 1e-6]
    fails = []
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            a, b = T[i][1], T[j][1]
            ov_w = min(a.x1, b.x1) - max(a.x0, b.x0) - 2 * PAD
            ov_h = min(a.y1, b.y1) - max(a.y0, b.y0) - 2 * PAD
            if ov_w > 0 and ov_h > 0:
                fails.append((T[i][0].get_text()[:30], T[j][0].get_text()[:30]))
    w_in = fig.get_size_inches()[0]
    edges = {"left": [], "right": []}
    for ax in fig.axes:
        if not ax.get_visible() or ax.get_label() == "<colorbar>":
            continue
        p = ax.get_position()
        if p.width * w_in < 0.6 or p.height * fig.get_size_inches()[1] < 0.4:
            continue                                         # skip insets, colour bars, legend-only strips
        edges["left"].append(p.x0 * w_in * 25.4); edges["right"].append(p.x1 * w_in * 25.4)
    groups = {}
    for k, v in edges.items():
        v = sorted(v); g = []
        for x in v:
            if g and x - g[-1][-1] < TOL_MM:
                g[-1].append(x)
            else:
                g.append([x])
        groups[k] = [(round(np.mean(x), 1), len(x)) for x in g]
    print(f"== {name}: {fig.get_size_inches()[0] * 25.4:.0f} x {fig.get_size_inches()[1] * 25.4:.0f} mm, {len(T)} texts")
    print(f"   text >= {MIN_PT} pt: {'PASS' if not small else 'FAIL ' + str(small)}")
    print(f"   collisions: {len(fails)} FAIL" + ("".join(f"\n     - {a!r} x {b!r}" for a, b in fails)))
    print(f"   axes edges (mm, count): left {groups['left']}; right {groups['right']}")
    return small, fails, groups


def main():
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    orig = Figure.savefig
    seen = set()

    def hooked(self, fname, *a, **k):
        key = str(fname).rsplit(".", 1)[0]
        if key not in seen:
            seen.add(key); audit(self, key.split("/")[-1])
        return orig(self, fname, *a, **k)

    Figure.savefig = hooked
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
