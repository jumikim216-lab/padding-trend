"""src/viz 공통: 경로 설정, 스타일, 순서도(표준 기호) 그리기 도구."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # style.save() writes to figures/ relative to cwd

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch  # noqa: E402

import style  # noqa: E402

style.setup()
PROC = ROOT / "data" / "processed"

# 순서도 색 (기호 종류별로 연한 채움 + 진한 테두리)
INK = "#222222"
FILL = {
    "terminal": "#E8EEF5",
    "io": "#FFF4E0",
    "process": "#FFFFFF",
    "decision": "#EAF5EC",
    "note": "#F6F6F6",
}
EDGE = {
    "terminal": "#1F4E79",
    "io": "#C07A00",
    "process": "#333333",
    "decision": "#2E7D32",
    "note": "#999999",
}
YES = "#2E7D32"
NO = "#C62828"


class Flow:
    """cm 단위 좌표계(위→아래로 y 증가)로 순서도를 그린다. figsize도 cm 기준."""

    def __init__(self, width_cm, height_cm, fs=8.5):
        self.W, self.H, self.fs = width_cm, height_cm, fs
        self.fig = plt.figure(figsize=(width_cm / 2.54, height_cm / 2.54))
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width_cm)
        ax.set_ylim(height_cm, 0)
        ax.set_aspect("equal")
        ax.axis("off")
        self.ax = ax
        self.nodes = {}

    # ---------------------------------------------------------------- shapes
    def _text(self, x, y, text, fs=None, weight="normal", color=INK):
        self.ax.text(x, y, text, ha="center", va="center", fontsize=fs or self.fs,
                     fontweight=weight, color=color, linespacing=1.35, zorder=5)

    def node(self, key, kind, x, y, w, h, text, fs=None, weight="normal", lw=1.1):
        ax = self.ax
        fc, ec = FILL[kind], EDGE[kind]
        if kind == "terminal":
            p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                               boxstyle=f"round,pad=0,rounding_size={h / 2}",
                               fc=fc, ec=ec, lw=lw + 0.3, zorder=3)
        elif kind in ("process", "note"):
            p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="square,pad=0",
                               fc=fc, ec=ec, lw=lw, zorder=3,
                               ls="--" if kind == "note" else "-")
        elif kind == "io":
            s = h * 0.32  # 기울기
            p = Polygon([(x - w / 2 + s, y - h / 2), (x + w / 2 + s, y - h / 2),
                         (x + w / 2 - s, y + h / 2), (x - w / 2 - s, y + h / 2)],
                        closed=True, fc=fc, ec=ec, lw=lw, zorder=3)
        elif kind == "decision":
            p = Polygon([(x, y - h / 2), (x + w / 2, y), (x, y + h / 2), (x - w / 2, y)],
                        closed=True, fc=fc, ec=ec, lw=lw + 0.2, zorder=3)
        else:
            raise ValueError(kind)
        ax.add_patch(p)
        self._text(x, y, text, fs=fs, weight=weight)
        self.nodes[key] = (x, y, w, h, kind)
        return key

    # ports: top / bottom / left / right
    def port(self, key, side):
        x, y, w, h, kind = self.nodes[key]
        if side == "t":
            return (x, y - h / 2)
        if side == "b":
            return (x, y + h / 2)
        if side == "l":
            return (x - w / 2 + (h * 0.0 if kind != "io" else 0), y)
        if side == "r":
            return (x + w / 2, y)
        raise ValueError(side)

    def arrow(self, pts, label=None, label_at=0, label_dx=0.18, label_dy=-0.18,
              color=INK, lcolor=None, ha="left", head=True, lw=1.0):
        """pts: 꺾은선 좌표 목록 (마지막 구간에 화살촉)."""
        ax = self.ax
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=2,
                    solid_capstyle="round")
        a, b = pts[-2], pts[-1]
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>" if head else "-",
                                     mutation_scale=9, color=color, lw=lw,
                                     shrinkA=0, shrinkB=0, zorder=2))
        if label:
            lx, ly = pts[label_at]
            ax.text(lx + label_dx, ly + label_dy, label, fontsize=self.fs - 0.5,
                    color=lcolor or color, fontweight="bold", ha=ha, va="center", zorder=6)

    def save(self, name):
        style.save(self.fig, name)
