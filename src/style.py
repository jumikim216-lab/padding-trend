"""공통 그래프 스타일: 모든 그림은 이 모듈을 import 해서 같은 글꼴·색·크기로 그린다."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"

# 품목별 고정 색 (얇은 옷 → 두꺼운 옷 순서, 차가운 색으로 갈수록 두꺼움)
ITEM_COLORS = {
    "트렌치코트": "#C8A165",
    "가디건": "#B5838D",
    "니트": "#E07A5F",
    "코트": "#8D6E63",
    "플리스": "#81B29A",
    "경량패딩": "#4FA3C7",
    "머플러": "#9C89B8",
    "패딩": "#1F4E79",
    "롱패딩": "#0B1F3A",
}
TEMP_COLOR = "#D62828"
GRID_COLOR = "#E5E5E5"


def setup():
    if Path(FONT_PATH).is_file():
        font_manager.fontManager.addfont(FONT_PATH)
        mpl.rcParams["font.family"] = font_manager.FontProperties(fname=FONT_PATH).get_name()
    else:
        installed = {font.name for font in font_manager.fontManager.ttflist}
        preferred = ("Malgun Gothic", "NanumGothic", "Nanum Gothic", "Noto Sans CJK KR", "Noto Sans KR")
        mpl.rcParams["font.family"] = next((name for name in preferred if name in installed), "DejaVu Sans")
    mpl.rcParams.update({
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    })


def save(fig, name):
    """figures/<name>.png 로 저장 (300dpi)."""
    import os
    os.makedirs("figures", exist_ok=True)
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)
