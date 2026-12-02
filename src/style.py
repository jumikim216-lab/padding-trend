"""공통 그래프 스타일: 모든 그림은 이 모듈을 import 해서 같은 글꼴·색·크기로 그린다."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 한글 글꼴 후보: macOS → Windows → Linux/Colab(나눔고딕, `apt-get install fonts-nanum`)
FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "C:/Windows/Fonts/malgun.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]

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
    import os
    for path in FONT_CANDIDATES:
        if not os.path.exists(path):
            continue
        try:
            font_manager.fontManager.addfont(path)
            mpl.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
        except Exception:
            pass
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
