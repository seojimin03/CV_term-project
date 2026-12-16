"""README용 Set 1 vs Set 2 파노라마 비교 그림. results/의 저장된 파노라마와 E7(every30)·E9 json에서만 만든다.
python tools/make_readme_compare.py  ->  results/report_figs/readme_set1_vs_set2.png"""
import json, pathlib
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"; FIG = R / "report_figs"; FIG.mkdir(exist_ok=True)
C1, C2, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"  # make_tables.py와 같은 색

def _korean_font():
    for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                 "/System/Library/Fonts/Supplemental/AppleGothic.ttf"):
        if pathlib.Path(path).exists():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    return "sans-serif"
plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False, "font.size": 8, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight", "axes.titlesize": 8.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})

def img(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

def crop(path):
    im = img(path); ys, xs = np.nonzero(im.max(2) > 0)
    return im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

s1 = json.load(open(R / "E7.json"))["every30"]["pairs_detail"]
s2 = json.load(open(R / "E9.json"))["pairs"]
r1 = [p["inlier_ratio"] * 100 for p in s1]; r2 = [p["inlier_ratio"] * 100 for p in s2]

fig = plt.figure(figsize=(7.4, 6.6))
gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.0, 0.9])
a = fig.add_subplot(gs[0]); a.imshow(crop(R / "panorama_set1_final.png")); a.axis("off")
a.set_title(f"(a) Set 1: 제자리 회전 약 72°, {len(s1) + 1}장. 이음매가 거의 보이지 않음")
a = fig.add_subplot(gs[1]); a.imshow(crop(R / "E9_panorama_set2.jpg")); a.axis("off")
a.set_title(f"(b) Set 2: 옆으로 이동, {len(s2) + 1}장. 가까운 카트·모니터가 번지고 비틀림 (시차)")
a = fig.add_subplot(gs[2])
a.plot(range(len(r1)), r1, color=C1, lw=2, marker="o", ms=3, label=f"Set 1 (평균 {np.mean(r1):.0f}%)")
a.plot(range(len(r2)), r2, color=C2, lw=2, marker="o", ms=3, label=f"Set 2 (평균 {np.mean(r2):.0f}%)")
a.set_ylim(0, 100); a.set_xlabel("쌍 번호 (i → i+1)", fontsize=7, color=INK2)
a.set_title("(c) 인접 쌍 RANSAC inlier 비율 (%)"); a.legend(loc="lower left", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "readme_set1_vs_set2.png", dpi=150); plt.close(fig)
print("ok", FIG / "readme_set1_vs_set2.png")
