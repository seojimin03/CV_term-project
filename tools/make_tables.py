"""Figures and tables for the report, built only from results/*.json and saved images.
python tools/make_tables.py  ->  results/report_figs/*.png, results/tables/*.md"""
import json, pathlib
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"; FIG = R / "report_figs"; TAB = R / "tables"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
J = lambda n: json.load(open(R / f"{n}.json"))
C1, C2, C3 = "#257de0", "#f47230", "#00b894"          # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
from matplotlib import font_manager
def _korean_font():
    """Korean-capable font: Noto CJK on Linux, Apple SD Gothic Neo / AppleGothic on macOS."""
    for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                 "/System/Library/Fonts/Supplemental/AppleGothic.ttf"):
        if pathlib.Path(path).exists():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    return "sans-serif"
plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False, "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 8.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})

def img(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

def table(name, header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    s += "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)
    open(TAB / f"{name}.md", "w").write(s)

def bars(ax, labels, series, names, colors, fmt="{:.0f}", log=False):
    n = len(series); w = 0.8 / n; x = np.arange(len(labels))
    for k, (vals, nm, c) in enumerate(zip(series, names, colors)):
        b = ax.bar(x + (k - (n - 1) / 2) * w, vals, w * 0.92, color=c, label=nm)
        for xi, v in zip(x + (k - (n - 1) / 2) * w, vals):
            ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, labels)
    if log: ax.set_yscale("log")
    ax.grid(axis="x", visible=False)

# ---------------- Fig 1: data ----------------
def fig_data():
    f1 = sorted((ROOT / "data/set1_e30").glob("frame_*.jpg")); f2 = sorted((ROOT / "data/set2_e30").glob("frame_*.jpg"))
    pick1 = [f1[i] for i in (0, 5, 11, 16)]; pick2 = [f2[i] for i in (0, 8, 15, 23)]
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 2.2))
    for ax, f in zip(axs.ravel(), pick1 + pick2):
        ax.imshow(img(f)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(f"{'Set 1' if f in pick1 else 'Set 2'}  {f.stem}", fontsize=6.5, fontweight="normal")
    fig.savefig(FIG / "fig1_data.png"); plt.close(fig)

# ---------------- Fig 2: final panorama (crop to content) ----------------
def fig_pano():
    for name, src in (("fig2_panorama_set1", R / "panorama_set1_final.png"),):
        im = cv2.imread(str(src)); m = im.max(2) > 0
        ys, xs = np.nonzero(m); im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        s = 2400 / im.shape[1]; im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(FIG / f"{name}.png"), im)

# ---------------- E1a + E1b ----------------
def fig_e1():
    a = J("E1a"); b = json.load(open(R / "E1b/summary.json"))
    labels = ["인접 쌍\n(평균/쌍)", "축소 1.5×", "축소 2×", "축소 3×"]
    def vals(d): return [d["adjacent_mean"]["correct"]] + [d["downscaled"][k]["correct"] for k in ("down1.5", "down2.0", "down3.0")]
    def prec(d): return [d["adjacent_mean"]["precision"]] + [d["downscaled"][k]["precision"] for k in ("down1.5", "down2.0", "down3.0")]
    table("E1a", ["조건", "Harris correct", "Harris precision", "SIFT correct", "SIFT precision"],
          [[l.replace("\n", " "), f"{h:.1f}", f"{hp:.0%}", f"{s:.1f}", f"{sp:.0%}"] for l, h, hp, s, sp in
           zip(labels, vals(a["harris"]), prec(a["harris"]), vals(a["sift"]), prec(a["sift"]))])
    steps = list(b["steps"].items())
    sl = ["B0\n강의", "B1\n+에지", "B2\n+서브픽셀", "B3\n+방향", "B4\n+σ창", "B5\n+보조방향"]
    abl = list(b["ablation"].items()); rej = list(b["rejected"].items())
    table("E1b_steps", ["단계", "correct 합", "precision 평균"] + list(steps[0][1]["per_pair"]),
          [[n, v["correct_sum"], f"{v['precision_mean']:.0%}"] + [f"{c}/{p:.0%}" for c, p in v["per_pair"].values()] for n, v in steps])
    table("E1b_ablation", ["구성", "correct 합", "precision 평균"],
          [[n, v["correct_sum"], f"{v['precision_mean']:.0%}"] for n, v in steps[-1:] + abl + rej])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.0), gridspec_kw={"width_ratios": [1.2, 1.3, 1.3]})
    bars(axs[0], labels, [vals(a["harris"]), vals(a["sift"])], ["Harris", "SIFT"], [C1, C2])
    axs[0].set_title("(a) E1a correct matches"); axs[0].legend(fontsize=6.5); axs[0].tick_params(axis="x", labelsize=6)
    cs = [v["correct_sum"] for _, v in steps]; ps = [v["precision_mean"] * 100 for _, v in steps]
    axs[1].bar(range(6), cs, 0.6, color=C1)
    for i, v in enumerate(cs): axs[1].text(i, v, str(v), ha="center", va="bottom", fontsize=6.5)
    axs[1].set_xticks(range(6), sl, fontsize=5.8); axs[1].set_title("(b) E1b correct 합 (쌍 6개)"); axs[1].grid(axis="x", visible=False)
    axs[2].plot(range(6), ps, color=C2, lw=2, marker="o", ms=4)
    for i, v in enumerate(ps): axs[2].text(i, v + 2, f"{v:.0f}", ha="center", fontsize=6.5)
    axs[2].set_xticks(range(6), sl, fontsize=5.8); axs[2].set_ylim(0, 100); axs[2].set_title("(c) E1b precision 평균 (%)")
    fig.savefig(FIG / "fig3_E1.png"); plt.close(fig)

# ---------------- E2 E3 E4 ----------------
def fig_e234():
    e2, e3, e4 = J("E2"), J("E3"), J("E4")
    ks = ["off", "0.6", "0.75", "0.9"]
    table("E2", ["ratio", "매치 수", "inlier 수", "inlier 비율", "최소 inlier 비율", "필요 반복(p=0.99)"],
          [[k, f"{e2[k]['mean']['matches']:.0f}", f"{e2[k]['mean']['inliers']:.0f}", f"{e2[k]['mean']['inlier_ratio']:.0%}",
            f"{e2[k]['min_inlier_ratio']:.0%}", f"{e2[k]['mean']['iters_needed_p99']:.1f}"] for k in ks])
    c3 = ["4pt_norm", "refit_norm", "4pt_raw", "refit_raw"]
    table("E3", ["조건", "평균 (px)", "중앙값", "최대"], [[k, f"{e3[k]['mean']:.2f}", f"{e3[k]['median']:.2f}", f"{e3[k]['max']:.2f}"] for k in c3])
    rows = []
    for it in (20, 100, 500):
        for t in (1, 3, 10):
            m = e4[f"iter{it}_tau{t}"]["mean"]
            rows.append([it, t, f"{m['inliers_mean']:.1f} ± {m['inliers_std']:.2f}", f"{m['at_tau3_mean']:.1f} ± {m['at_tau3_std']:.2f}"])
    table("E4", ["반복", "τ (px)", "inlier (자기 τ)", "inlier (τ=3으로 다시 셈)"], rows)
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 1.9))
    bars(axs[0], ks, [[e2[k]["mean"]["inlier_ratio"] * 100 for k in ks]], ["inlier 비율"], [C1])
    axs[0].set_title("(a) E2 inlier 비율 (%)"); axs[0].set_xlabel("ratio", fontsize=6.5)
    bars(axs[1], ks, [[e2[k]["mean"]["iters_needed_p99"] for k in ks]], ["필요 반복"], [C1], fmt="{:.0f}")
    axs[1].set_title("(b) E2 필요 반복 (p=0.99)"); axs[1].set_xlabel("ratio", fontsize=6.5)
    bars(axs[2], ["4점", "refit"], [[e3["4pt_norm"]["mean"], e3["refit_norm"]["mean"]], [e3["4pt_raw"]["mean"], e3["refit_raw"]["mean"]]],
         ["정규화 O", "정규화 X"], [C1, C2], fmt="{:.2f}")
    axs[2].set_title("(c) E3 체크포인트 오차 (px)"); axs[2].legend(fontsize=6)
    for t, c in zip((1, 3, 10), (C1, C2, C3)):
        axs[3].plot([20, 100, 500], [e4[f"iter{it}_tau{t}"]["mean"]["at_tau3_std"] for it in (20, 100, 500)], color=c, lw=2, marker="o", ms=4, label=f"τ={t}")
    axs[3].set_xscale("log"); axs[3].set_xticks([20, 100, 500], ["20", "100", "500"]); axs[3].minorticks_off()
    axs[3].set_title("(d) E4 10회 표준편차"); axs[3].set_xlabel("반복 횟수", fontsize=6.5); axs[3].legend(fontsize=6)
    fig.savefig(FIG / "fig4_E2_E3_E4.png"); plt.close(fig)

# ---------------- E5 E6 ----------------
def fig_e56():
    e5, e6 = J("E5"), J("E6")
    n = len(e5["forward_nearest"]["holes_per_frame"])
    table("E5", ["방식", "hole 합"], [[k, f"{e5[k]['holes_total']:,}"] for k in ("inverse_nearest", "inverse_bilinear", "forward_nearest", "forward_bilinear")])
    keys = ["band0", "band10", "band50", "band200", "whole"]; lab = ["0", "10", "50", "200", "전체"]
    table("E6", ["밴드 폭", "seam 단차", "ghosting", "겹침 |I1−I2|"], [[l, f"{e6[k]['seam_step_mean']:.4f}", f"{e6[k]['ghost_mean']:.4f}", f"{e6[k]['misalign_mean']:.4f}"] for k, l in zip(keys, lab)])
    fig = plt.figure(figsize=(7.4, 3.6)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0, :2])
    for k, c, nm in (("forward_nearest", C2, "forward nearest"), ("forward_bilinear", C1, "forward bilinear")):
        v = np.array(e5[k]["holes_per_frame"], float); v[v == 0] = np.nan
        ax.plot(range(n), v, color=c, lw=2, marker="o", ms=3, label=nm)
    ax.set_yscale("log"); ax.set_xlabel("프레임 번호 (기준 = 8)", fontsize=6.5); ax.legend(fontsize=6)
    ax.set_title("(a) E5 프레임별 hole 수 (inverse는 모두 0)")
    ax2 = fig.add_subplot(gs[0, 2:]); ax2.imshow(img(R / "figs/E5_last_frame_forward_nearest_vs_inverse_bilinear.png"))
    ax2.set_title("(b) 마지막 프레임: forward nearest | inverse bilinear"); ax2.axis("off")
    # E6 crops around the near seat (largest misalignment)
    imgs = [img(R / f"E6_panorama_{k}.jpg") for k in ("band0", "whole")]
    # crop where the two blends differ most (= where misaligned content is mixed): ghosting shows there
    dif = cv2.GaussianBlur(np.abs(imgs[0].astype(np.float32) - imgs[1].astype(np.float32)).mean(2), (0, 0), 25)   # figure only
    cy, cx = np.unravel_index(np.argmax(dif), dif.shape)
    H, W = imgs[0].shape[:2]; cy = int(np.clip(cy, 120, H - 120)); cx = int(np.clip(cx, 170, W - 170))
    for i, (im, t) in enumerate(zip(imgs, ("(c) E6 hard seam (폭 0)", "(d) E6 겹침 전체"))):
        a = fig.add_subplot(gs[1, i]); a.imshow(im[cy - 120:cy + 120, cx - 170:cx + 170]); a.set_title(t); a.axis("off")
    a = fig.add_subplot(gs[1, 2]); a.plot(lab, [e6[k]["seam_step_mean"] for k in keys], color=C1, lw=2, marker="o", ms=4)
    a.set_title("(e) seam 단차"); a.set_xlabel("밴드 폭 (px)", fontsize=6.5)
    a = fig.add_subplot(gs[1, 3]); a.plot(lab, [e6[k]["ghost_mean"] for k in keys], color=C2, lw=2, marker="o", ms=4)
    a.set_title("(f) ghosting"); a.set_xlabel("밴드 폭 (px)", fontsize=6.5)
    fig.tight_layout(); fig.savefig(FIG / "fig5_E5_E6.png"); plt.close(fig)

# ---------------- E7 E8 ----------------
def fig_e78():
    e7, e8 = J("E7"), J("E8")
    ns = [5, 15, 30, 60]; d = [e7[f"every{n}"] for n in ns]
    table("E7", ["간격", "프레임", "기준→끝 H 곱", "inlier/쌍", "최소 inlier", "drift 첫 프레임 (px)", "drift 마지막 프레임 (px)"],
          [[n, x["frames"], x["products_ref_to_end"], f"{x['inliers_mean']:.1f}", x["inliers_min"], f"{x['drift_vs_every5_first_px']:.2f}", f"{x['drift_vs_every5_last_px']:.2f}"] for n, x in zip(ns, d)])
    rows = []
    for nm in ("first", "middle"):
        x = e8[nm]; fin = [s for s in x["stretch"] if s is not None]
        rows.append([nm, x["ref"], f"{x['canvas'][0]}×{x['canvas'][1]}", f"{max(fin):.2f}", len(x["dropped"]), x["dropped"]])
    table("E8", ["기준", "기준 프레임", "캔버스", "최대 stretch", "투영 불가 프레임 수", "목록"], rows)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.0))
    axs[0].plot([str(n) for n in ns], [x["inliers_mean"] for x in d], color=C1, lw=2, marker="o", ms=4)
    axs[0].set_title("(a) E7 inlier / 쌍"); axs[0].set_xlabel("프레임 간격", fontsize=6.5)
    axs[1].plot([str(n) for n in ns], [x["drift_vs_every5_last_px"] for x in d], color=C2, lw=2, marker="o", ms=4, label="마지막 프레임")
    axs[1].plot([str(n) for n in ns], [x["drift_vs_every5_first_px"] for x in d], color=C1, lw=2, marker="o", ms=4, label="첫 프레임")
    axs[1].set_title("(b) E7 every 5 대비 drift (px)"); axs[1].set_xlabel("프레임 간격", fontsize=6.5); axs[1].legend(fontsize=6)
    for nm, c, lb in (("middle", C1, "중간 기준"), ("first", C2, "첫 프레임 기준")):
        th = np.array(e8[nm]["theta_deg"]); st = np.array([np.nan if s is None else s for s in e8[nm]["stretch"]])
        axs[2].plot(th, st, color=c, lw=0, marker="o", ms=4, label=lb)
    t = np.linspace(0, 60, 100); axs[2].plot(t, 1 / np.cos(np.radians(t)) ** 3, color=INK2, lw=1.2, ls="--", label="1/cos³θ")
    axs[2].set_yscale("log"); axs[2].set_xlabel("기준과의 회전각 θ (°)", fontsize=6.5); axs[2].legend(fontsize=6)
    axs[2].set_title("(c) E8 면적 stretch")
    fig.savefig(FIG / "fig6_E7_E8.png"); plt.close(fig)

# ---------------- E9 ----------------
def fig_e9():
    e9 = J("E9"); st = e9["pairs"]
    table("E9", ["쌍", "매치", "inlier", "inlier 비율", "RANSAC 반복"], [[s["pair"], s["matches"], s["inliers"], f"{s['inlier_ratio']:.0%}", s["ransac_iters"]] for s in st])
    fig = plt.figure(figsize=(7.4, 3.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    a = fig.add_subplot(gs[0, :]); im = img(R / "E9_panorama_set2.jpg"); m = im.max(2) > 0; ys, xs = np.nonzero(m)
    a.imshow(im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]); a.axis("off"); a.set_title("(a) E9 Set 2 파노라마 (같은 파이프라인)")
    a = fig.add_subplot(gs[1, 0]); x = np.arange(len(st))
    a.axvspan(3.5, 15.5, color="#efefef", lw=0); a.text(9.5, 72, "카트가 보이는 구간", ha="center", fontsize=6.5, color=INK2)
    a.plot(x, [s["inlier_ratio"] * 100 for s in st], color=C1, lw=2, marker="o", ms=3)
    a.set_ylim(0, 80); a.set_xlabel("쌍 번호 (i → i+1)", fontsize=6.5); a.set_title("(b) inlier 비율 (%)")
    a = fig.add_subplot(gs[1, 1]); a.imshow(img(R / "figs/E9_inliers_pair08.jpg")); a.axis("off"); a.set_title("(c) 쌍 8-9: 초록 inlier, 빨강 outlier")
    fig.tight_layout(); fig.savefig(FIG / "fig7_E9.png"); plt.close(fig)

for f in (fig_data, fig_pano, fig_e1, fig_e234, fig_e56, fig_e78, fig_e9):
    f(); print("ok", f.__name__)
