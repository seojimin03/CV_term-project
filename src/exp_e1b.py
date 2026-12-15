"""E1b: improving the SIFT descriptor one change at a time (test pairs from test_pairs.py).

Every configuration uses the same frame (set1 frame_000), the same copies (1.5/2/3x down,
15/30/90 deg rotated), the same matcher (ratio 0.8) and no masking of the black corners of the
rotated copies (decided once, same for all rows), so only the switched feature differs.
Besides correct matches / precision, three diagnostics point at the NEXT failure:
  repeat   : fraction of key-points in A with a key-point in B within 2 px after mapping by T
             (detector repeatability: no partner = nothing the descriptor can do)
  ori_err  : median |orientation(B) - orientation(A) - true rotation| over those repeated pairs
  near_miss: fraction of matches that are 2-6 px off (right feature, imprecise position)
"""
import sys, json, pathlib, argparse
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from filters import load_gray
from sift_detect import detect_sift
from sift_desc import describe
from match import match_nn_ratio
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES

DET_KEYS = ("edge_r", "subpixel")

def feats(g, cfg):
    k, _ = detect_sift(g, **{x: cfg[x] for x in DET_KEYS if x in cfg})
    d, idx, ang = describe(g, k, **{x: v for x, v in cfg.items() if x not in DET_KEYS})
    return k[idx, :2], d, ang

def evaluate(cfg, frame="data/set1_e30/frame_000.jpg", ratio=0.8):
    img = load_gray(ROOT / frame)
    xa, da, aa = feats(img, cfg)
    rows = {}
    pairs = [(f"down{f}", downscaled_copy(img, f), 0.0) for f in FACTORS] + \
            [(f"rot{a}", rotated_copy(img, a), float(a)) for a in ANGLES]
    for name, (cp, T), deg in pairs:
        xb, db, ab = feats(cp, cfg)
        m, _ = match_nn_ratio(da, db, ratio)
        ok = correct_matches(xa, xb, m, T)
        p = np.c_[xa, np.ones(len(xa))] @ T.T; q = p[:, :2] / p[:, 2:]
        dist = np.linalg.norm(q[:, None] - xb[None], axis=2)
        nn = dist.argmin(1); rep = dist[np.arange(len(xa)), nn] < 2
        # cv2 rotation by +deg (counter-clockwise on screen) turns image-coordinate angles by -deg
        dang = np.angle(np.exp(1j * (ab[nn[rep]] - aa[rep] + np.radians(deg))))
        e = np.linalg.norm(q[m[:, 0]] - xb[m[:, 1]], axis=1) if len(m) else np.zeros(0)
        rows[name] = {"kp_a": int(len(xa)), "kp_b": int(len(xb)), "matches": int(len(m)),
                      "correct": int(ok.sum()), "precision": float(ok.mean()) if len(ok) else float("nan"),
                      "repeat": float(rep.mean()), "ori_err_deg": float(np.degrees(np.median(np.abs(dang)))) if rep.any() else None,
                      "near_miss": float(np.mean((e >= 2) & (e < 6))) if len(e) else 0.0}
    return rows

def show(name, rows):
    print(f"\n[{name}]")
    print(f"{'pair':<8}{'kpA':>5}{'kpB':>5}{'match':>6}{'corr':>6}{'prec':>6}{'rep':>6}{'oriErr':>7}{'near':>6}")
    for k, r in rows.items():
        oe = f"{r['ori_err_deg']:.1f}" if r["ori_err_deg"] is not None else "-"
        print(f"{k:<8}{r['kp_a']:>5}{r['kp_b']:>5}{r['matches']:>6}{r['correct']:>6}{r['precision']:>6.0%}{r['repeat']:>6.0%}{oe:>7}{r['near_miss']:>6.0%}")
    c = [r["correct"] for r in rows.values()]; p = [r["precision"] for r in rows.values()]
    print(f"{'sum/mean':<8}{'':>16}{sum(c):>6}{np.nanmean(p):>6.0%}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", default="{}"); ap.add_argument("--name", default="run")
    a = ap.parse_args()
    cfg = json.loads(a.cfg); rows = evaluate(cfg); show(a.name, rows)
    out = ROOT / "results/E1b"; out.mkdir(parents=True, exist_ok=True)
    json.dump({"cfg": cfg, "rows": rows}, open(out / f"{a.name}.json", "w"), indent=1)
