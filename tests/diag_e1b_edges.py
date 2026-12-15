"""E1b-1 진단: 테스트 쌍에서 baseline SIFT의 실패가 에지성 키포인트에서 나오는가?

에지성은 키포인트 위치의 DoG에 Lowe의 Hessian ratio를 적용해 판단한다: tr^2/det > (r+1)^2/r, r=10
(Lowe 2004, 4.1절). 여기서는 측정만 하며, baseline 검출기는 이런 점을 제거하지 않는다.
"""
import sys, pathlib, json
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from filters import load_gray
from sift_detect import detect_sift, build_scale_space, build_dog
from sift_desc import describe
from match import match_nn_ratio
from test_pairs import downscaled_copy, rotated_copy, FACTORS, ANGLES

def edgeness(img, k):
    dogs = build_dog(build_scale_space(img)); r = []
    for x, y, s, o, l in k:
        D = dogs[int(o)][int(l)]; xi, yi = int(x / 2 ** o), int(y / 2 ** o)
        dxx = D[yi, xi + 1] + D[yi, xi - 1] - 2 * D[yi, xi]; dyy = D[yi + 1, xi] + D[yi - 1, xi] - 2 * D[yi, xi]
        dxy = (D[yi + 1, xi + 1] - D[yi + 1, xi - 1] - D[yi - 1, xi + 1] + D[yi - 1, xi - 1]) / 4
        tr, det = dxx + dyy, dxx * dyy - dxy * dxy
        r.append(tr * tr / det if det > 0 else np.inf)
    return np.array(r)

img = load_gray(ROOT / "data/set1_e30/frame_000.jpg")
ka, _ = detect_sift(img); da, ia, _ = describe(img, ka); ka = ka[ia]; ea = edgeness(img, ka)
thr = (10 + 1) ** 2 / 10
res = {"frame": "set1_e30/frame_000.jpg", "edge_like_fraction": float(np.mean(ea > thr)), "pairs": {}}
print(f"edge-like key-points: {res['edge_like_fraction']:.0%}")
for name, (cp, T) in [(f"down{f}", downscaled_copy(img, f)) for f in FACTORS] + [(f"rot{a}", rotated_copy(img, a)) for a in ANGLES]:
    kb, _ = detect_sift(cp); db, ib, _ = describe(cp, kb); kb = kb[ib]
    m, _ = match_nn_ratio(da, db, 0.8)
    p = np.c_[ka[m[:, 0], :2], np.ones(len(m))] @ T.T; q = p[:, :2] / p[:, 2:]
    ok = np.linalg.norm(q - kb[m[:, 1], :2], axis=1) < 2; edge = ea[m[:, 0]] > thr
    row = {"edge_n": int(edge.sum()), "edge_prec": float(ok[edge].mean()) if edge.any() else None,
           "corner_n": int((~edge).sum()), "corner_prec": float(ok[~edge].mean()) if (~edge).any() else None}
    res["pairs"][name] = row
    print(f"{name:<8} edge-like n={row['edge_n']:>3} prec {row['edge_prec']:.0%}   corner-like n={row['corner_n']:>3} prec {row['corner_prec']:.0%}")
out = ROOT / "results/E1b"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "diag_edges_baseline.json", "w"), indent=2)
print("saved results/E1b/diag_edges_baseline.json")
