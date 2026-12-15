"""src/sift_desc.py + src/match.py 점검과 test_pairs에서의 첫 (예비) baseline 측정."""
import sys, pathlib, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from filters import load_gray
from sift_detect import detect_sift
from harris import detect_harris
from sift_desc import describe
from match import match_nn_ratio
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES

img = load_gray(ROOT / "data/set1_e30/frame_000.jpg")
H, W = img.shape

def feats(g, detector):
    kps, _ = detector(g)
    d, idx, ang = describe(g, kps)
    return kps[idx, :2], d

t = time.time(); xa, da = feats(img, detect_sift); dt = time.time() - t
print(f"SIFT frame_000: {len(xa)} described, dim {da.shape[1]}, norms {np.linalg.norm(da,axis=1).min():.6f}..{np.linalg.norm(da,axis=1).max():.6f}, {dt:.2f}s")

# 1) 자기 자신과 매칭: 모든 키포인트가 자기 자신을 찾아야 한다
m, _ = match_nn_ratio(da, da, 0.8)
print(f"self-match: {len(m)}/{len(da)} kept, correct {np.mean(m[:,0]==m[:,1]):.1%}")

# 2) 정확히 90도 회전(np.rot90): 매칭이 맞으면 방향 할당이 제대로 동작한다는 뜻이다
xr, dr = feats(np.rot90(img), detect_sift)
T90 = np.array([[0, 1, 0], [-1, 0, W - 1], [0, 0, 1.0]])      # (x, y) -> (y, W-1-x)
m, _ = match_nn_ratio(da, dr, 0.8)
ok = correct_matches(xa, xr, m, T90)
print(f"np.rot90: {ok.sum()} correct of {len(ok)} ({ok.mean():.0%})")

# 3) 제공된 테스트 쌍에서의 예비 baseline (같은 프레임, ratio 0.8, 마스킹 없음)
print("\npreliminary baseline, ratio 0.8 (frame_000):")
print(f"{'pair':<14}{'SIFT correct':>13}{'prec':>7}   {'Harris correct':>15}{'prec':>7}")
xh, dh = feats(img, detect_harris)
pairs = [(f"down {f}x", downscaled_copy(img, f)) for f in FACTORS] + [(f"rot {a} deg", rotated_copy(img, a)) for a in ANGLES]
for name, (cp, T) in pairs:
    row = []
    for det, (x0, d0) in ((detect_sift, (xa, da)), (detect_harris, (xh, dh))):
        x1, d1 = feats(cp, det)
        mm, _ = match_nn_ratio(d0, d1, 0.8)
        o = correct_matches(x0, x1, mm, T)
        row += [o.sum(), o.mean() if len(o) else float('nan')]
    print(f"{name:<14}{row[0]:>13}{row[1]:>7.0%}   {row[2]:>15}{row[3]:>7.0%}")
