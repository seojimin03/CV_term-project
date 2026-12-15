"""src/sift_detect.py의 기본 동작 점검과 보고서용 그림 생성."""
import sys, pathlib, time
import numpy as np
import cv2
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from filters import load_gray
from sift_detect import detect_sift, build_scale_space

# 1) 합성 블롭으로 스케일 선택 확인: 표준편차 b인 가우시안 블롭은 스케일 정규화 LoG의 극값이
#    sigma = b에서 나오므로, 검출된 sigma가 블롭 크기를 따라가야 한다.
img = np.zeros((400, 400))
yy, xx = np.mgrid[0:400, 0:400]
for (cx, cy, b) in [(80, 80, 3.0), (250, 90, 6.0), (150, 260, 12.0)]:
    img += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * b * b))
k, r = detect_sift(img, contrast_thresh=0.01)
for (cx, cy, b) in [(80, 80, 3.0), (250, 90, 6.0), (150, 260, 12.0)]:
    i = np.argmin(np.hypot(k[:, 0] - cx, k[:, 1] - cy) - 1e-3 * r)
    print(f"blob std {b:>4}: detected at ({k[i,0]:.0f},{k[i,1]:.0f}) sigma={k[i,2]:.2f} octave={int(k[i,3])}")

# 2) 실제 프레임
f = load_gray(ROOT / "data/set1_e30/frame_000.jpg")
t = time.time(); kps, resp = detect_sift(f); dt = time.time() - t
print(f"\nframe_000: {len(kps)} key-points in {dt:.2f}s; per octave:",
      np.bincount(kps[:, 3].astype(int)).tolist(), " octaves built:", len(build_scale_space(f)))
for th in (0.01, 0.02, 0.03, 0.04):
    print(f"  contrast_thresh {th}: {len(detect_sift(f, contrast_thresh=th)[0])}")

# 3) rot90 (보간 없음). 옥타브 0은 정확히 반복되어야 하지만 더 높은 옥타브는 그럴 필요가 없다.
#    [::2, ::2]는 짝수 인덱스만 남기는데, rot90은 x -> W-1-x로 보내므로 W가 짝수이면 짝수 x가
#    홀수가 되기 때문이다.
H, W = f.shape
k2, _ = detect_sift(np.rot90(f))
mapped = np.column_stack([kps[:, 1], W - 1 - kps[:, 0]])
d = np.linalg.norm(mapped[:, None, :] - k2[None, :, :2], axis=2)
for o in range(int(kps[:, 3].max()) + 1):
    sel = kps[:, 3] == o
    if sel.any():
        tol = 0.5 * 2 ** o
        print(f"rot90 repeatability octave {o}: {np.mean(d[sel].min(1) <= tol):.1%}  (n={sel.sum()}, tol {tol} px)")

# 그림: 반지름 sqrt(2)*sigma인 원, 응답이 강한 상위 800개
vis = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
cols = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255)]
for x, y, sg, o, l in kps[:800]:
    cv2.circle(vis, (int(round(x)), int(round(y))), max(2, int(round(np.sqrt(2) * sg))), cols[int(o) % 4], 1, cv2.LINE_AA)
out = ROOT / "results/figs"; out.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out / "sift_set1_frame000_top800.png"), vis)
print("saved results/figs/sift_set1_frame000_top800.png (red/green/blue/yellow = octave 0/1/2/3)")
