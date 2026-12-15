"""src/harris.py의 기본 동작 점검과 보고서용 그림 생성."""
import sys, pathlib, time
import numpy as np
import cv2
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from filters import load_gray
from harris import detect_harris

img = load_gray(ROOT / "data/set1_e30/frame_000.jpg")
t = time.time(); kps, resp = detect_harris(img); dt = time.time() - t
print(f"frame_000: {len(kps)} corners above threshold in {dt:.2f}s")

# 1) 정확히 90도 회전(np.rot90, 보간 없음): Harris는 등방성 윈도우와 중심 차분을 쓰므로
#    같은 코너가 변환된 위치에서 다시 나와야 한다.
#    np.rot90 (반시계 방향): (x, y) -> (y, W-1-x)
H, W = img.shape
k2, _ = detect_harris(np.rot90(img), max_points=500)
k1, _ = detect_harris(img, max_points=500)
mapped = np.column_stack([k1[:, 1], W - 1 - k1[:, 0]])
d = np.linalg.norm(mapped[:, None, :] - k2[None, :, :2], axis=2).min(1)
print(f"rot90 repeatability (top 500, within 0.5 px): {np.mean(d < 0.5):.1%}")

# 2) 합성 체커보드: 코너가 격자 교차점에 나와야 한다
cb = np.kron((np.indices((8, 8)).sum(0) % 2).astype(float), np.ones((20, 20)))
cb = np.pad(cb, 20, constant_values=0.5)
kc, _ = detect_harris(cb, border=5)
grid = np.arange(20, 20 + 8 * 20 + 1, 20) - 0.5          # 픽셀과 픽셀 사이의 경계
inner = np.array([(gx, gy) for gx in grid[1:-1] for gy in grid[1:-1]])
dd = np.linalg.norm(inner[:, None] - kc[None, :, :2], axis=2).min(1)
print(f"checkerboard: {len(inner)} inner corners, found within 1 px: {np.mean(dd <= 1.0):.0%}")

# 그림: frame_000의 상위 500개
out = ROOT / "results/figs"; out.mkdir(parents=True, exist_ok=True)
vis = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
for x, y, s in k1:
    cv2.circle(vis, (int(x), int(y)), 4, (0, 0, 255), 1, cv2.LINE_AA)
cv2.imwrite(str(out / "harris_set1_frame000_top500.png"), vis)
print("saved results/figs/harris_set1_frame000_top500.png")
