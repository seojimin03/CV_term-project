"""실험에서 고른 설정으로 만드는 최종 Set 1 파노라마 (보고서 V-1):
frozen SIFT (E1b), ratio 0.75 (E2), tau 3 px + 최소 100회는 추출하는 적응적 RANSAC (E4),
정규화 DLT + refit (E3), 가운데 기준 프레임 (E8), 역방향 bilinear (E5), 50 px 알파 band (E6)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pipeline import stitch
ROOT = pathlib.Path(__file__).resolve().parents[1]
info = stitch(ROOT / "data/set1_e30", ROOT / "results/panorama_set1_final.png", ref="middle", band=50, ratio=0.75)
print(f"frames {info['frames']}, ref {info['ref']}, canvas {info['canvas']}, dropped {info['frames_dropped']}, {info['seconds']} s")
for s in info["pairs"]:
    print(f"  {s['pair']:>6}: kp {s['kp_a']:>4}/{s['kp_b']:<4} matches {s['matches']:>4} inliers {s['inliers']:>4} ({s['inlier_ratio']:.0%}) iters {s['ransac_iters']}")
