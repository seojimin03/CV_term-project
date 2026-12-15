"""2일차 목표: baseline 설정으로 만드는 첫 Set 1 파노라마 (가운데 프레임 기준, 겹침 전체 블렌딩)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pipeline import stitch
ROOT = pathlib.Path(__file__).resolve().parents[1]
info = stitch(ROOT / "data/set1_e30", ROOT / "results/panorama_set1_first.png", ref="middle")
print(f"frames {info['frames']}, ref {info['ref']}, canvas {info['canvas']}, dropped {info['frames_dropped']}, {info['seconds']} s")
for s in info["pairs"]:
    print(f"  {s['pair']:>6}: kp {s['kp_a']:>4}/{s['kp_b']:<4} matches {s['matches']:>4} inliers {s['inliers']:>4} ({s['inlier_ratio']:.0%}) iters {s['ransac_iters']}")
