"""src/homography.py 점검: 합성 데이터의 정확한 복원, 노이즈, outlier, cv2와의 대조."""
import sys, pathlib
import numpy as np
import cv2
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from homography import dlt, ransac_homography, project

rng = np.random.default_rng(1)
Ht = np.array([[0.9, 0.05, 300], [-0.03, 1.02, 40], [1.2e-4, -2e-5, 1.0]])
p = rng.uniform([0, 0], [1280, 720], (300, 2)); q = project(Ht, p)
for norm in (True, False):
    He = dlt(p, q, norm)
    print(f"exact DLT normalize={norm}: max reprojection {np.abs(project(He,p)-q).max():.2e} px")
qn = q + rng.normal(0, 1.0, q.shape)
for norm in (True, False):
    He = dlt(p, qn, norm)
    print(f"noisy (1px) DLT normalize={norm}: error vs true {np.linalg.norm(project(He,p)-q,axis=1).mean():.3f} px")
qo = qn.copy(); bad = rng.random(len(q)) < 0.5; qo[bad] = rng.uniform([0, 0], [1280, 720], (bad.sum(), 2))
r = ransac_homography(p, qo, tau=3.0)
print(f"RANSAC 50% outliers: inliers {r['inliers'].sum()} (true {(~bad).sum()}), recall of true inliers "
      f"{r['inliers'][~bad].mean():.0%}, false {r['inliers'][bad].sum()}, iters {r['iters']}")
for name, H in (("4-point", r["H4"]), ("refit", r["H"])):
    print(f"  {name:<8} error vs true on all points: {np.linalg.norm(project(H,p)-q,axis=1).mean():.3f} px")
Hc, _ = cv2.findHomography(p, qo, cv2.RANSAC, 3.0)
print(f"cross-check cv2.findHomography: mean |mine - cv2| on points {np.linalg.norm(project(r['H'],p)-project(Hc,p),axis=1).mean():.3f} px")
