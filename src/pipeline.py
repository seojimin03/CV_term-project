"""프레임 폴더 하나를 처음부터 끝까지 스티칭한다. 실험 코드(run.py, 추후 작성)는 stitch()를 옵션과 함께 호출한다."""
import json, pathlib, time
import numpy as np
import cv2
from filters import load_gray
from sift_detect import detect_sift
from harris import detect_harris
from sift_desc import describe
from match import match_nn_ratio
from homography import ransac_homography
from chain import chain_homographies, compute_canvas
from warp import warp_inverse, warp_forward
from blend import alpha_blend
import sift_config


def load_color(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR).astype(np.float64) / 255.0   # 입출력: 허용됨


def features(gray, detector="sift", frozen=True):
    """Key-points + descriptors. frozen=True uses the E1b final configuration (sift_config);
    Harris gets the same descriptor settings, so E1a compares detectors only."""
    det = sift_config.DETECT if frozen else sift_config.BASELINE_DETECT
    des = sift_config.DESCRIBE if frozen else sift_config.BASELINE_DESCRIBE
    kps, _ = detect_sift(gray, **det) if detector == "sift" else detect_harris(gray)
    d, idx, _ = describe(gray, kps, **des)
    return kps[idx, :2], d


def pairwise(frames_gray, detector="sift", ratio=0.8, tau=3.0, n_iter=None, refit=True,
             normalize=True, seed=0):
    feats = [features(g, detector) for g in frames_gray]
    Hs, stats, raw = [], [], []
    for i in range(len(frames_gray) - 1):
        (xa, da), (xb, db) = feats[i], feats[i + 1]
        m, _ = match_nn_ratio(da, db, ratio)
        r = ransac_homography(xa[m[:, 0]], xb[m[:, 1]], tau=tau, n_iter=n_iter, refit=refit,
                              normalize=normalize, seed=seed)
        Hs.append(r["H"])
        raw.append({"xa": xa[m[:, 0]], "xb": xb[m[:, 1]], "inliers": r["inliers"], "H4": r["H4"]})
        stats.append({"pair": f"{i}-{i+1}", "kp_a": len(xa), "kp_b": len(xb), "matches": len(m),
                      "inliers": int(r["inliers"].sum()),
                      "inlier_ratio": float(r["inliers"].mean()) if len(m) else 0.0,
                      "ransac_iters": int(r["iters"])})
    return Hs, stats, raw


def composite(frames_color, Hs_ref, ref, interp="bilinear", forward=False, band=None, stats=None):
    sizes = [(f.shape[1], f.shape[0]) for f in frames_color]
    W, Hc, T, ok = compute_canvas(Hs_ref, sizes)
    n = len(frames_color)
    order = [ref] + [j for k in range(1, n) for j in (ref + k, ref - k) if 0 <= j < n]
    mosaic = np.zeros((Hc, W, 3), np.float32); mmask = np.zeros((Hc, W), bool)
    for i in order:
        if not ok[i]:
            continue
        H = T @ Hs_ref[i]
        img, m = (warp_forward if forward else warp_inverse)(frames_color[i], H, (W, Hc), interp)
        if not mmask.any():
            mosaic, mmask = img, m
        else:
            mosaic, mmask = alpha_blend(mosaic, mmask, img, m, band, stats)
    return mosaic, mmask, {"canvas": [W, Hc], "frames_dropped": [int(i) for i in np.nonzero(~ok)[0]]}


def stitch(frames_dir, out_png, ref="middle", band=None, **kw):
    t0 = time.time()
    files = sorted(pathlib.Path(frames_dir).glob("frame_*.jpg"))
    gray = [load_gray(f) for f in files]
    color = [load_color(f) for f in files]
    r = len(files) // 2 if ref == "middle" else (0 if ref == "first" else int(ref))
    Hs, stats, _ = pairwise(gray, **kw)
    Hs_ref = chain_homographies(Hs, r)
    pano, mask, info = composite(color, Hs_ref, r, band=band)
    out_png = pathlib.Path(out_png); out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), (np.clip(pano, 0, 1) * 255).astype(np.uint8))
    info.update(frames=len(files), ref=r, pairs=stats, seconds=round(time.time() - t0, 1))
    json.dump(info | {"H_pairs": [H.tolist() for H in Hs]}, open(out_png.with_suffix(".json"), "w"), indent=1)
    return info
