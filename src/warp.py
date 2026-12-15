"""캔버스로 워핑 (2.2절 Warping; E5)."""
import numpy as np
from chain import frame_corners


def _bbox(H, w, h, W, Hc):
    c = np.column_stack([frame_corners(w, h), np.ones(4)]) @ H.T
    c = c[:, :2] / c[:, 2:3]
    x0, y0 = np.maximum(np.floor(c.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int), [W - 1, Hc - 1])
    return x0, y0, x1, y1


def warp_inverse(img, H, canvas_wh, interp="bilinear"):
    """역방향 워핑: 캔버스 픽셀마다 원본의 어디에서 왔는지(H^-1) 구해 그 위치에서 샘플링한다.

    footprint 안의 모든 캔버스 픽셀이 정확히 값 하나를 받으므로 원리상 구멍이 생기지 않는다(E5).
    메모리를 아끼기 위해 footprint의 바운딩 박스만 계산한다.
    반환값: (워핑된 float 이미지 (Hc, W, C), 유효 마스크 (Hc, W)).
    """
    W, Hc = canvas_wh
    h, w = img.shape[:2]
    img3 = img if img.ndim == 3 else img[..., None]
    out = np.zeros((Hc, W, img3.shape[2]), np.float32); mask = np.zeros((Hc, W), bool)   # float32: a full 4K-wide canvas in float64 does not fit in memory
    x0, y0, x1, y1 = _bbox(H, w, h, W, Hc)
    if x1 < x0 or y1 < y0:
        return out, mask
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    src = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)]) 
    s = np.linalg.inv(H) @ src
    sx, sy = s[0] / s[2], s[1] / s[2]
    if interp == "nearest":
        ix, iy = np.round(sx).astype(int), np.round(sy).astype(int)
        valid = (ix >= 0) & (ix <= w - 1) & (iy >= 0) & (iy <= h - 1)
        vals = img3[iy[valid], ix[valid]]
    else:
        # bilinear: 소수부 위치로 가중치를 정한다. 이웃 4개가 모두 이미지 안에 있어야 한다
        valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        x, y = sx[valid], sy[valid]
        xa = np.minimum(np.floor(x).astype(int), w - 2); ya = np.minimum(np.floor(y).astype(int), h - 2)
        fx, fy = (x - xa)[:, None], (y - ya)[:, None]
        vals = ((1 - fx) * (1 - fy) * img3[ya, xa] + fx * (1 - fy) * img3[ya, xa + 1]
                + (1 - fx) * fy * img3[ya + 1, xa] + fx * fy * img3[ya + 1, xa + 1])
    yy, xx = ys.ravel()[valid], xs.ravel()[valid]
    out[yy, xx] = vals; mask[yy, xx] = True
    return out if img.ndim == 3 else out, mask


def warp_forward(img, H, canvas_wh, interp="nearest"):
    """순방향 워핑(비교용, E5): 원본의 모든 픽셀을 H p 위치로 보낸다.

    nearest: 반올림한 목표 픽셀에 쓴다. bilinear: 이웃한 캔버스 픽셀 4개에 bilinear 가중치로
    나눠 뿌리고(splat), 마지막에 누적 가중치로 나눈다.
    H가 확대하는 곳(끝 프레임, stretch > 1)에서는 원본 픽셀들이 캔버스 한 픽셀보다 멀리 떨어져
    놓이므로 값을 받지 못하는 캔버스 픽셀, 즉 구멍이 생긴다. 반환값: (이미지, 채워진 픽셀 마스크).
    """
    W, Hc = canvas_wh
    h, w = img.shape[:2]
    img3 = img if img.ndim == 3 else img[..., None]
    C = img3.shape[2]
    ys, xs = np.mgrid[0:h, 0:w]
    t = H @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    tx, ty = t[0] / t[2], t[1] / t[2]
    vals = img3.reshape(-1, C)
    acc = np.zeros((Hc * W, C)); wsum = np.zeros(Hc * W)
    if interp == "nearest":
        ix, iy = np.round(tx).astype(int), np.round(ty).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < Hc)
        lin = iy[ok] * W + ix[ok]
        np.add.at(wsum, lin, 1.0)
        for c in range(C):
            np.add.at(acc[:, c], lin, vals[ok, c])
    else:
        xa, ya = np.floor(tx).astype(int), np.floor(ty).astype(int)
        fx, fy = tx - xa, ty - ya
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            ix, iy = xa + dx, ya + dy
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < Hc)
            lin = iy[ok] * W + ix[ok]
            np.add.at(wsum, lin, wt[ok])
            for c in range(C):
                np.add.at(acc[:, c], lin, wt[ok] * vals[ok, c])
    filled = wsum > 1e-9
    acc[filled] /= wsum[filled, None]
    return acc.reshape(Hc, W, C), filled.reshape(Hc, W)


def footprint(H, w, h, canvas_wh):
    """Canvas pixels whose inverse map lands inside the source image domain [0, w-1] x [0, h-1]
    (where a value is defined). Used to count holes in E5: hole = inside the footprint, not filled.
    The half-pixel ring outside the outermost pixel centres is excluded on purpose: no method
    has data there, so counting it would charge every method for the frame's own border."""
    _, m = warp_inverse(np.zeros((h, w)), H, canvas_wh, "bilinear")
    return m
