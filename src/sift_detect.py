"""SIFT 키포인트 검출기 (2.2절 Detection): 가우시안 스케일 공간, DoG, 26-이웃 극값.

baseline은 과제에 나열된 것만 구현한다. sub-pixel/sub-scale 보간과 에지 제거(Hessian ratio)는
넣지 않았다. 이 둘은 E1b 후보로 남겨 두고, 이들이 해결하는 실패가 데이터에서 실제로 보일 때만
추가한다.
"""
import numpy as np
from filters import gaussian_blur


def build_scale_space(img, n_octaves=4, s=3, sigma0=1.6, assumed_blur=0.5):
    """옥타브마다 (s+3, h, w) 크기의 배열을 하나씩 담은 리스트를 반환한다.

    한 옥타브 안에서 레벨 i의 블러는 sigma0 * k^i이다(그 옥타브의 격자 기준), k = 2^(1/s).
    레벨이 s+3개 필요한 이유: 그래야 DoG 스택(s+2장)에 26-이웃 검사가 가능한 안쪽 층이 s개
    생기고, 극값이 옥타브마다 스케일 2배 구간을 빠짐없이 덮는다.
    각 레벨은 이전 레벨에 *증분* 블러 sqrt(s_i^2 - s_(i-1)^2)를 적용해 만든다. a와 b로 두 번
    블러한 것은 sqrt(a^2 + b^2)로 한 번 블러한 것과 같기 때문이다. 이렇게 하면 매번 base
    이미지를 전체 sigma로 블러할 때보다 커널이 작게 유지된다.
    assumed_blur: 카메라 이미지는 무한히 선명하지 않다. Lowe는 이미 ~0.5 px의 블러가 있다고
    가정하므로, base는 sqrt(sigma0^2 - 0.5^2)만큼만 더 블러하면 sigma0에 도달한다.
    다음 옥타브: 레벨 s(블러 2*sigma0)에서 두 픽셀마다 하나씩 남긴다([::2, ::2]). 영역 평균
    대신 슬라이싱을 쓰면 x_orig = 2^o * x_octave 관계가 정확히 유지되며, 이는 test_pairs.py가
    변환에 쓰는 픽셀 중심 규약과 같다.
    """
    k = 2.0 ** (1.0 / s)
    sig = [sigma0 * k ** i for i in range(s + 3)]
    base = gaussian_blur(img, np.sqrt(max(sigma0 ** 2 - assumed_blur ** 2, 0.0)))
    pyr = []
    for o in range(n_octaves):
        levels = [base]
        for i in range(1, s + 3):
            levels.append(gaussian_blur(levels[-1], np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2)))
        pyr.append(np.stack(levels))
        base = levels[s][::2, ::2]
        if min(base.shape) < 16:            # 3x3x3 검사와 테두리를 두기에는 너무 작음
            break
    return pyr


def build_dog(pyr):
    """D_i = G_(i+1) - G_i: (k-1) sigma^2 * Laplacian of Gaussian의 근사. 즉 상수배를 빼면
    스케일 정규화된 LoG이므로 레벨끼리 응답을 비교할 수 있다."""
    return [g[1:] - g[:-1] for g in pyr]


def _max3(a, axis):
    """한 축을 따라 크기 3 윈도우의 최댓값을 구한다(가장자리는 -inf로 패딩)."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (1, 1)
    p = np.pad(a, pad, constant_values=-np.inf)
    n = a.shape[axis]
    sl = lambda i: tuple(slice(i, i + n) if d == axis else slice(None) for d in range(a.ndim))
    return np.maximum(np.maximum(p[sl(0)], p[sl(1)]), p[sl(2)])


def find_extrema(dogs, s=3, sigma0=1.6, contrast_thresh=0.03, border=5, edge_r=None, subpixel=False):
    """각 DoG 스택의 26-이웃 극값 중 |D| > contrast_thresh인 것만 남긴다.

    3x3x3 최댓값은 분리 가능하므로(x, y, 스케일 순으로 최댓값), 복셀마다 26번 비교하는 대신
    벡터화 연산 세 번으로 검사한다. 극솟값은 -D에 같은 검사를 적용해 찾는다.
    안쪽 층 1..s만 검사한다. 층 0과 s+1은 한쪽 이웃 층이 없다.
    contrast_thresh는 [0, 1] 범위 이미지 기준이며, 0.03은 Lowe의 값이다. 대비가 낮은 극값은
    대부분 노이즈이고 시점이 바뀌면 사라지므로, 남겨 두면 잘못된 매칭만 늘어난다.
    border (옥타브 픽셀 단위): 패딩된 가장자리에 닿는 극값은 건너뛴다. 그곳의 이웃은 reflect
    패딩이 만들어 낸 값이다.
    반환값: kps (N, 5) = x, y, sigma(원본 이미지 좌표 기준), octave, layer, 그리고 |D|.
    """
    k = 2.0 ** (1.0 / s)
    out, resp = [], []
    for o, d in enumerate(dogs):
        for sign in (1.0, -1.0):
            a = sign * d
            m = _max3(_max3(_max3(a, 2), 1), 0)
            ext = (a == m) & (a > contrast_thresh)
            ext[0] = ext[-1] = False
            ext[:, :border] = ext[:, -border:] = False
            ext[:, :, :border] = ext[:, :, -border:] = False
            ls, ys, xs = np.nonzero(ext)
            scale = 2.0 ** o
            if subpixel or edge_r:
                ls, ys, xs, fl, fy, fx, val, keep = _refine(d, ls, ys, xs, subpixel, edge_r, contrast_thresh, border)
            else:
                fl, fy, fx, val, keep = ls.astype(float), ys.astype(float), xs.astype(float), np.abs(d[ls, ys, xs]), np.ones(len(ls), bool)
            ls, fl, fy, fx, val = ls[keep], fl[keep], fy[keep], fx[keep], val[keep]
            out.append(np.column_stack([fx * scale, fy * scale, sigma0 * k ** fl * scale,
                                        np.full(len(ls), o), ls]))
            resp.append(val)
    # sub-pixel 이동 후에는 이웃한 시작점들이 같은 극값에 도달할 수 있으므로 중복을 제거한다
    kps = np.concatenate(out).astype(np.float64)
    resp = np.concatenate(resp)
    order = np.argsort(-resp)
    kps, resp = kps[order], resp[order]
    if subpixel and len(kps):
        key = np.round(kps[:, [0, 1, 3, 4]] * [4, 4, 1, 1]).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        first = np.sort(first)
        kps, resp = kps[first], resp[first]
    return kps, resp


def _refine(d, ls, ys, xs, subpixel, edge_r, thr, border, max_steps=5):
    """검출기에 대한 E1b 개선 (Lowe 2004, IJCV, 4절과 4.1절).

    subpixel: 샘플 주변의 D에 3차원 2차 함수를 맞추고(테일러 전개) 그 극값으로 옮긴다,
      offset = -H^-1 g. |offset| 중 하나라도 0.5보다 크면 극값이 다른 샘플에 더 가깝다는 뜻이므로
      그 샘플로 옮겨서 다시 맞춘다(최대 5회). 정수 위치는 샘플링 격자 간격만큼만 정확한데, 옥타브 o에서
      그 간격은 원본 픽셀 2^o개이고 test_pairs는 2 px 이내로 채점하기 때문에 필요하다.
      그다음 contrast 검사는 보간된 값 D(x^) = D + 0.5 g.offset에 적용한다.
    edge_r: 2x2 공간 Hessian이 tr^2/det >= (r+1)^2/r (또는 det <= 0)인 점을 제거한다.
      주곡률 하나는 크고 하나는 작다 = 에지이고, 에지를 따라가는 방향으로는 위치가 잘 정해지지 않는다.
    반환값: 정수 (l, y, x), 실수 (l, y, x), |D|, keep 마스크.
    """
    L, Hh, W = d.shape
    li, yi, xi = ls.copy(), ys.copy(), xs.copy()
    fl, fy, fx = li.astype(float), yi.astype(float), xi.astype(float)
    keep = np.ones(len(li), bool)
    val = np.abs(d[li, yi, xi])
    def derivs(li, yi, xi):
        c = d[li, yi, xi]
        dx = (d[li, yi, xi + 1] - d[li, yi, xi - 1]) / 2; dy = (d[li, yi + 1, xi] - d[li, yi - 1, xi]) / 2
        ds = (d[li + 1, yi, xi] - d[li - 1, yi, xi]) / 2
        dxx = d[li, yi, xi + 1] + d[li, yi, xi - 1] - 2 * c; dyy = d[li, yi + 1, xi] + d[li, yi - 1, xi] - 2 * c
        dss = d[li + 1, yi, xi] + d[li - 1, yi, xi] - 2 * c
        dxy = (d[li, yi + 1, xi + 1] - d[li, yi + 1, xi - 1] - d[li, yi - 1, xi + 1] + d[li, yi - 1, xi - 1]) / 4
        dxs = (d[li + 1, yi, xi + 1] - d[li + 1, yi, xi - 1] - d[li - 1, yi, xi + 1] + d[li - 1, yi, xi - 1]) / 4
        dys = (d[li + 1, yi + 1, xi] - d[li + 1, yi - 1, xi] - d[li - 1, yi + 1, xi] + d[li - 1, yi - 1, xi]) / 4
        g = np.stack([dx, dy, ds], 1)
        Hm = np.stack([np.stack([dxx, dxy, dxs], 1), np.stack([dxy, dyy, dys], 1), np.stack([dxs, dys, dss], 1)], 1)
        return c, g, Hm, dxx, dyy, dxy
    if subpixel:
        active = keep.copy()
        off = np.zeros((len(li), 3))
        for _ in range(max_steps):
            idx = np.nonzero(active)[0]
            if len(idx) == 0:
                break
            c, g, Hm, *_ = derivs(li[idx], yi[idx], xi[idx])
            det = np.linalg.det(Hm)
            ok = np.abs(det) > 1e-12
            o_ = np.zeros((len(idx), 3))
            o_[ok] = -np.linalg.solve(Hm[ok], g[ok][..., None])[..., 0]
            off[idx] = o_
            big = np.abs(o_).max(1) > 0.5
            done = idx[~big]; active[done] = False
            mv = idx[big]
            xi[mv] += np.round(off[mv, 0]).astype(int); yi[mv] += np.round(off[mv, 1]).astype(int)
            li[mv] += np.round(off[mv, 2]).astype(int)
            out = (li < 1) | (li > L - 2) | (yi < border) | (yi >= Hh - border) | (xi < border) | (xi >= W - border)
            keep[out] = False; active[out] = False
            li[out], yi[out], xi[out] = 1, border, border
        keep[active] = False                         # 수렴하지 않음
        c, g, Hm, *_ = derivs(li, yi, xi)
        val = np.abs(c + 0.5 * (g * off).sum(1))
        keep &= val > thr
        fx, fy, fl = xi + off[:, 0], yi + off[:, 1], li + off[:, 2]
    if edge_r:
        _, _, _, dxx, dyy, dxy = derivs(li, yi, xi)
        tr, det = dxx + dyy, dxx * dyy - dxy * dxy
        keep &= (det > 0) & (tr * tr * edge_r < (edge_r + 1) ** 2 * det)
    return li, yi, xi, fl, fy, fx, val, keep


def detect_sift(img, n_octaves=4, s=3, sigma0=1.6, contrast_thresh=0.03, edge_r=None, subpixel=False):
    pyr = build_scale_space(img, n_octaves, s, sigma0)
    return find_extrema(build_dog(pyr), s, sigma0, contrast_thresh, edge_r=edge_r, subpixel=subpixel)
