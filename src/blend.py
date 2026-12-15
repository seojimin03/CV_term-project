"""겹침 영역의 알파 블렌딩 (2.2절 Blending; E6)."""
import numpy as np


def alpha_blend(mosaic, m_mask, new, n_mask, band=None, stats=None):
    """새로 워핑한 프레임을 모자이크에 행 단위로 블렌딩한다(우리 영상은 수평으로 회전하므로).

    각 행에서 겹침은 구간 [a, b]이고, 그 중심 c가 이음선(seam)이다. c를 중심으로 폭이 `band`인
    구간에서는 이음선 너머 쪽 이미지의 가중치가 0 -> 1로 선형 증가하고, 구간 밖의 픽셀은 한쪽
    이미지에서만 가져온다.
      band = 0     -> 하드 이음선 (픽셀마다 한 프레임만 사용)
      band = None  -> 겹침 전체 (수업에서 다룬 feathering)
      band > 겹침 폭 -> 겹침 폭으로 제한
    새 프레임이 어느 쪽에 있는지는 footprint의 무게중심으로 정한다(새 프레임이 모자이크의
    오른쪽인지 왼쪽인지). 그래서 기준 프레임 양쪽의 프레임을 같은 코드로 처리한다.
    """
    ov = m_mask & n_mask
    out = mosaic.copy(); mask = m_mask | n_mask
    only_new = n_mask & ~m_mask
    out[only_new] = new[only_new]
    if not ov.any():
        return out, mask
    W = ov.shape[1]
    xs = np.arange(W)
    new_right = np.nonzero(n_mask)[1].mean() > np.nonzero(m_mask)[1].mean()
    rows = np.nonzero(ov.any(1))[0]
    o = ov[rows]
    a = np.argmax(o, 1)                       # 행마다 겹침이 시작되는 열
    b = W - 1 - np.argmax(o[:, ::-1], 1)      # 행마다 겹침이 끝나는 열
    c = (a + b) / 2.0
    width = (b - a + 1).astype(float)
    bw = width if band is None else np.minimum(float(band), width)
    t = xs[None, :] - c[:, None]              # 이음선으로부터의 부호 있는 거리
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha_new = np.where(bw[:, None] > 0, np.clip(t / bw[:, None] + 0.5, 0, 1), (t >= 0).astype(float))
    if not new_right:
        alpha_new = 1.0 - alpha_new
    alpha_new = alpha_new.astype(np.float32)[..., None]
    r_ov = o
    blended = alpha_new * new[rows] + (1 - alpha_new) * mosaic[rows]
    sub = out[rows]
    sub[r_ov] = blended[r_ov]
    out[rows] = sub
    if stats is not None:
        # E6 metrics, measured on luminance in [0, 1] over this overlap:
        #  ghosting = mean over overlap pixels of alpha(1-alpha)|I1-I2|: zero where one image wins
        #             outright, largest where misaligned content is mixed half-half (double image)
        #  seam     = mean |horizontal step| of the result across the seam column, i.e. how abruptly
        #             the image changes where one frame hands over to the other
        a = alpha_new[..., 0]
        g1 = mosaic[rows].mean(-1); g2 = new[rows].mean(-1)
        diff = np.abs(g1 - g2)
        stats.setdefault("ghost", []).append(float((a * (1 - a) * diff)[r_ov].mean()))
        stats.setdefault("misalign", []).append(float(diff[r_ov].mean()))
        res = sub.mean(-1)
        cc = np.clip(np.round(c).astype(int), 1, W - 2)
        rr = np.arange(len(rows))
        okr = r_ov[rr, cc - 1] & r_ov[rr, np.minimum(cc + 1, W - 1)]
        stats.setdefault("seam", []).append(float(np.abs(res[rr, cc + 1] - res[rr, cc - 1])[okr].mean()) if okr.any() else 0.0)
    return out, mask
