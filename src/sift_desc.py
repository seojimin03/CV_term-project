"""SIFT 디스크립터 (2.2절 Description). baseline은 과제에 나열된 그대로 구현한다:

  36-bin 기울기 히스토그램에서 dominant orientation을 구함
  -> 그 방향으로 돌린 16x16 윈도우
  -> 8-bin 방향 히스토그램을 4x4 셀마다 계산 (128차원)
  -> 단위 길이로 정규화

baseline에 일부러 넣지 않은 것(E1b 후보, 데이터에서 필요가 확인될 때만 추가):
샘플의 가우시안 가중, 보조 방향(최고 피크의 80% 이상인 피크), 피크의 포물선 보간,
trilinear(soft) binning, 0.2 클리핑 후 재정규화, 층의 sigma에 비례하는 윈도우 크기.
"""
import numpy as np
from filters import gaussian_blur, gradients
from sift_detect import build_scale_space

N_ORI_BINS = 36
WIN = 16          # 디스크립터 윈도우 한 변, 키포인트가 속한 옥타브의 픽셀 단위
CELL = 4          # 4x4개 셀, 셀마다 4x4개 샘플
N_DESC_BINS = 8


def _bilinear(img, x, y):
    """실수 좌표 (x, y)에서 img를 샘플링한다. 회전한 16x16 격자점이 픽셀 사이에 놓이기 때문에 필요하다."""
    h, w = img.shape
    x = np.clip(x, 0, w - 1.000001)
    y = np.clip(y, 0, h - 1.000001)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    fx = x - x0; fy = y - y0
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
            + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])


def _octave_layer(kps, s, sigma0):
    """각 키포인트를 어느 가우시안 이미지에서 기술할지 정한다.

    SIFT 키포인트는 (octave, layer)를 갖고 있다. Harris 키포인트는 고정 sigma만 있으므로 블러가
    그 값에 가장 가까운 octave/layer를 고른다. 이렇게 하면 두 검출기가 완전히 같은 디스크립터
    코드를 거치며, 이것이 E1a의 조건이다.
    """
    if kps.shape[1] >= 5:
        return kps[:, 3].astype(int), kps[:, 4].astype(int)
    lvl = np.round(s * np.log2(np.maximum(kps[:, 2], 1e-9) / sigma0)).astype(int)
    lvl = np.maximum(lvl, 0)
    o, l = lvl // s, lvl % s
    return o, l


def describe(img, kps, n_octaves=4, s=3, sigma0=1.6, pyr=None,
             ori_refine=False, secondary=False, scale_window=False, soft=False, clip=None):
    """이미지 안에 들어가는 키포인트의 (desc (M,128), kept_idx (M,), angles (M,))를 반환한다.

    kept_idx는 kps에 대한 인덱스이다(`secondary`를 켜면 한 키포인트가 여러 번 나올 수 있다).
    회전한 윈도우가 옥타브 이미지를 벗어나는 점은 패딩하지 않고 버린다. 패딩으로 만든 내용은
    상대 이미지에 존재하지 않아서 우연히만 매칭될 수 있기 때문이다.

    E1b 스위치 (전부 False = 강의 baseline; 출처: Lowe 2004, IJCV, 5-6절):
      ori_refine   : 방향 히스토그램을 가우시안(sigma = 1.5 * 키포인트 sigma)으로 가중하고, 피크 bin과
                     양옆 bin 두 개를 지나는 포물선으로 피크 위치를 보정한다.
                     이렇게 하지 않으면 10도 단위 bin 때문에 각도가 최대 +-5도까지 양자화된다.
      secondary    : 최고 피크의 80% 이상인 다른 히스토그램 피크마다, 그 방향을 가진 키포인트를
                     하나씩 추가한다. 두 방향이 거의 똑같이 강한 코너를 위한 것이다.
      scale_window : 16x16 샘플 격자를 16 * (sigma / sigma0) 옥타브 픽셀 범위에 펼친다. 그래서
                     윈도우가 옥타브 단위로만이 아니라 옥타브 안에서도 키포인트의 스케일을 따라간다.
      soft         : 샘플을 가우시안(sigma = 윈도우의 절반)으로 가중하고, x, y 방향으로 이웃한 셀 2개와
                     가장 가까운 방향 bin 2개에 trilinear 보간으로 나눠 넣는다. 그래서 셀보다 작은
                     이동이나 작은 회전이 생겨도 값이 bin 사이에서 갑자기 튀지 않고 부드럽게 옮겨 간다.
      clip         : 단위 길이로 정규화한 뒤 각 원소를 상한값(예: 0.2)으로 자르고 다시 정규화한다.
                     아주 큰 기울기 몇 개가 디스크립터를 좌우하지 않게 한다(비선형 조명 변화 대응).
    """
    if pyr is None:
        pyr = build_scale_space(img, n_octaves, s, sigma0)
    o_all, l_all = _octave_layer(kps, s, sigma0)
    o_all = np.minimum(o_all, len(pyr) - 1)
    l_all = np.clip(l_all, 0, s + 2)
    k = 2.0 ** (1.0 / s)
    desc_out, idx_out, ang_out = [], [], []

    off = np.arange(WIN) - (WIN - 1) / 2.0
    ou, ov = np.meshgrid(off, off)                       # ou는 x 방향, ov는 y 방향
    ou, ov = ou.ravel(), ov.ravel()
    cell_id = ((ov + WIN / 2) // CELL).astype(int) * CELL + ((ou + WIN / 2) // CELL).astype(int)

    for o in np.unique(o_all):
        for l in np.unique(l_all[o_all == o]):
            sel = np.nonzero((o_all == o) & (l_all == l))[0]
            G = pyr[o][l]
            h, w = G.shape
            gx, gy = gradients(G)
            mag = np.hypot(gx, gy)
            ori = np.arctan2(gy, gx)
            xs = kps[sel, 0] / 2.0 ** o
            ys = kps[sel, 1] / 2.0 ** o
            sig = (kps[sel, 2] / 2.0 ** o) if kps.shape[1] >= 5 else np.full(len(sel), sigma0 * k ** l)
            spread = sig / sigma0 if scale_window else np.ones(len(sel))
            rad = WIN / 2 * np.sqrt(2) * spread + 1
            inside = (xs >= rad) & (xs <= w - 1 - rad) & (ys >= rad) & (ys <= h - 1 - rad)
            sel, xs, ys, sig, spread = sel[inside], xs[inside], ys[inside], sig[inside], spread[inside]
            if len(sel) == 0:
                continue

            # --- 반경 3 * 1.5 * sigma인 원판에서 구하는 방향 히스토그램
            r = int(np.ceil(3 * 1.5 * sig.max()))
            dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
            dx, dy = dx.ravel(), dy.ravel()
            d2 = dx ** 2 + dy ** 2
            px = np.clip(np.round(xs).astype(int)[:, None] + dx[None], 0, w - 1)
            py = np.clip(np.round(ys).astype(int)[:, None] + dy[None], 0, h - 1)
            in_disc = d2[None] <= (3 * 1.5 * sig[:, None]) ** 2
            wgt = mag[py, px] * in_disc
            if ori_refine:
                wgt = wgt * np.exp(-d2[None] / (2 * (1.5 * sig[:, None]) ** 2))
            b = ((ori[py, px] + np.pi) / (2 * np.pi) * N_ORI_BINS).astype(int) % N_ORI_BINS
            hist = np.zeros((len(sel), N_ORI_BINS))
            np.add.at(hist, (np.repeat(np.arange(len(sel)), b.shape[1]), b.ravel()), wgt.ravel())

            if secondary:
                left, right = np.roll(hist, 1, 1), np.roll(hist, -1, 1)
                peaks = (hist > left) & (hist > right) & (hist >= 0.8 * hist.max(1, keepdims=True))
                rows, pb = np.nonzero(peaks)
            else:
                rows, pb = np.arange(len(sel)), np.argmax(hist, 1)
            pos = pb.astype(float)
            if ori_refine:
                hl, h0, hr = hist[rows, (pb - 1) % N_ORI_BINS], hist[rows, pb], hist[rows, (pb + 1) % N_ORI_BINS]
                den = hl - 2 * h0 + hr
                pos = pos + np.where(np.abs(den) > 1e-12, 0.5 * (hl - hr) / np.where(den == 0, 1, den), 0.0)
            theta = (pos + 0.5) * (2 * np.pi / N_ORI_BINS) - np.pi
            sel_r, xs_r, ys_r, sp_r = sel[rows], xs[rows], ys[rows], spread[rows]

            # --- theta만큼 회전한(옵션에 따라 크기도 바꾼) 16x16 격자, 기울기는 theta 기준의 상대 방향으로 표현
            c, sn = np.cos(theta)[:, None], np.sin(theta)[:, None]
            uu, vv = ou[None] * sp_r[:, None], ov[None] * sp_r[:, None]
            sx = xs_r[:, None] + c * uu - sn * vv
            sy = ys_r[:, None] + sn * uu + c * vv
            gxs, gys = _bilinear(gx, sx, sy), _bilinear(gy, sx, sy)
            m = np.hypot(gxs, gys)
            rel = (np.arctan2(gys, gxs) - theta[:, None]) % (2 * np.pi)
            n = len(sel_r)
            d = np.zeros((n, CELL * CELL * N_DESC_BINS))
            if not soft:
                ob = (rel / (2 * np.pi) * N_DESC_BINS).astype(int) % N_DESC_BINS
                np.add.at(d, (np.repeat(np.arange(n), WIN * WIN), (cell_id[None] * N_DESC_BINS + ob).ravel()), m.ravel())
            else:
                m = m * np.exp(-(ou ** 2 + ov ** 2) / (2 * (WIN / 2) ** 2))[None]
                cxf = (ou + WIN / 2) / CELL - 0.5; cyf = (ov + WIN / 2) / CELL - 0.5     # 셀 중심이 0..3에 오도록
                obf = rel / (2 * np.pi) * N_DESC_BINS - 0.5
                x0, y0 = np.floor(cxf).astype(int), np.floor(cyf).astype(int)
                wx, wy = cxf - x0, cyf - y0
                o0 = np.floor(obf).astype(int); wo = obf - o0
                rowid = np.repeat(np.arange(n), WIN * WIN)
                for ddx, fx_ in ((0, 1 - wx), (1, wx)):
                    for ddy, fy_ in ((0, 1 - wy), (1, wy)):
                        cx_, cy_ = x0 + ddx, y0 + ddy
                        okc = (cx_ >= 0) & (cx_ < CELL) & (cy_ >= 0) & (cy_ < CELL)
                        cid = np.where(okc, cy_ * CELL + cx_, 0)
                        for ddo, fo_ in ((0, 1 - wo), (1, wo)):
                            ob = (o0 + ddo) % N_DESC_BINS
                            val = m * (fx_ * fy_ * okc)[None] * fo_
                            np.add.at(d, (rowid, (cid[None] * N_DESC_BINS + ob).ravel()), val.ravel())
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            if clip:
                d = np.minimum(d, clip)
                d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            desc_out.append(d); idx_out.append(sel_r); ang_out.append(theta)

    if not desc_out:
        return np.zeros((0, 128)), np.zeros(0, int), np.zeros(0)
    idx = np.concatenate(idx_out)
    order = np.argsort(idx, kind="stable")
    return np.concatenate(desc_out)[order], idx[order], np.concatenate(ang_out)[order]
