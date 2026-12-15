"""고정 스케일 Harris 코너 검출기 (2.2절 Detection; E1a baseline)."""
import numpy as np
from filters import gaussian_blur, gradients


def nms_3x3(r):
    """이웃 8개보다 크거나 같은 픽셀만 남긴다.

    루프 대신 한 칸씩 민 복사본과 비교한다. 더 큰 이웃이 하나도 없는 픽셀만 살아남는다.
    NMS가 없으면 실제 코너 하나에서 인접한 응답이 덩어리로 나오고, 이것이 나중에 거의 같은
    키포인트 여러 개가 되어 E1a의 매칭 수를 부풀린다.
    """
    p = np.pad(r, 1, mode="constant", constant_values=-np.inf)
    h, w = r.shape
    keep = np.ones_like(r, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            keep &= r >= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return keep


def harris_response(img, sigma_d=1.0, sigma_i=2.0, k=0.05):
    """R = det(M) - k * trace(M)^2, M은 가우시안 가중 structure tensor.

    sigma_d: 미분 전 스무딩. JPEG/센서 노이즈 때문에 평평한 벽에서 강한 기울기가 생기는 것을
             막는다(우리 영상의 끝 프레임은 대부분 흰 벽이다).
    sigma_i: 적분 윈도우의 크기. sigma_d보다 커야 한다. 그렇지 않으면 M이 한 방향의 기울기만
             보게 되어 모든 에지 픽셀이 코너처럼 보인다. 보통 sigma_d의 약 2배를 쓴다.
             이 윈도우가 고정이기 때문에 우리 Harris는 단일 스케일이다(E1a).
    k:       강의에서는 0.04~0.06이고, 0.05는 그 중간값이다. k가 클수록 에지를 더 억제한다
             (에지는 고윳값 하나만 커서 trace^2이 det보다 우세하다).
    """
    ix, iy = gradients(gaussian_blur(img, sigma_d))
    sxx = gaussian_blur(ix * ix, sigma_i)
    syy = gaussian_blur(iy * iy, sigma_i)
    sxy = gaussian_blur(ix * iy, sigma_i)
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    return det - k * tr * tr


def detect_harris(img, sigma_d=1.0, sigma_i=2.0, k=0.05, rel_thresh=0.001,
                  max_points=None, border=16):
    """(kps, response)를 반환한다.

    kps: (x, y, sigma)로 된 (N, 3) 배열. 응답이 강한 순서로 정렬한다. sigma는 모든 점에서
         고정(= sigma_i)이다. 디스크립터가 이 값으로 윈도우 크기를 정하므로, E1a에서 SIFT와
         비교하는 "고정 스케일" Harris가 바로 이것이다.
    rel_thresh: 이미지에서 가장 강한 응답에 대한 상대 임계값. 그래서 밝은 프레임과 어두운
         프레임에 같은 값을 쓸 수 있다(R의 절대 임계값은 대비의 4제곱에 비례해 달라진다).
         0.001인 이유: 우리 프레임은 흰 벽과 화이트보드가 대부분이라 0.01이면 프레임당 코너가
         200~330개만 남고, 0.001이면 300~670개가 남는다(set1 프레임 0, 8, 16에서 측정).
    border: 16x16 디스크립터 윈도우(회전 시 이 스케일에서 반경 최대 ~11 px)가 이미지를 벗어나는
         점은 버린다. 그러지 않으면 reflect 패딩이 실제로 없는 패치 내용을 만들어 낸다.
    """
    r = harris_response(img, sigma_d, sigma_i, k)
    mask = nms_3x3(r) & (r > rel_thresh * r.max())
    if border > 0:
        mask[:border, :] = mask[-border:, :] = False
        mask[:, :border] = mask[:, -border:] = False
    ys, xs = np.nonzero(mask)
    resp = r[ys, xs]
    order = np.argsort(-resp)
    if max_points is not None:
        order = order[:max_points]
    kps = np.column_stack([xs[order], ys[order], np.full(len(order), sigma_i)]).astype(np.float64)
    return kps, resp[order]
