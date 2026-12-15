"""인접 쌍 호모그래피를 하나의 기준 프레임으로 연결 (2.2절 Chaining; E7, E8)."""
import numpy as np
from homography import project


def chain_homographies(H_pairs, ref):
    """H_pairs[i]는 프레임 i -> 프레임 i+1 변환이다. 프레임 i -> 프레임 ref인 H_to_ref[i] 리스트를 반환한다.

    i < ref: 순방향으로 곱한다  H_(ref-1) ... H_(i+1) H_i
    i > ref: 역방향으로 곱한다  inv(H_ref) ... inv(H_(i-1))   (= 순방향 체인 ref -> i의 역행렬)
    각 쌍의 H 오차는 체인을 따라 곱해지며 누적된다. 그래서 기준 프레임 선택(E8)과 프레임
    간격(E7)이 중요하다. 가운데를 기준으로 잡으면 가장 긴 체인이 절반으로 줄어든다.
    """
    n = len(H_pairs) + 1
    out = [None] * n
    out[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):
        out[i] = out[i + 1] @ H_pairs[i]
    for i in range(ref + 1, n):
        out[i] = out[i - 1] @ np.linalg.inv(H_pairs[i - 1])
    return [H / H[2, 2] for H in out]


def frame_corners(w, h):
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def compute_canvas(Hs, sizes, max_side=20000):
    """워핑된 모든 프레임을 감싸는 바운딩 박스. (W, H, T, ok_mask)를 반환한다.

    T는 박스가 (0, 0)에서 시작하도록 기준 좌표를 평행이동한다. 프레임 i의 최종 변환은
    T @ Hs[i]이다. 모서리가 카메라 뒤로 변환되는 프레임은 평면에 쓸 수 없다(동차좌표에서 w <= 0:
    광선이 기준 축에서 90도 넘게 벗어남). 이 경우 투영이 뒤집혀 박스가 의미를 잃는다. 이런
    프레임은 그리지 않고 보고만 한다.
    """
    pts, ok = [], []
    for H, (w, h) in zip(Hs, sizes):
        c = np.column_stack([frame_corners(w, h), np.ones(4)]) @ H.T
        good = bool(np.all(c[:, 2] > 1e-6))
        ok.append(good)
        if good:
            pts.append(c[:, :2] / c[:, 2:3])
    pts = np.vstack(pts)
    x0, y0 = np.floor(pts.min(0)); x1, y1 = np.ceil(pts.max(0))
    W, H = int(x1 - x0 + 1), int(y1 - y0 + 1)
    if max(W, H) > max_side:
        raise ValueError(f"canvas {W}x{H} exceeds {max_side}px: end frames are nearly 90 deg from the reference")
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    return W, H, T, np.array(ok)
