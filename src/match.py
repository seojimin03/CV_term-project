"""최근접 이웃 매칭과 Lowe의 ratio test (2.2절 Matching; E2)."""
import numpy as np


def match_nn_ratio(da, db, ratio=0.8):
    """(matches (K,2) int, dist (K,))를 반환한다.

    A의 각 디스크립터마다 B에서 가장 가까운 이웃 두 개를 찾는다(유클리드 거리). d1 < ratio * d2
    이면 매칭을 남긴다. 구별되는 매칭은 1등이 뚜렷하지만, 반복 텍스처(천장 격자, 카트 철망)에서는
    1등과 2등의 거리가 비슷해 매칭이 모호하기 때문이다. ratio=None이면 검사를 끈다(E2의 "off":
    단순 최근접 이웃).
    거리는 |a|^2 + |b|^2 - 2 a.b로 계산한다. N x M x 128 배열 대신 행렬 곱 한 번이면 된다.
    """
    if len(da) == 0 or len(db) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    d2 = (da ** 2).sum(1)[:, None] + (db ** 2).sum(1)[None] - 2.0 * da @ db.T
    d = np.sqrt(np.maximum(d2, 0.0))
    nn = np.argpartition(d, 1, axis=1)[:, :2]
    i = np.arange(len(da))
    d_a, d_b = d[i, nn[:, 0]], d[i, nn[:, 1]]
    first = np.where(d_a <= d_b, nn[:, 0], nn[:, 1])
    d1, d2_ = np.minimum(d_a, d_b), np.maximum(d_a, d_b)
    keep = np.ones(len(da), bool) if ratio is None else d1 < ratio * d2_
    return np.column_stack([i[keep], first[keep]]), d1[keep]
