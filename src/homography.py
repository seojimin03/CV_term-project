"""호모그래피 추정 (2.2절 Homography; E2-E4): RANSAC 안에서 DLT(A h = 0)를 푼다."""
import numpy as np


def normalize_points(p):
    """Hartley 정규화: 평균이 0이 되도록 옮기고, 평균 거리가 sqrt(2)가 되도록 스케일한다.

    이유(PDF 힌트 1): A의 행에는 x*x' ~ 1e5-1e6 같은 곱과 값이 1인 원소가 함께 있어서 A의 열끼리
    스케일이 ~1e6배 차이 난다. 그러면 SVD가 조건이 나쁜(ill-conditioned) 문제를 풀게 되고, 큰
    열의 작은 노이즈가 h를 좌우한다. 정규화하면 모든 원소가 O(1)이 된다.
    반환값: (p_normalized, T), p_normalized = T @ [p; 1].
    """
    c = p.mean(0)
    d = np.linalg.norm(p - c, axis=1).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return (p - c) * s, T


def dlt(p, q, normalize=True):
    """n >= 4개의 대응점에서 direct linear transform으로 q ~ H p를 푼다.

    대응점 하나가 A의 행 두 개를 준다(q x Hp = 0에서 나옴). h는 A의 가장 작은 특잇값에 해당하는
    오른쪽 특이벡터, 즉 |A h|를 최소로 하는 단위 벡터이다(numpy.linalg.svd, 허용됨).
    """
    if normalize:
        pn, Tp = normalize_points(p)
        qn, Tq = normalize_points(q)
    else:
        pn, qn, Tp, Tq = p, q, np.eye(3), np.eye(3)
    x, y = pn[:, 0], pn[:, 1]
    u, v = qn[:, 0], qn[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    A = np.empty((2 * len(p), 9))
    A[0::2] = np.column_stack([-x, -y, -o, z, z, z, u * x, u * y, u])
    A[1::2] = np.column_stack([z, z, z, -x, -y, -o, v * x, v * y, v])
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tq) @ H @ Tp                      # 정규화를 되돌림
    return H / H[2, 2] if abs(H[2, 2]) > 1e-15 else H


def project(H, p):
    ph = np.column_stack([p, np.ones(len(p))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]


def symmetric_transfer_error(H, p, q):
    """순방향 |Hp - q|와 역방향 |H^-1 q - p|의 평균 (픽셀).

    대칭으로 계산해서 어느 한 이미지가 유리해지지 않게 한다. 단방향 오차를 쓰면 프레임 A를 늘리는
    호모그래피(E8의 끝 프레임)는 한쪽 방향에서만 더 느슨한 검사를 받게 된다.
    """
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full(len(p), np.inf)
    return 0.5 * (np.linalg.norm(project(H, p) - q, axis=1) + np.linalg.norm(project(Hi, q) - p, axis=1))


def _degenerate(s):
    """샘플 4점 중 어느 3점이라도 (거의) 일직선이면 True: 이 경우 H가 결정되지 않는다."""
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b = s[j] - s[i], s[k] - s[i]
        if abs(a[0] * b[1] - a[1] * b[0]) < 1e-6 * (np.dot(a, a) + np.dot(b, b) + 1e-12):
            return True
    return False


def ransac_homography(p, q, tau=3.0, n_iter=None, conf=0.99, max_iter=5000, refit=True,
                      normalize=True, seed=0, min_iter=100):
    """4점 DLT를 쓰는 RANSAC.

    n_iter=None: 적응적 종료 N = log(1-conf) / log(1 - w^4), w = 지금까지의 최고 inlier 비율
    (전부 inlier인 샘플을 conf 확률로 한 번 이상 얻는 데 필요한 추출 횟수).
    n_iter=int: 정확히 그 횟수만큼 추출한다(E4: 20 / 100 / 500).
    min_iter: 적응적 횟수의 하한. 체크포인트로 발견한 문제(Set 1 쌍 1-2): w가 약 0.8이면 공식이
    약 12회만 요구하는데, 초반에 프레임 한쪽에서만 뽑힌 전부-inlier 샘플이 그쪽에만 맞는 H를 만들었다
    (inlier 82개, 체크포인트 오차 9.5 px). 다른 시드는 전체 합의 집합을 찾았다(93개, 1.2 px).
    공식은 outlier 없는 샘플 하나를 보장할 뿐 고르게 퍼진 샘플을 보장하지 않으므로, 싼 추출을
    최소 100회 하게 해서 더 큰 합의 집합이 이길 기회를 준다(시드 10개 모두 93개, 1.18 px).
    refit (PDF 힌트 2): 최고의 4점 샘플은 좋은 모델이 존재한다는 것만 보여 줄 뿐, 그 H는 노이즈가
    있는 4점에 맞춘 것이다. 그 모델의 inlier 전체로 DLT를 다시 풀면 노이즈가 평균되어 줄어든다.
    반환값: H(최종), H4(최고의 4점 모델), inliers 마스크, iters(실제 반복 횟수) 등을 담은 dict.
    """
    rng = np.random.default_rng(seed)
    n = len(p)
    out = {"H": None, "H4": None, "inliers": np.zeros(n, bool), "iters": 0, "n": n}
    if n < 4:
        return out
    best_inl, best_H, best_err = None, None, np.inf
    N = max_iter if n_iter is None else n_iter
    it = 0
    while it < N:
        it += 1
        idx = rng.choice(n, 4, replace=False)
        if _degenerate(p[idx]) or _degenerate(q[idx]):
            continue
        H = dlt(p[idx], q[idx], normalize)
        e = symmetric_transfer_error(H, p, q)
        inl = e < tau
        cnt = inl.sum()
        # 동점이면 inlier 평균 오차로 비교해, 개수가 같을 때 더 정밀한 모델을 고른다
        score_err = e[inl].mean() if cnt else np.inf
        if best_inl is None or cnt > best_inl.sum() or (cnt == best_inl.sum() and score_err < best_err):
            best_inl, best_H, best_err = inl, H, score_err
            if n_iter is None:
                w = cnt / n
                if w >= 1.0:
                    N = max(it, min_iter)
                elif w > 0:
                    N = min(max_iter, max(min_iter, int(np.ceil(np.log(1 - conf) / np.log(1 - w ** 4)))))
    out.update(H4=best_H, iters=it)
    if best_H is None:
        return out
    H = best_H
    if refit and best_inl.sum() >= 4:
        # inlier 전체로 refit하고, 그 H로 inlier를 다시 고르는 과정을 집합이 더 변하지 않을
        # 때까지 반복한다(최대 5회). 한 번으로는 부족하다. 4점 모델의 inlier 집합에는 약간 틀린
        # 모델에서 우연히 tau 안에 든 outlier가 몇 개 섞일 수 있고, 최소제곱 refit을 한 번만
        # 하면 이들에게 끌려간다(합성 테스트: 0.55 px vs 0.19 px).
        for _ in range(5):
            Hr = dlt(p[best_inl], q[best_inl], normalize)
            inl = symmetric_transfer_error(Hr, p, q) < tau
            if inl.sum() < 4 or inl.sum() < best_inl.sum() * 0.9:
                break              # refit 후 지지하는 inlier가 줄어듦: 이전 모델을 유지
            H = Hr
            if np.array_equal(inl, best_inl):
                break
            best_inl = inl
    out.update(H=H, inliers=best_inl)
    return out
