"""Harris와 SIFT가 함께 쓰는 저수준 필터.

과제에서 라이브러리는 입출력, 색 변환, 그리기, numpy.linalg에만 허용되므로
가우시안 스무딩과 기울기를 cv2.GaussianBlur/Sobel 대신 NumPy로 직접 구현한다.
좌표는 모든 곳에서 (x, y) 순서이고, 배열 인덱싱은 img[y, x]이다.
"""
import numpy as np
import cv2


def load_gray(path):
    """이미지를 [0, 1] 범위의 float64 흑백으로 읽는다.

    float64인 이유: DoG는 비슷한 값끼리 빼서 결과가 작으므로 정밀도 손실을 막기 위해서다.
    [0, 1]인 이유: SIFT contrast threshold 같은 임계값이 비트 깊이와 상관없이 같은 의미를
    갖게 하기 위해서다.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)          # 입출력: 허용됨
    if bgr is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)            # 색 변환: 허용됨
    return gray.astype(np.float64) / 255.0


def gaussian_kernel(sigma, radius=None):
    """샘플링 후 정규화한 1차원 가우시안.

    반경 ceil(3*sigma): 3 sigma 밖의 가중치는 최댓값의 1.1% 미만이라, 여기서 잘라도 결과가
    거의 변하지 않으면서 커널을 짧게 유지할 수 있다. 자른 뒤에는 다시 정규화해서(가중치 합 = 1)
    평평한 이미지가 블러 후에도 평평하게 유지되도록 한다.
    """
    if sigma <= 0:
        return np.array([1.0])
    if radius is None:
        radius = int(np.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def _convolve_axis(img, k, axis):
    """reflect 패딩을 쓰는 한 축 방향 1차원 컨볼루션.

    reflect 패딩(… c b | a b c …, 가장자리 픽셀은 반복하지 않음; = cv2.BORDER_REFLECT_101)은
    0 패딩에서 생기는 어두운 테두리를 막는다. 이 테두리가 있으면 이미지 경계를 따라 가짜
    Harris 코너와 DoG 극값이 생긴다.
    픽셀마다 파이썬 루프를 도는 대신, 한 칸씩 민 뷰들의 가중합으로 구현해 벡터화 연산을
    O(K)번만 한다. 커널이 대칭이므로 correlation과 convolution의 결과는 같다.
    """
    r = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    n = img.shape[axis]
    out = np.zeros_like(img, dtype=np.float64)
    for i, w in enumerate(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def convolve_separable(img, kx, ky=None):
    """분리 가능한 커널의 2차원 컨볼루션: 행 방향은 kx, 그다음 열 방향은 ky.

    2차원 가우시안은 1차원 가우시안 두 개로 분해되므로 픽셀당 비용이 O(K^2)이 아니라 O(2K)이다.
    SIFT 옥타브의 맨 위 레벨인 sigma ~ 5(K = 31)에서는 곱셈이 약 15배 줄어든다.
    """
    if ky is None:
        ky = kx
    return _convolve_axis(_convolve_axis(img, kx, axis=1), ky, axis=0)


def gaussian_blur(img, sigma):
    return convolve_separable(img, gaussian_kernel(sigma))


def gradients(img):
    """중심 차분: Ix = (I[x+1] - I[x-1]) / 2, Iy도 같은 방식.

    전방 차분이 아닌 중심 차분을 쓰는 이유: 픽셀을 기준으로 대칭이라 기울기가 그 픽셀 위치에
    정확히 놓인다(반 픽셀 밀림 없음). 이 점은 방향 히스토그램과, 2 px 허용 오차로 채점하는
    키포인트 위치에 중요하다.
    스무딩은 호출하는 쪽에 맡긴다(Harris와 SIFT가 각자의 스케일로 스무딩한다).
    """
    p = np.pad(img, 1, mode="reflect")
    ix = (p[1:-1, 2:] - p[1:-1, :-2]) * 0.5
    iy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 0.5
    return ix, iy
