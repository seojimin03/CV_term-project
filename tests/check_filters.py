"""src/filters.py를 OpenCV와 대조 검증한다(OpenCV는 확인용으로만 허용, 파이프라인에는 쓰지 않음)."""
import sys, pathlib
import numpy as np
import cv2
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from filters import load_gray, gaussian_kernel, gaussian_blur, gradients

img = load_gray(pathlib.Path(__file__).resolve().parents[1] / "data/set1_e30/frame_000.jpg")
print("image", img.shape, img.dtype, f"range {img.min():.3f}..{img.max():.3f}")

ok = True
for sigma in (0.8, 1.6, 2.26, 3.2, 5.0):
    k = gaussian_kernel(sigma)
    mine = gaussian_blur(img, sigma)
    ref = cv2.GaussianBlur(img, (len(k), len(k)), sigma, borderType=cv2.BORDER_REFLECT_101)
    err = np.abs(mine - ref).max()
    ok &= err < 1e-6
    print(f"blur sigma={sigma:<5} kernel={len(k):>2}  sum={k.sum():.12f}  max|mine-cv2|={err:.2e}")

ix, iy = gradients(img)
d = np.array([[-0.5, 0.0, 0.5]])
rx = cv2.filter2D(img, -1, d, borderType=cv2.BORDER_REFLECT_101)
ry = cv2.filter2D(img, -1, d.T, borderType=cv2.BORDER_REFLECT_101)
ex, ey = np.abs(ix - rx).max(), np.abs(iy - ry).max()
ok &= max(ex, ey) < 1e-9
print(f"gradient max|mine-cv2|: Ix {ex:.2e}  Iy {ey:.2e}")

flat = np.full((50, 60), 0.7)
e_flat = np.abs(gaussian_blur(flat, 3.0) - 0.7).max()
ok &= e_flat < 1e-12
print(f"flat image stays flat: max error {e_flat:.2e}")
print("ALL OK" if ok else "MISMATCH")
