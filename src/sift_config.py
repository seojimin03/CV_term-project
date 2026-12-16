"""E2-E9에서 쓰는 고정(frozen) SIFT 설정 (E1b의 결과, results/E1b/summary.json).

B5 = 강의 baseline + 에지 제거(r=10) + sub-pixel/스케일 위치 보정 + orientation 가중 및 피크 보간
+ sigma에 비례하는 윈도우 + 보조 방향.
E1b에서 채택하지 않은 것: soft binning 및 가우시안 가중(precision -8 %p), 0.2 클리핑(효과 없음).
"""
DETECT = {"edge_r": 10, "subpixel": True}
DESCRIBE = {"ori_refine": True, "scale_window": True, "secondary": True}
BASELINE_DETECT, BASELINE_DESCRIBE = {}, {}
