"""Frozen SIFT configuration used by E2-E9 (result of E1b, results/E1b/summary.json).

B5 = lecture baseline + edge rejection (r=10) + sub-pixel/scale localization + orientation
weighting & peak interpolation + window scaled by sigma + secondary orientations.
Rejected in E1b: soft binning & Gaussian weighting (precision -8 pp), clip 0.2 (no effect).
"""
DETECT = {"edge_r": 10, "subpixel": True}
DESCRIBE = {"ori_refine": True, "scale_window": True, "secondary": True}
BASELINE_DETECT, BASELINE_DESCRIBE = {}, {}
