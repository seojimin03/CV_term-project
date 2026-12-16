"""실험마다 명령 하나:  python src/run.py --exp E1a | E1b | E2 | ... | E9 | panorama
(E1a, E3, E7은 data/set1_e30/check_points.json에 손으로 표시한 체크포인트를 읽는다)
보고서의 모든 숫자는 여기서 저장하는 results/<EXP>.json에서 나온다. 시드는 고정이다."""
import sys, json, pathlib, argparse, time
import numpy as np
import cv2
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from filters import load_gray
from pipeline import features, load_color, pairwise, composite
from match import match_nn_ratio
from homography import ransac_homography, symmetric_transfer_error, project
from chain import chain_homographies, compute_canvas, frame_corners
from warp import warp_inverse, warp_forward, footprint

OUT = ROOT / "results"; FIG = OUT / "figs"; FIG.mkdir(parents=True, exist_ok=True)

def frames(folder):
    files = sorted((ROOT / folder).glob("frame_*.jpg"))
    return files, [load_gray(f) for f in files]

def save(name, obj):
    json.dump(obj, open(OUT / f"{name}.json", "w"), indent=1, default=float)
    print(f"saved results/{name}.json")

def n_needed(w, p=0.99):
    """전부 inlier인 4점 샘플을 확률 p로 한 번 얻는 데 필요한 추출 횟수 (w = 0이면 inf)."""
    if w <= 0: return float("inf")
    if w >= 1: return 1.0
    return float(np.log(1 - p) / np.log(1 - w ** 4))

def e2(folder="data/set1_e30"):
    _, gray = frames(folder)
    F = [features(g) for g in gray]
    res = {}
    for ratio in (None, 0.6, 0.75, 0.9):
        rows = []
        for i in range(len(F) - 1):
            (xa, da), (xb, db) = F[i], F[i + 1]
            m, _ = match_nn_ratio(da, db, ratio)
            r = ransac_homography(xa[m[:, 0]], xb[m[:, 1]], tau=3.0, max_iter=20000, seed=0)
            w = float(r["inliers"].mean()) if len(m) else 0.0
            rows.append({"pair": f"{i}-{i+1}", "matches": len(m), "inliers": int(r["inliers"].sum()),
                         "inlier_ratio": w, "iters_adaptive": int(r["iters"]), "iters_needed_p99": n_needed(w)})
        key = "off" if ratio is None else str(ratio)
        res[key] = {"pairs": rows, "mean": {k: float(np.mean([x[k] for x in rows])) for k in
                    ("matches", "inliers", "inlier_ratio", "iters_adaptive", "iters_needed_p99")},
                    "min_inlier_ratio": float(min(x["inlier_ratio"] for x in rows))}
        mm = res[key]["mean"]
        print(f"ratio {key:>5}: matches {mm['matches']:.0f}  inliers {mm['inliers']:.0f}  ratio {mm['inlier_ratio']:.0%} "
              f"(min {res[key]['min_inlier_ratio']:.0%})  iters adaptive {mm['iters_adaptive']:.0f}  needed {mm['iters_needed_p99']:.0f}")
    save("E2", res)

def e4(folder="data/set1_e30", runs=10):
    _, gray = frames(folder)
    F = [features(g) for g in gray]
    M = []
    for i in range(len(F) - 1):
        (xa, da), (xb, db) = F[i], F[i + 1]
        m, _ = match_nn_ratio(da, db, 0.8); M.append((xa[m[:, 0]], xb[m[:, 1]]))
    res = {}
    for it in (20, 100, 500):
        for tau in (1.0, 3.0, 10.0):
            per_pair = []
            for p, q in M:
                inl, inl3 = [], []
                for seed in range(runs):
                    r = ransac_homography(p, q, tau=tau, n_iter=it, seed=seed)
                    inl.append(int(r["inliers"].sum()))
                    # 공통 기준 tau = 3 px로도 센다: tau가 다르면 inlier 수를 서로 비교할 수 없기 때문
                    inl3.append(int((symmetric_transfer_error(r["H"], p, q) < 3.0).sum()) if r["H"] is not None else 0)
                per_pair.append({"inliers_mean": float(np.mean(inl)), "inliers_std": float(np.std(inl)),
                                 "at_tau3_mean": float(np.mean(inl3)), "at_tau3_std": float(np.std(inl3))})
            k = f"iter{it}_tau{int(tau)}"
            agg = {x: float(np.mean([pp[x] for pp in per_pair])) for x in per_pair[0]}
            res[k] = {"pairs": per_pair, "mean": agg}
            print(f"{k:<14} inliers {agg['inliers_mean']:6.1f} ± {agg['inliers_std']:4.2f}   at tau3 {agg['at_tau3_mean']:6.1f} ± {agg['at_tau3_std']:4.2f}")
    save("E4", res)

def _setup(folder, ref="middle"):
    files, gray = frames(folder)
    Hs, stats, raw = pairwise(gray)
    r = len(files) // 2 if ref == "middle" else 0
    return files, gray, Hs, stats, raw, r

def e5(folder="data/set1_e30"):
    files, gray, Hs, _, _, r = _setup(folder)
    Href = chain_homographies(Hs, r)
    sizes = [(g.shape[1], g.shape[0]) for g in gray]
    W, Hc, T, ok = compute_canvas(Href, sizes)
    res = {}
    for fwd in (False, True):
        for interp in ("nearest", "bilinear"):
            holes = []
            for i, g in enumerate(gray):
                H = T @ Href[i]
                fp = footprint(H, g.shape[1], g.shape[0], (W, Hc))
                _, filled = (warp_forward if fwd else warp_inverse)(g, H, (W, Hc), interp)
                holes.append(int((fp & ~filled).sum()))
            k = f"{'forward' if fwd else 'inverse'}_{interp}"
            res[k] = {"holes_per_frame": holes, "holes_total": int(sum(holes))}
            print(f"{k:<18} holes total {sum(holes):>9}   per frame {holes}")
    # 프레임마다 늘어난 정도(면적 비율): 구멍 수와 확대율의 관계를 보기 위함
    res["area_stretch"] = [float(_area(T @ Href[i], *sizes[i]) / (sizes[i][0] * sizes[i][1])) for i in range(len(gray))]
    save("E5", res)
    # 그림: 마지막 프레임, 순방향 nearest vs 역방향 bilinear, 일부 영역만 잘라서
    i = len(gray) - 1; H = T @ Href[i]
    c = load_color(files[i])
    a, ma = warp_forward(c, H, (W, Hc), "nearest"); b, mb = warp_inverse(c, H, (W, Hc), "bilinear")
    # 원본 프레임에서 텍스처가 많은 가운데 부분(책)이 캔버스에 놓이는 곳 주변을 자른다
    cx, cy = [int(v) for v in project(H, np.array([[700.0, 420.0]]))[0]]
    crop = lambda im: (np.clip(im[cy - 150:cy + 150, cx - 200:cx + 200], 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(FIG / "E5_last_frame_forward_nearest_vs_inverse_bilinear.png"), np.hstack([crop(a), 255 * np.ones((300, 6, 3), np.uint8), crop(b)]))

def _area(H, w, h):
    c = np.column_stack([frame_corners(w, h), np.ones(4)]) @ H.T
    p = c[:, :2] / c[:, 2:3]
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

def e6(folder="data/set1_e30"):
    files, gray, Hs, _, _, r = _setup(folder)
    Href = chain_homographies(Hs, r)
    color = [load_color(f) for f in files]
    res = {}; crops = []
    for band in (0, 10, 50, 200, None):
        st = {}
        pano, mask, info = composite(color, Href, r, band=band, stats=st)
        k = "whole" if band is None else f"band{band}"
        res[k] = {"ghost_mean": float(np.mean(st["ghost"])), "seam_step_mean": float(np.mean(st["seam"])),
                  "misalign_mean": float(np.mean(st["misalign"])), "per_overlap": st}
        print(f"{k:<8} ghost {res[k]['ghost_mean']:.4f}  seam step {res[k]['seam_step_mean']:.4f}  (misalignment |I1-I2| {res[k]['misalign_mean']:.4f})")
        img = (np.clip(pano, 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(str(OUT / f"E6_panorama_{k}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        crops.append(img)
    save("E6", res)

def e8(folder="data/set1_e30"):
    files, gray, Hs, _, _, _ = _setup(folder)
    sizes = [(g.shape[1], g.shape[0]) for g in gray]
    n = len(gray); res = {}
    # 순수 회전 호모그래피에서 추정한 초점 거리 (그래프의 theta 축을 구할 때만 사용)
    w, h = sizes[0]; f = 1005.0 * w / 1280; cx, cy = (w - 1) / 2, (h - 1) / 2
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]); Ki = np.linalg.inv(K)
    for name, ref in (("first", 0), ("middle", n // 2)):
        Href = chain_homographies(Hs, ref)
        stretch, theta, behind = [], [], []
        for i in range(n):
            c = np.column_stack([frame_corners(*sizes[i]), np.ones(4)]) @ Href[i].T
            behind.append(bool(np.any(c[:, 2] <= 1e-6)))
            stretch.append(float(_area(Href[i], *sizes[i]) / (sizes[i][0] * sizes[i][1])) if not behind[-1] else None)
            M = Ki @ Href[i] @ K; U, _, Vt = np.linalg.svd(M); R = U @ Vt
            theta.append(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))
        try:
            W, Hc, T, ok = compute_canvas(Href, sizes)
            canvas = [W, Hc]; dropped = [int(i) for i in np.nonzero(~ok)[0]]; err = None
        except ValueError as e:
            canvas, dropped, err = None, None, str(e)
        res[name] = {"ref": ref, "stretch": stretch, "theta_deg": theta, "corner_behind_camera": behind,
                     "canvas": canvas, "dropped": dropped, "error": err,
                     "cos3_prediction": [float(1 / np.cos(np.radians(t)) ** 3) if t < 89 else None for t in theta]}
        fin = [s for s in stretch if s is not None]
        print(f"ref {name:<6} canvas {canvas}  dropped {dropped}  err {err}")
        print("   theta", [round(t, 1) for t in theta]); print("   stretch", [None if s is None else round(s, 2) for s in stretch])
    save("E8", res)

def e9(folder="data/set2_e30"):
    files, gray, Hs, stats, raw, r = _setup(folder)
    for s in stats:
        print(f"  {s['pair']:>6}: matches {s['matches']:>4} inliers {s['inliers']:>4} ({s['inlier_ratio']:.0%}) iters {s['ransac_iters']}")
    res = {"pairs": stats}
    try:
        Href = chain_homographies(Hs, r)
        color = [load_color(f) for f in files]
        pano, mask, info = composite(color, Href, r)
        cv2.imwrite(str(OUT / "E9_panorama_set2.jpg"), (np.clip(pano, 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
        res["canvas"] = info
    except Exception as e:
        res["composite_error"] = str(e); print("composite failed:", e)
    # 모든 쌍의 inlier / outlier 그림 (초록 = inlier, 빨강 = outlier)을 프레임 i 위에 그린다
    for i, rw in enumerate(raw):
        im = cv2.imread(str(files[i]))
        for (x, y), (x2, y2), ok in zip(rw["xa"], rw["xb"], rw["inliers"]):
            col = (0, 200, 0) if ok else (0, 0, 255)
            cv2.line(im, (int(x), int(y)), (int(x2), int(y2)), col, 1, cv2.LINE_AA); cv2.circle(im, (int(x), int(y)), 3, col, -1)
        cv2.imwrite(str(FIG / f"E9_inliers_pair{i:02d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    save("E9", res)


CP = "data/set1_e30/check_points.json"

def _cp():
    d = json.load(open(ROOT / CP))
    return {tuple(map(int, k.split("-"))): np.array(v, float) for k, v in d.items()}

def _reproj(H, P):
    return float(np.linalg.norm(project(H, P[:, :2]) - P[:, 2:], axis=1).mean())

def e1a(folder="data/set1_e30", tol=3.0):
    """Harris(고정 스케일) vs SIFT 검출기 비교, 둘 다 frozen 디스크립터를 쓴다.
    인접 쌍: 정답 = 손으로 표시한 체크포인트 5개에 DLT로 맞춘 H. |H_gt p - q| < tol(3 px)이면
    정답 매칭이다. 축소 복사본: test_pairs의 정확한 T를 쓴다(2 px)."""
    sys.path.insert(0, str(ROOT))
    from test_pairs import downscaled_copy, correct_matches, FACTORS
    from homography import dlt
    _, gray = frames(folder); cp = _cp(); res = {}
    for det in ("harris", "sift"):
        F = [features(g, det) for g in gray]
        adj = []
        for (i, j), P in sorted(cp.items()):
            (xa, da), (xb, db) = F[i], F[j]
            m, _ = match_nn_ratio(da, db, 0.8)
            Hgt = dlt(P[:, :2], P[:, 2:])
            ok = np.linalg.norm(project(Hgt, xa[m[:, 0]]) - xb[m[:, 1]], axis=1) < tol if len(m) else np.zeros(0, bool)
            err = np.linalg.norm(project(Hgt, xa[m[:, 0]]) - xb[m[:, 1]], axis=1) if len(m) else np.zeros(0)
            adj.append({"pair": f"{i}-{j}", "kp": [len(xa), len(xb)], "matches": len(m), "correct": int(ok.sum()),
                        "precision": float(ok.mean()) if len(ok) else float("nan"),
                        # 민감도: H_gt는 손으로 찍은 점 5개로만 구해서, 그 점들에서 먼 곳에서는 H_gt 자체가 ~1-3 px 틀린다.
                        # 그래서 더 느슨한 허용 오차에서의 precision도 함께 보고한다
                        "precision_tol5": float((err < 5).mean()) if len(err) else float("nan"),
                        "precision_tol8": float((err < 8).mean()) if len(err) else float("nan")})
        down = {}
        img = gray[0]; x0, d0 = F[0]
        for f in FACTORS:
            cpy, T = downscaled_copy(img, f)
            x1, d1 = features(cpy, det)
            m, _ = match_nn_ratio(d0, d1, 0.8); ok = correct_matches(x0, x1, m, T)
            down[f"down{f}"] = {"kp": [len(x0), len(x1)], "matches": len(m), "correct": int(ok.sum()),
                                "precision": float(ok.mean()) if len(ok) else float("nan")}
        res[det] = {"adjacent": adj, "adjacent_mean": {"correct": float(np.mean([a["correct"] for a in adj])),
                    "precision": float(np.nanmean([a["precision"] for a in adj])),
                    "precision_tol5": float(np.nanmean([a["precision_tol5"] for a in adj])),
                    "precision_tol8": float(np.nanmean([a["precision_tol8"] for a in adj]))}, "downscaled": down}
        am = res[det]["adjacent_mean"]
        print(f"{det:<7} adjacent: correct {am['correct']:.1f}/pair  precision {am['precision']:.0%} (tol5 {am['precision_tol5']:.0%}, tol8 {am['precision_tol8']:.0%})  " +
              "  ".join(f"{k}: {v['correct']} ({v['precision']:.0%})" for k, v in down.items()))
    save("E1a", res)

def e3(folder="data/set1_e30", seeds=10):
    """4점 RANSAC 모델 vs 모든 inlier로 refit한 모델을, Hartley 정규화를 한 경우와 안 한 경우로 비교한다.
    오차 = 체크포인트 5개에서의 평균 거리 (프레임 i의 점에 H를 적용한 위치 vs 프레임 j에 표시한 점).
    한 번 운 좋게 뽑힌 결과로 비교하지 않도록 쌍마다 시드 10개를 쓴다."""
    _, gray = frames(folder); cp = _cp()
    F = [features(g) for g in gray]
    rows = {k: [] for k in ("4pt_norm", "refit_norm", "4pt_raw", "refit_raw")}
    cond = {"norm": [], "raw": []}
    for (i, j), P in sorted(cp.items()):
        (xa, da), (xb, db) = F[i], F[j]
        m, _ = match_nn_ratio(da, db, 0.8); p, q = xa[m[:, 0]], xb[m[:, 1]]
        for norm in (True, False):
            e4, er = [], []
            for sd in range(seeds):
                r = ransac_homography(p, q, tau=3.0, normalize=norm, seed=sd)
                e4.append(_reproj(r["H4"], P)); er.append(_reproj(r["H"], P))
            tag = "norm" if norm else "raw"
            rows[f"4pt_{tag}"].append(float(np.mean(e4))); rows[f"refit_{tag}"].append(float(np.mean(er)))
        # PDF 힌트 1: 이 쌍의 매칭으로 만든 A의 조건수(condition number), 원본 픽셀 vs 정규화
        from homography import normalize_points
        def condA(a, b):
            x, y, u, v = a[:, 0], a[:, 1], b[:, 0], b[:, 1]; z, o = np.zeros_like(x), np.ones_like(x)
            A = np.vstack([np.column_stack([-x, -y, -o, z, z, z, u * x, u * y, u]), np.column_stack([z, z, z, -x, -y, -o, v * x, v * y, v])])
            sv = np.linalg.svd(A, compute_uv=False); return float(sv[0] / sv[-2])
        pn, _ = normalize_points(p); qn, _ = normalize_points(q)
        cond["raw"].append(condA(p, q)); cond["norm"].append(condA(pn, qn))
    res = {k: {"per_pair": v, "mean": float(np.mean(v)), "median": float(np.median(v)), "max": float(np.max(v))} for k, v in rows.items()}
    res["condition_number_sigma1_over_sigma8"] = {k: float(np.median(v)) for k, v in cond.items()}
    for k in rows: print(f"{k:<11} mean {res[k]['mean']:.2f} px  median {res[k]['median']:.2f}  max {res[k]['max']:.2f}")
    print("cond(A) median: raw %.2e  normalized %.2e" % (res["condition_number_sigma1_over_sigma8"]["raw"], res["condition_number_sigma1_over_sigma8"]["norm"]))
    save("E3", res)

def e7():
    """프레임 간격 5 / 15 / 30 / 60: 쌍마다의 inlier 수와 끝 프레임에서의 누적 오차.

    기준 프레임은 모든 간격에서 원본 프레임 240(가운데)이고, 끝 프레임은 원본 0과 480이다.
    누적 오차(주 지표) = 가장 촘촘한 체인(5 간격)에 대한 상대 drift. 끝 프레임의 5x5 격자점을
    해당 간격의 체인으로 기준 프레임에 옮기고, 5 간격 체인으로 다시 끝 프레임에 되돌린 뒤, 평균
    이동량을 끝 프레임 픽셀 단위로 잰다(그래서 끝 프레임이 6배 늘어나는 것이 숫자를 부풀리지 않는다).
    한계: 5 간격은 비교 기준일 뿐 정답이 아니다. 정답 기반 방법도 시도했지만 버렸다. 쌍마다 손으로
    표시한 5점에 맞춘 호모그래피(30 간격)를 체인으로 이으면 그것 자체가 마지막 프레임에서 ~340 px
    어긋난다. 5점 피팅은 점들 바깥으로 외삽하면 부정확하고, 그 오차가 8번의 행렬 곱을 따라 곱해지기
    때문이다(gt_chain으로 남겨 둠).
    """
    from homography import dlt
    cp = _cp()
    Hgt = [dlt(cp[(i, i + 1)][:, :2], cp[(i, i + 1)][:, 2:]) for i in range(16)]
    gt_ref = chain_homographies(Hgt, 8)
    w, h = 1280, 720
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 5), np.linspace(0, h - 1, 5)); grid = np.column_stack([gx.ravel(), gy.ravel()])
    chains, res = {}, {}
    for n in (5, 15, 30, 60):
        folder = f"data/set1_e{n}"
        src = [x["src_frame"] for x in json.load(open(ROOT / folder / "summary.json"))["saved"]]
        _, gray = frames(folder)
        Hs, stats, _ = pairwise(gray)
        r, last = src.index(240), src.index(480)
        Href = chain_homographies(Hs, r)
        chains[n] = (Href[0], Href[last])
        inl = [x["inliers"] for x in stats]
        res[f"every{n}"] = {"frames": len(gray), "pairs": len(stats), "products_ref_to_end": last - r,
                            "inliers_mean": float(np.mean(inl)), "inliers_min": int(np.min(inl)),
                            "inlier_ratio_mean": float(np.mean([x["inlier_ratio"] for x in stats])),
                            "gt_chain_err_last_refpx": float(np.linalg.norm(project(Href[last], grid) - project(gt_ref[16], grid), axis=1).mean()),
                            "pairs_detail": stats}
    for n in (5, 15, 30, 60):
        out = {}
        for end, idx in (("first", 0), ("last", 1)):
            Hn, H5 = chains[n][idx], chains[5][idx]
            back = project(np.linalg.inv(H5), project(Hn, grid))
            out[f"drift_vs_every5_{end}_px"] = float(np.linalg.norm(back - grid, axis=1).mean())
        res[f"every{n}"].update(out)
        rr = res[f"every{n}"]
        print(f"every {n:>2}: frames {rr['frames']:>3}  H products ref->end {rr['products_ref_to_end']:>2}  inliers/pair {rr['inliers_mean']:6.1f} (min {rr['inliers_min']})  "
              f"drift vs every5: first {out['drift_vs_every5_first_px']:5.2f} px  last {out['drift_vs_every5_last_px']:5.2f} px")
    save("E7", res)

def e1b():
    """E1b: 테스트 쌍에서 단계별 추가, ablation, 채택하지 않은 변경 -> results/E1b/summary.json."""
    import runpy
    runpy.run_path(str(ROOT / "src/exp_e1b_ablation.py"), run_name="__main__")

def panorama():
    """선택한 설정으로 만드는 최종 Set 1 파노라마 -> results/panorama_set1_final.png (+ .json)."""
    import runpy
    runpy.run_path(str(ROOT / "src/run_first_panorama.py"), run_name="__main__")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True)
    a = ap.parse_args(); t = time.time()
    {"E1a": e1a, "E1b": e1b, "panorama": panorama, "E3": e3, "E7": e7, "E2": e2, "E4": e4, "E5": e5, "E6": e6, "E8": e8, "E9": e9}[a.exp]()
    print(f"{a.exp} done in {time.time() - t:.0f}s")
