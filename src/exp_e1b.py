"""E1b: SIFT 디스크립터를 한 번에 하나씩 바꿔 가며 개선한다 (테스트 쌍은 test_pairs.py로 만든다).

모든 설정이 같은 프레임(set1 frame_000), 같은 복사본(1.5/2/3배 축소, 15/30/90도 회전),
같은 매처(ratio 0.8)를 쓴다. 회전 복사본의 검은 모서리는 마스킹하지 않는다(한 번 정해서 모든
행에 똑같이 적용). 그래서 설정끼리 다른 점은 켜고 끈 기능 하나뿐이다.
정답 매칭 수 / precision 외에, *다음* 실패 원인을 짚어 주는 진단값 세 가지를 함께 잰다:
  repeat   : A의 키포인트를 T로 옮겼을 때 2 px 안에 B의 키포인트가 있는 비율
             (검출기 반복률: 짝이 아예 없으면 디스크립터가 할 수 있는 일이 없다)
  ori_err  : 그렇게 반복된 쌍에서 |orientation(B) - orientation(A) - 실제 회전각|의 중앙값
  near_miss: 2-6 px 어긋난 매칭의 비율 (특징은 맞게 찾았지만 위치가 부정확한 경우)
"""
import sys, json, pathlib, argparse
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from filters import load_gray
from sift_detect import detect_sift
from sift_desc import describe
from match import match_nn_ratio
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES

DET_KEYS = ("edge_r", "subpixel")

def feats(g, cfg):
    k, _ = detect_sift(g, **{x: cfg[x] for x in DET_KEYS if x in cfg})
    d, idx, ang = describe(g, k, **{x: v for x, v in cfg.items() if x not in DET_KEYS})
    return k[idx, :2], d, ang

def evaluate(cfg, frame="data/set1_e30/frame_000.jpg", ratio=0.8):
    img = load_gray(ROOT / frame)
    xa, da, aa = feats(img, cfg)
    rows = {}
    pairs = [(f"down{f}", downscaled_copy(img, f), 0.0) for f in FACTORS] + \
            [(f"rot{a}", rotated_copy(img, a), float(a)) for a in ANGLES]
    for name, (cp, T), deg in pairs:
        xb, db, ab = feats(cp, cfg)
        m, _ = match_nn_ratio(da, db, ratio)
        ok = correct_matches(xa, xb, m, T)
        p = np.c_[xa, np.ones(len(xa))] @ T.T; q = p[:, :2] / p[:, 2:]
        dist = np.linalg.norm(q[:, None] - xb[None], axis=2)
        nn = dist.argmin(1); rep = dist[np.arange(len(xa)), nn] < 2
        # cv2로 +deg 회전(화면에서 반시계 방향)하면 이미지 좌표계의 각도는 -deg만큼 바뀐다(이미지 y축이 아래 방향이라서)
        dang = np.angle(np.exp(1j * (ab[nn[rep]] - aa[rep] + np.radians(deg))))
        e = np.linalg.norm(q[m[:, 0]] - xb[m[:, 1]], axis=1) if len(m) else np.zeros(0)
        rows[name] = {"kp_a": int(len(xa)), "kp_b": int(len(xb)), "matches": int(len(m)),
                      "correct": int(ok.sum()), "precision": float(ok.mean()) if len(ok) else float("nan"),
                      "repeat": float(rep.mean()), "ori_err_deg": float(np.degrees(np.median(np.abs(dang)))) if rep.any() else None,
                      "near_miss": float(np.mean((e >= 2) & (e < 6))) if len(e) else 0.0}
    return rows

def show(name, rows):
    print(f"\n[{name}]")
    print(f"{'pair':<8}{'kpA':>5}{'kpB':>5}{'match':>6}{'corr':>6}{'prec':>6}{'rep':>6}{'oriErr':>7}{'near':>6}")
    for k, r in rows.items():
        oe = f"{r['ori_err_deg']:.1f}" if r["ori_err_deg"] is not None else "-"
        print(f"{k:<8}{r['kp_a']:>5}{r['kp_b']:>5}{r['matches']:>6}{r['correct']:>6}{r['precision']:>6.0%}{r['repeat']:>6.0%}{oe:>7}{r['near_miss']:>6.0%}")
    c = [r["correct"] for r in rows.values()]; p = [r["precision"] for r in rows.values()]
    print(f"{'sum/mean':<8}{'':>16}{sum(c):>6}{np.nanmean(p):>6.0%}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", default="{}"); ap.add_argument("--name", default="run")
    a = ap.parse_args()
    cfg = json.loads(a.cfg); rows = evaluate(cfg); show(a.name, rows)
    out = ROOT / "results/E1b"; out.mkdir(parents=True, exist_ok=True)
    json.dump({"cfg": cfg, "rows": rows}, open(out / f"{a.name}.json", "w"), indent=1)
