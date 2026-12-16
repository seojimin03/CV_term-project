"""E1b 정리: 기능을 단계별로 추가한 결과, 최종 버전의 ablation(하나씩 빼 보기), 채택하지 않은 추가 기능.
이득이 frame_000에서만 나온 것이 아닌지 확인하려고 두 번째 프레임(frame_008)에서 baseline과 최종
버전을 다시 비교한다. 결과는 results/E1b/summary.json에 저장한다."""
import sys, json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from exp_e1b import evaluate

FINAL = {"edge_r": 10, "subpixel": True, "ori_refine": True, "scale_window": True, "secondary": True}
steps = [("B0 baseline (lecture)", {}),
         ("B1 + edge rejection", {"edge_r": 10}),
         ("B2 + sub-pixel/scale localization", {"edge_r": 10, "subpixel": True}),
         ("B3 + orientation weighting & peak interpolation", {"edge_r": 10, "subpixel": True, "ori_refine": True}),
         ("B4 + window scaled by sigma", {"edge_r": 10, "subpixel": True, "ori_refine": True, "scale_window": True}),
         ("B5 + secondary orientations (FINAL)", FINAL)]
ablate = [(f"FINAL - {k}", {x: v for x, v in FINAL.items() if x != k}) for k in FINAL]
extra = [("FINAL + soft binning & Gaussian weighting", {**FINAL, "soft": True}),
         ("FINAL + clip 0.2", {**FINAL, "clip": 0.2})]

def agg(rows):
    c = [r["correct"] for r in rows.values()]; p = [r["precision"] for r in rows.values()]
    return {"correct_sum": int(sum(c)), "precision_mean": float(np.nanmean(p)),
            "per_pair": {k: [r["correct"], round(r["precision"], 3)] for k, r in rows.items()}}

res = {"final_cfg": FINAL, "steps": {}, "ablation": {}, "rejected": {}, "frame008": {}}
for group, lst in (("steps", steps), ("ablation", ablate), ("rejected", extra)):
    print(f"\n== {group}")
    for name, cfg in lst:
        a = agg(evaluate(cfg)); res[group][name] = a | {"cfg": cfg}
        pp = "  ".join(f"{k}:{v[0]}/{v[1]:.0%}" for k, v in a["per_pair"].items())
        print(f"{name:<48} correct {a['correct_sum']:>4}  prec {a['precision_mean']:.0%}   {pp}")
print("\n== second frame (frame_008)")
for name, cfg in (("baseline", {}), ("final", FINAL)):
    a = agg(evaluate(cfg, frame="data/set1_e30/frame_008.jpg")); res["frame008"][name] = a
    print(f"{name:<10} correct {a['correct_sum']:>4}  prec {a['precision_mean']:.0%}")
json.dump(res, open(ROOT / "results/E1b/summary.json", "w"), indent=1)
print("saved results/E1b/summary.json")
