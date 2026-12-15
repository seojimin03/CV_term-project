"""E1b summary: forward steps, ablation of the final version, and rejected additions.
Also re-runs baseline vs final on a second frame (frame_008) to check the gain is not specific
to frame_000. Writes results/E1b/summary.json."""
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
