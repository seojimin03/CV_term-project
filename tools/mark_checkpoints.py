"""Hand-mark check points for adjacent frame pairs (PDF 2.3, "Check points").

Usage (on your Mac, inside the venv):
    python tools/mark_checkpoints.py data/set1_e30                 # adjacent pairs 0-1, 1-2, ...
    python tools/mark_checkpoints.py data/set1_e30 --pairs 0-2,2-4  # any pairs (e.g. E7 every 60)

Window "pair": frame i (left) and frame j (right), scaled to fit the screen.
  1. click roughly on a spot in the LEFT frame  -> window "zoom" opens (10x, full resolution)
  2. click the exact pixel in "zoom"              -> point stored in full-resolution coordinates
  3. do the same spot in the RIGHT frame
  repeat 5 times, spread over the overlap.
Keys (in either window):  u = undo   n = next pair   b = previous pair   s = save   q = save and quit
The points are chosen by you on the extracted frames, independent of any matching result, and
saved after every completed point as  <frames>/check_points.json :
    {"0-1": [[x, y, x', y'], ...], ...}   (x, y) in frame_i, (x', y') in frame_j, pixel centres at integers.
Only cv2 drawing / GUI / I/O are used here; this tool is not part of the pipeline.
"""
import argparse, json, pathlib, sys
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("frames")
ap.add_argument("--pairs", default=None)
ap.add_argument("--screen-width", type=int, default=1400, help="width of the pair window in screen pixels")
ap.add_argument("--zoom", type=int, default=10)
ap.add_argument("--redo", default=None, help="comma-separated pairs to clear and mark again, e.g. 7-8,9-10 (old points backed up)")
ap.add_argument("--radius", type=int, default=25, help="half size of the zoom crop in image pixels")
a = ap.parse_args()

root = pathlib.Path(a.frames)
files = sorted(root.glob("frame_*.jpg"))
imgs = [cv2.imread(str(f)) for f in files]
H, W = imgs[0].shape[:2]
pairs = ([tuple(map(int, p.split("-"))) for p in a.pairs.split(",")] if a.pairs
         else [(i, i + 1) for i in range(len(files) - 1)])
out_path = root / "check_points.json"
data = json.load(open(out_path)) if out_path.exists() else {}
if a.redo:
    import shutil, time
    shutil.copy(out_path, out_path.with_name(f"check_points_backup_{time.strftime('%H%M%S')}.json"))
    redo = [tuple(map(int, p.split("-"))) for p in a.redo.split(",")]
    for i, j in redo:
        data.pop(f"{i}-{j}", None)
    pairs = redo
S = a.screen_width / (2 * W)                       # display scale
COLORS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255)]

st = {"k": 0, "half": None, "zoom": None}          # half = (x, y) of a left point waiting for its partner
for k, (i, j) in enumerate(pairs):                 # resume at the first unfinished pair
    if len(data.get(f"{i}-{j}", [])) < 5:
        st["k"] = k; break

def key():
    i, j = pairs[st["k"]]; return f"{i}-{j}"

def save():
    json.dump(data, open(out_path, "w"), indent=1)

def draw():
    i, j = pairs[st["k"]]
    canvas = np.hstack([imgs[i], imgs[j]]).copy()
    pts = data.get(key(), [])
    for n, (x, y, x2, y2) in enumerate(pts):
        c = COLORS[n % len(COLORS)]
        for (px, py) in ((x, y), (x2 + W, y2)):
            cv2.circle(canvas, (int(round(px)), int(round(py))), 7, c, 2, cv2.LINE_AA)
            cv2.putText(canvas, str(n + 1), (int(px) + 9, int(py) - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
    if st["half"]:
        cv2.drawMarker(canvas, (int(st["half"][0]), int(st["half"][1])), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    disp = cv2.resize(canvas, None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
    side = "RIGHT" if st["half"] else "LEFT"
    msg = f"pair {key()}  ({st['k']+1}/{len(pairs)})  points {len(pts)}/5   click {side}   u undo  n/b next/prev  s save  q quit"
    cv2.rectangle(disp, (0, 0), (disp.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(disp, msg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(disp, (int(W * S), 0), (int(W * S), disp.shape[0]), (255, 255, 255), 1)
    cv2.imshow("pair", disp)

def open_zoom(img_idx, cx, cy, offset):
    r, Z = a.radius, a.zoom
    x0, y0 = int(round(cx)) - r, int(round(cy)) - r
    pad = cv2.copyMakeBorder(imgs[img_idx], r, r, r, r, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    crop = pad[y0 + r:y0 + 3 * r + 1, x0 + r:x0 + 3 * r + 1]
    big = cv2.resize(crop, None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)   # keep pixels visible
    for t in range(0, big.shape[0], Z * 5):
        cv2.line(big, (0, t), (big.shape[1], t), (90, 90, 90), 1)
        cv2.line(big, (t, 0), (t, big.shape[0]), (90, 90, 90), 1)
    st["zoom"] = (x0, y0, offset)
    cv2.imshow("zoom", big)

def on_pair(ev, x, y, *_):
    if ev != cv2.EVENT_LBUTTONDOWN:
        return
    if len(data.get(key(), [])) >= 5:
        return                                     # pair already has its five points
    fx, fy = x / S, y / S
    right = fx >= W
    if right != bool(st["half"]):
        return                                     # wrong side: ignore
    i, j = pairs[st["k"]]
    open_zoom(j if right else i, fx - (W if right else 0), fy, right)

def on_zoom(ev, u, v, *_):
    if ev != cv2.EVENT_LBUTTONDOWN or st["zoom"] is None:
        return
    x0, y0, right = st["zoom"]
    Z = a.zoom
    # block k of the zoom shows pixel x0+k, whose centre is at integer x0+k
    px = round(x0 + (u + 0.5) / Z - 0.5, 1)
    py = round(y0 + (v + 0.5) / Z - 0.5, 1)
    if not (0 <= px <= W - 1 and 0 <= py <= H - 1):
        return
    if not right:
        st["half"] = (px, py)
    else:
        x, y = st["half"]; st["half"] = None
        data.setdefault(key(), []).append([x, y, px, py]); save()
        if len(data[key()]) >= 5 and st["k"] < len(pairs) - 1:   # PDF: five points per pair -> next pair
            st["k"] += 1
    st["zoom"] = None
    cv2.destroyWindow("zoom")
    draw()

cv2.namedWindow("pair"); cv2.setMouseCallback("pair", on_pair)
draw()
while True:
    if st["zoom"] is not None:
        cv2.setMouseCallback("zoom", on_zoom)
    c = cv2.waitKey(30) & 0xFF
    if c == ord("q"):
        save(); break
    if c == ord("s"):
        save()
    if c == ord("u"):
        if st["half"]:
            st["half"] = None
        elif data.get(key()):
            data[key()].pop(); save()
        draw()
    if c == ord("n") and st["k"] < len(pairs) - 1:
        st["half"] = None; st["k"] += 1; draw()
    if c == ord("b") and st["k"] > 0:
        st["half"] = None; st["k"] -= 1; draw()
cv2.destroyAllWindows()
done = sum(len(data.get(f"{i}-{j}", [])) >= 5 for i, j in pairs)
print(f"saved {out_path}: {done}/{len(pairs)} pairs have 5 points")
