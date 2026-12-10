"""Where are the missing /Labels_2D_ir messages on night_rain_0 / night_rain_1, and what is source label N of each IR message?

1. Put every label message on its camera frame number (full frame sequence, empty 0x0 IR frames included).
2. List the gaps (runs of unlabelled frames) per camera and compare RGB vs IR: an extra 4-frame IR gap on an empty-IR
   burst = 4 IR label messages missing there; later matching gaps appear with the IR label number lower by the shift.
3. Check the resulting mapping N = k + shift(k) on far, border-free boxes against N±1, N±2 and plain k-th pairing.
Run from notebooks/cmht/label_sync/ (needs labels_<drive>.pkl, see extract_labels.py). Found 2026-12-10, CMHT_DATASET.md §8.5.
"""
import sys, json, os
sys.path.insert(0, "/home/leonardo.ulloa/projects/ir-world-model/notebooks/cmht/label_sync")
sys.path.insert(0, "/home/leonardo.ulloa/projects/ir-world-model/notebooks/cmht")
import numpy as np
from irwm.utils.paths import load_env
load_env()
import rgb_ir_align as ra
from match3d import load, xyxy

CACHE = os.path.expanduser("~/irwm/cache/cmht/frames")
# first IR label index (k) after each loss, and the shift from there on (N = k + shift); read off the gap lists below
SHIFTS = {"night_rain_0": [(600, 4), (1273, 8), (2378, 12), (3088, 13)],
          "night_rain_1": [(575, 4)]}


def frame_numbers(d, L):
    idx = json.load(open(f"{CACHE}/{d}/index.json"))
    out = {}
    for cam in ("rgb", "thermal"):
        c = idx["cameras"][cam]
        drop = np.array(c["dropped_log_time_ns"], np.int64)
        allt = np.sort(np.r_[np.array(c["log_time_ns"], np.int64), drop])
        T = L[cam][0]
        f = np.searchsorted(allt, T)
        assert (allt[f] == T).all(), "label without an image"
        out[cam] = (f, T, drop)
    return out


def shift_of(d, n):
    s = np.zeros(n, int)
    for j0, sh in SHIFTS[d]:
        s[j0:] = sh
    return s


D = ra.load_all()
M = ra.matched_boxes(ra.pair_frames(D["dusk_clear_0"]))
h = M["rgb"][:, 3] - M["rgb"][:, 1]
A, _ = ra.fit_similarity(M["rgb"][(h > 10) & (h < 90)], M["ir"][(h > 10) & (h < 90)])


def cost(lr, li):  # far, border-free boxes only
    e = []
    for k in lr.keys() & li.keys():
        br, bi = xyxy(lr[k]), xyxy(li[k])
        if 10 < br[3] - br[1] < 90 and br[0] > 5 and br[1] > 5 and br[2] < 1275 and br[3] < 715 \
                and bi[0] > 5 and bi[1] > 5 and bi[2] < 635 and bi[3] < 507:
            e.append(np.abs(ra.map_xyxy(br, A)[0] - bi).mean())
    return float(np.median(e)) if e else np.nan


for d in SHIFTS:
    L = load(d)
    F = frame_numbers(d, L)
    t0 = min(F["rgb"][1][0], F["thermal"][1][0])
    print(f"\n=== {d}: label messages RGB {len(F['rgb'][0])}, IR {len(F['thermal'][0])}")
    print("empty IR frames at t(s):", np.round((F["thermal"][2] - t0) / 1e9, 1).tolist())
    for cam in ("rgb", "thermal"):
        f, T, _ = F[cam]
        st = np.diff(f)
        g = np.where(st > 1)[0]
        print(f"{cam:7s} gaps [label # after gap, t s, frames skipped]:")
        print("   " + "  ".join(f"[{k + 1}, {(T[k + 1] - t0) / 1e9:.1f}, {st[k] - 1}]" for k in g))
    Tr, Lr = L["rgb"]; Ti, Li = L["thermal"]
    n = len(Ti); s = shift_of(d, n)
    assert n + s[-1] == len(Tr), "shifts must add up to the message deficit"
    C = {dlt: np.array([cost(Lr[j + s[j] + dlt], Li[j]) if 0 <= j + s[j] + dlt < len(Tr) else np.nan
                        for j in range(n)]) for dlt in (0, -2, -1, 1, 2)}
    plain = np.array([cost(Lr[j], Li[j]) for j in range(n)])
    edges = [0] + [j0 for j0, _ in SHIFTS[d]] + [n]
    print("box check, median px (far, border-free boxes), per constant-shift segment:")
    print("   IR labels      t(s)         shift  n_box |   N     N-2    N-1    N+1    N+2  | plain k")
    for a, b in zip(edges[:-1], edges[1:]):
        m = {k: np.nanmedian(v[a:b]) if np.isfinite(v[a:b]).any() else np.nan for k, v in C.items()}
        pk = np.nanmedian(plain[a:b]) if np.isfinite(plain[a:b]).any() else np.nan
        print(f"   {a:4d}-{b - 1:4d}  {(Ti[a] - t0) / 1e9:5.1f}-{(Ti[b - 1] - t0) / 1e9:5.1f}  {s[a]:5d}  {np.isfinite(C[0][a:b]).sum():5d} |"
              f" {m[0]:5.2f}  {m[-2]:5.2f}  {m[-1]:5.2f}  {m[1]:5.2f}  {m[2]:5.2f} | {pk:5.2f}")
