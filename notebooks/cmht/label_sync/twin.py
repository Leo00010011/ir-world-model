"""IR label N vs RGB label N: align by content (monotone index shift), then measure their time offset."""
import sys
sys.path.insert(0, "/home/leonardo.ulloa/projects/ir-world-model/notebooks/cmht/label_sync")
sys.path.insert(0, "/home/leonardo.ulloa/projects/ir-world-model/notebooks/cmht")
import numpy as np, pickle
from irwm.utils.paths import load_env
load_env()
import rgb_ir_align as ra
from irwm.data.cmht import DRIVES
from match3d import load, xyxy
D = ra.load_all()
P0 = {d: ra.pair_frames(D[d]) for d in DRIVES}
M = ra.matched_boxes(P0["dusk_clear_0"]); h = M["rgb"][:, 3] - M["rgb"][:, 1]; far = (h > 10) & (h < 90)
A, _ = ra.fit_similarity(M["rgb"][far], M["ir"][far])
c, b, v, _ = None, None, None, None
lagf = {}
for d in DRIVES:
    c, b, v, _ = ra.estimate_lag_track(D[d], A); lagf[d] = ra.lag_function(D[d], c, b, v)

def cost(lr, li):
    e = [np.abs(ra.map_xyxy(xyxy(lr[k]), A)[0] - xyxy(li[k])).mean() for k in lr.keys() & li.keys()]
    return float(np.median(e)) if e else np.nan

res = {}
for d in DRIVES:
    L = load(d)
    Tr, Lr = L["rgb"]; Ti, Li = L["thermal"]
    S = len(Tr) - len(Ti)
    n = len(Ti)
    C = np.full((n, S + 1), 5.0)  # uninformative default (no shared objects)
    for j in range(n):
        for s in range(S + 1):
            x = cost(Lr[j + s], Li[j])
            if np.isfinite(x):
                C[j, s] = min(x, 100.0)
    # DP: shift s non-decreasing, small penalty per step
    acc = C[0].copy(); back = np.zeros((n, S + 1), int)
    for j in range(1, n):
        best = np.minimum.accumulate(acc); arg = np.array([np.argmin(acc[:s + 1]) for s in range(S + 1)])
        acc = best + C[j] + 0.5 * (arg != np.arange(S + 1)); back[j] = arg
    s = np.zeros(n, int); s[-1] = int(np.argmin(acc))
    for j in range(n - 1, 0, -1):
        s[j - 1] = back[j, s[j]]
    N = np.arange(n) + s
    off = (Ti - Tr[N]) / 1e6                       # IR label time − RGB label time, same source label N
    tw = np.array([cost(Lr[N[j]], Li[j]) for j in range(n)])
    # nearest-time pairing cost, for comparison
    jn = np.array([int(np.argmin(np.abs(Tr - t))) for t in Ti])
    tn = np.array([cost(Lr[jn[j]], Li[j]) for j in range(n)])
    lag = lagf[d](Tr[N])
    res[d] = dict(Ti=Ti, TrN=Tr[N], off=off, tw=tw, tn=tn, lag=lag, shifts=np.unique(s))
    t = (Tr[N] - Tr[0]) / 1e9
    ok = np.isfinite(tw)
    print(f"\n{d}: RGB {len(Tr)} IR {len(Ti)} labels, index shifts used {np.unique(s).tolist()}")
    print(f"  box mismatch (median px over frames with shared objects): same label N {np.nanmedian(tw):.2f}   nearest time {np.nanmedian(tn):.2f}"
          f"   | 90%: {np.nanpercentile(tw, 90):.1f} vs {np.nanpercentile(tn, 90):.1f}")
    print(f"  offset IR(N) − RGB(N) ms: median {np.median(off):.0f}, min {off.min():.0f}, max {off.max():.0f}")
    print("  t(s) offset / windowed lag: " + "  ".join(
        f"{s0}:{np.median(off[(t >= s0) & (t < s0 + 25)]):.0f}/{np.median(lag[(t >= s0) & (t < s0 + 25)]):.0f}"
        for s0 in range(0, int(t[-1]) + 1, 25) if ((t >= s0) & (t < s0 + 25)).any()))
pickle.dump(res, open("/home/leonardo.ulloa/irwm/cache/cmht/label_sync/twin.pkl", "wb"))
