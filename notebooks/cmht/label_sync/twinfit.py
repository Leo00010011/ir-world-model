import sys, pickle
sys.path.insert(0, "/home/leonardo.ulloa/projects/ir-world-model/notebooks/cmht/label_sync")
sys.path.insert(0, "/home/leonardo.ulloa/projects/ir-world-model/notebooks/cmht")
import numpy as np
import rgb_ir_align as ra
from match3d import load, xyxy
tw = pickle.load(open("/home/leonardo.ulloa/irwm/cache/cmht/label_sync/twin.pkl", "rb"))
for d in ["dusk_clear_0", "night_rain_0", "night_rain_1", "night_rain_2"]:
    L = load(d); Tr, Lr = L["rgb"]; Ti, Li = L["thermal"]
    idx = {t: k for k, t in enumerate(Tr)}
    N = [idx[t] for t in tw[d]["TrN"]]
    R_, I_, T_ = [], [], []
    for j, n in enumerate(N):
        for k in Lr[n].keys() & Li[j].keys():
            br, bi = xyxy(Lr[n][k]), xyxy(Li[j][k])
            if 10 < br[3] - br[1] < 90 and not ra.touches(br, "rgb") and not ra.touches(bi, "thermal"):
                R_.append(br); I_.append(bi); T_.append((Tr[n] - Tr[0]) / 1e9)
    R_, I_, T_ = map(np.array, (R_, I_, T_))
    A_, inl = ra.fit_similarity(R_, I_)
    e = np.abs(ra.map_xyxy(R_, A_) - I_).mean(1)
    print(f"{d:13s} twins far {len(R_):5d}  fit {({k: round(v, 3) for k, v in ra.describe(A_).items()})}  inliers {inl.mean():.0%}  "
          f"median err {np.median(e):.1f} px")
    # error over time under this fit
    print("     t(s): " + "  ".join(f"{int(s)}:{np.median(e[(T_ >= s) & (T_ < s + 50)]):.0f}" for s in range(0, int(T_.max()) + 1, 50) if ((T_ >= s) & (T_ < s + 50)).sum() > 5))
