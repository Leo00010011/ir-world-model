import sys
sys.path.insert(0, "/home/leonardo.ulloa/projects/ir-world-model/notebooks/cmht/label_sync")
import numpy as np
from match3d import load
for d in ["dusk_clear_0", "night_rain_0", "night_rain_1", "night_rain_2"]:
    D = load(d)
    T3, L3 = D["3d"]
    print(d, {k: len(v[0]) for k, v in D.items()})
    for cam in ("rgb", "thermal"):
        T2, L2 = D[cam]
        if len(T2) != len(T3):
            continue
        off = (T2 - T3) / 1e6
        sub = np.mean([set(l2) <= set(l3) for l2, l3 in zip(L2, L3)])
        print(f"   {cam:7s} k-th vs k-th: ids ⊆ 3D ids {sub:.1%}   offset ms  median {np.median(off):7.1f}  "
              f"p5 {np.percentile(off, 5):7.1f} p95 {np.percentile(off, 95):7.1f}  max {off.max():7.1f}")
        if d != "dusk_clear_0" or cam == "thermal":
            t = (T3 - T3[0]) / 1e9
            print("      t(s): " + "  ".join(f"{int(s)}:{np.median(off[(t >= s) & (t < s + 25)]):.0f}" for s in range(0, int(t[-1]), 25)))
