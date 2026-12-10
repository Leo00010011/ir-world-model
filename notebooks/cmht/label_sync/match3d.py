"""Which 3D scan produced each stored 2D label? Fit the camera projection, then match by box geometry."""
import pickle, sys
import numpy as np, cv2
from scipy.optimize import least_squares
S = "/home/leonardo.ulloa/irwm/cache/cmht/label_sync/"
TOPIC = {"rgb": "/Labels_2D_front", "thermal": "/Labels_2D_ir"}

def load(d):
    L = pickle.load(open(S + f"labels_{d}.pkl", "rb"))
    out = {}
    for key, top in [("3d", "/Labels_3D"), ("rgb", TOPIC["rgb"]), ("thermal", TOPIC["thermal"])]:
        msgs = sorted(L[top], key=lambda x: x[0])
        out[key] = (np.array([m[0] for m in msgs], dtype=np.int64), [{o[0]: np.array(o[2:], float) for o in m[1]} for m in msgs])
    return out

def corners(b):  # x y z l w h yaw -> 8x3
    x, y, z, l, w, h, yaw = b
    c = np.array([[sx * l / 2, sy * w / 2, sz * h / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return c @ Rz.T + [x, y, z]

def P_of(p):
    fx, fy, cx, cy = p[:4]
    Rm, _ = cv2.Rodrigues(p[4:7]); t = p[7:10]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]) @ np.c_[Rm, t]

def project_box(P, b):  # -> xyxy or None if any corner behind the camera
    X = np.c_[corners(b), np.ones(8)] @ P.T
    if (X[:, 2] <= 0.1).any():
        return None
    uv = X[:, :2] / X[:, 2:]
    return np.r_[uv.min(0), uv.max(0)]

def xyxy(b2):  # cx cy w h -> xyxy
    return np.r_[b2[:2] - b2[2:] / 2, b2[:2] + b2[2:] / 2]

def fit_projection(pairs):
    """pairs: list of (3D box, 2D cxcywh). DLT on centres, then refine on 8-corner bboxes."""
    X = np.array([p[0][:3] for p in pairs]); u = np.array([p[1][:2] for p in pairs])
    A = []
    for (x, y, z), (a, b) in zip(X, u):
        A.append([x, y, z, 1, 0, 0, 0, 0, -a * x, -a * y, -a * z, -a]); A.append([0, 0, 0, 0, x, y, z, 1, -b * x, -b * y, -b * z, -b])
    P0 = np.linalg.svd(np.array(A))[2][-1].reshape(3, 4)
    K, Rm, C = cv2.decomposeProjectionMatrix(P0)[:3]
    K = K / K[2, 2]; C = (C[:3] / C[3]).ravel(); t = -Rm @ C
    if np.linalg.det(Rm) < 0: Rm, t = -Rm, -t
    p0 = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], cv2.Rodrigues(Rm)[0].ravel(), t]
    def res(p):
        P = P_of(p); r = []
        for b3, b2 in pairs:
            pb = project_box(P, b3)
            r.append(pb - xyxy(b2) if pb is not None else np.full(4, 50.0))
        return np.concatenate(r)
    sol = least_squares(res, p0, loss="soft_l1", f_scale=2.0)
    r = np.abs(res(sol.x)).reshape(-1, 4).mean(1)
    return sol.x, r

def nearest_pairs(T3, L3, T2, L2, max_ms=50):
    pairs = []
    for t, l2 in zip(T2, L2):
        k = int(np.argmin(np.abs(T3 - t)))
        if abs(T3[k] - t) / 1e6 <= max_ms:
            for i, b2 in l2.items():
                if i in L3[k]:
                    pairs.append((L3[k][i], b2))
    return pairs

def match(P, T3, L3, T2, L2, win_s=3.0):
    """For each 2D label with boxes: the 3D scan whose projection reproduces it. -> rows (t2, t3, cost, 2nd cost, n)."""
    rows = []
    for t, l2 in zip(T2, L2):
        if not l2:
            continue
        ks = np.where(np.abs(T3 - t) <= win_s * 1e9)[0]
        best = []
        for k in ks:
            if not set(l2) <= set(L3[k]):
                continue
            e = []
            for i, b2 in l2.items():
                pb = project_box(P, L3[k][i])
                if pb is not None:
                    e.append(np.abs(pb - xyxy(b2)).mean())
            if e:
                best.append((np.mean(e), k, len(e)))
        if best:
            best.sort()
            c2 = best[1][0] if len(best) > 1 else np.inf
            rows.append((t, T3[best[0][1]], best[0][0], c2, best[0][2]))
    return np.array(rows, dtype=np.float64).reshape(-1, 5)

if __name__ == "__main__":
    drives = sys.argv[1:]
    data = {d: load(d) for d in drives}
    for d in drives:
        T3 = data[d]["3d"][0]
        print(f"{d}: 3D msgs {len(T3)}, RGB labels {len(data[d]['rgb'][0])}, IR labels {len(data[d]['thermal'][0])}")
    ref = "dusk_clear_0" if "dusk_clear_0" in drives else drives[0]
    out = {}
    for cam in ("rgb", "thermal"):
        T3, L3 = data[ref]["3d"]; T2, L2 = data[ref][cam]
        pr = nearest_pairs(T3, L3, T2, L2)
        p, r = fit_projection(pr)
        print(f"\n[{cam}] projection fitted on {ref} ({len(pr)} boxes, nearest-time pairs): residual median {np.median(r):.2f} px, "
              f"90% {np.percentile(r, 90):.2f} px  fx,fy,cx,cy={np.round(p[:4], 1).tolist()}")
        for d in drives:
            T3, L3 = data[d]["3d"]; T2, L2 = data[d][cam]
            m = match(P_of(p), T3, L3, T2, L2)
            # refit per drive on the matched (content-based) pairs, then re-match
            pr2 = []
            for t2, t3, c, c2, n in m:
                if c < 5:
                    j = int(np.searchsorted(T2, int(t2))); k = int(np.searchsorted(T3, int(t3)))
                    pr2 += [(L3[k][i], b) for i, b in L2[j].items() if i in L3[k]]
            pd, rd = fit_projection(pr2[:4000]) if len(pr2) > 50 else (p, None)
            m = match(P_of(pd), T3, L3, T2, L2)
            out[d, cam] = m
            off = (m[:, 0] - m[:, 1]) / 1e6
            conf = (m[:, 3] - m[:, 2]) > 1.0
            print(f"  {d:13s} labels matched {len(m):5d}  best cost median {np.median(m[:, 2]):.2f} px  confident {conf.mean():.0%}  "
                  f"offset (2D label time − 3D scan time) on confident: median {np.median(off[conf]):7.1f} ms  "
                  f"p5 {np.percentile(off[conf], 5):7.1f}  p95 {np.percentile(off[conf], 95):7.1f}")
    pickle.dump(out, open(S + "match_" + "_".join(drives) + ".pkl", "wb"))
