import pickle, sys, time
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from scipy.spatial.transform import Rotation as R
import numpy as np
root = "/home/leonardo.ulloa/projects/data/cmht-autonomous-driving/data/"
out = "/home/leonardo.ulloa/irwm/cache/cmht/label_sync/labels_{}.pkl"
for d in sys.argv[1:]:
    t0 = time.time()
    res = {"/Labels_3D": [], "/Labels_2D_front": [], "/Labels_2D_ir": []}
    with open(root + d + ".mcap", "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, ch, m, msg in r.iter_decoded_messages(topics=list(res)):
            dets = []
            for det in msg.detections:
                cls = det.results[0].hypothesis.class_id
                if ch.topic == "/Labels_3D":
                    b = det.bbox; p = b.center.position; q = b.center.orientation
                    yaw = R.from_quat([q.x, q.y, q.z, q.w]).as_euler("ZYX")[0]
                    dets.append((int(det.id), cls, p.x, p.y, p.z, b.size.x, b.size.y, b.size.z, yaw))
                else:
                    b = det.bbox
                    dets.append((int(det.id), cls, b.center.x, b.center.y, b.size_x, b.size_y))
            res[ch.topic].append((m.log_time, dets))
    pickle.dump(res, open(out.format(d), "wb"))
    print(d, {k: len(v) for k, v in res.items()}, f"{time.time() - t0:.0f}s", flush=True)
