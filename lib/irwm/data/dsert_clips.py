"""World-model clips over the DSERT-RoLL test split (2026-12-14): the KAIST multi-step protocol on DSERT.

DSERT-RoLL is 10 Hz video with **every frame labelled** (``irwm.data.dsert``). A clip is one annotated target frame
``T`` plus the frames the roll-outs of horizons 1..``max_horizon`` read before it, one every ``stride`` frames::

    frames = (T - (max_horizon + n_context - 1)·s, …, T - s, T)       # ascending, the last one is the target

Defaults: ``s = 2`` (0.2 s per step, the same step as KAIST's 5 Hz and inside DINO-Foresight's 0.118–0.235 s
training range), ``n_context = 4`` (DINO-Foresight's ``sequence_length - 1``), ``max_horizon = 3``, so 7 frames
``T-12, T-10, …, T``. Horizon ``h`` reads the context ``T-(h+3)s … T-hs`` and forecasts ``T`` in ``h`` steps
(``projects/detection/wm_dsert_rollout.py``); every horizon is scored on the same targets with the same GT.

Selection rule (the KAIST condition-D analogue):

- the split is ``dsert_v1`` **test** (the official val, 58 sequences); one clip set is shared by both cameras;
- within each sequence the candidate targets are ``T = first + span, first + span + e, …`` with ``first`` the
  sequence's first labelled frame, ``span = (max_horizon + n_context - 1)·s`` and ``e = target_every`` (default 5
  frames = 0.5 s), so the earliest context frame is a labelled frame and targets are 0.5 s apart;
- every frame of the clip must be in ``label.pkl`` (contiguous labelled frames; DSERT labels every frame, so this
  only guards against gaps);
- the target must hold **≥ 1 visible box in both cameras** under the common field of view (``DsertSplit`` records,
  any class: bike counts whether or not it is merged into pedestrian).

Clips overlap in time (targets 0.5 s apart, span 1.2 s); that is intended: every target is a distinct labelled frame
and the context frames are only inputs. ``image_id = seq_no·1000 + frame_idx`` is the same instant in both cameras.

The committed set is ``irwm/data/clip_sets/<name>.json`` (default ``dsert_test_s2_c4h3``) and is read with
``DsertClipSet.load(name)`` (no dataset or env var needed). DSERT staging copies whole image directories per camera,
so no frame list is written. Rebuild with::

    uv run python -m irwm.data.dsert_clips            # reads $IRWM_DATA_ROOT/dsert-roll (labels only)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import irwm.data

FORMAT = "irwm.dsert_clips/1"
FPS = 10
DEFAULT_STRIDE = 2
DEFAULT_N_CONTEXT = 4
DEFAULT_MAX_HORIZON = 3
DEFAULT_TARGET_EVERY = 5
CLIP_SETS_DIR = Path(irwm.data.__file__).parent / "clip_sets"


def clip_set_name(stride: int = DEFAULT_STRIDE, n_context: int = DEFAULT_N_CONTEXT,
                  max_horizon: int = DEFAULT_MAX_HORIZON, target_every: int = DEFAULT_TARGET_EVERY) -> str:
    """``dsert_test_s<stride>_c<context>h<max horizon>`` (+ ``_e<every>`` when ``target_every`` is not the default)."""
    name = f"dsert_test_s{stride}_c{n_context}h{max_horizon}"
    return name if target_every == DEFAULT_TARGET_EVERY else f"{name}_e{target_every}"


DEFAULT_DSERT_CLIP_SET = clip_set_name()


@dataclass(frozen=True)
class DsertClip:
    """One clip: ``frames`` (frame indices, ascending, one every ``stride``) and their ``image_ids``; last = target."""

    clip_id: int
    sequence: str  # "Weather/YYYY_MM_DD_hh_mm_ss"
    weather: str
    light: str
    frames: tuple[int, ...]
    image_ids: tuple[int, ...]

    @property
    def target_frame(self) -> int:
        return self.frames[-1]

    @property
    def target_image_id(self) -> int:
        return self.image_ids[-1]

    def image_id_at(self, offset: int, stride: int) -> int:
        """``image_id`` of the frame ``offset`` steps before the target (``offset·stride`` frames earlier)."""
        k = len(self.frames) - 1 - offset
        if not 0 <= k < len(self.frames) or self.frames[k] != self.target_frame - offset * stride:
            raise ValueError(f"clip {self.clip_id}: no frame {offset} steps (stride {stride}) before the target")
        return self.image_ids[k]


# --------------------------------------------------------------------------- pure selection rule
def candidate_targets(labelled_frames: Sequence[int], stride: int, n_context: int, max_horizon: int,
                      target_every: int) -> list[int]:
    """Targets ``T`` of one sequence: ``first + span + k·target_every`` whose whole window is labelled.

    ``labelled_frames``: the sequence's labelled frame indices. ``span = (max_horizon + n_context - 1)·stride``.
    """
    if min(stride, n_context, max_horizon, target_every) < 1:
        raise ValueError("stride, n_context, max_horizon and target_every must be >= 1")
    have = set(labelled_frames)
    if not have:
        return []
    first, last = min(have), max(have)
    span = (max_horizon + n_context - 1) * stride
    return [t for t in range(first + span, last + 1, target_every)
            if all(t - k * stride in have for k in range(max_horizon + n_context))]


# --------------------------------------------------------------------------- clip set
@dataclass(frozen=True)
class DsertClipSet:
    """An ordered set of clips (by sequence, target; ``clip_id`` = position) plus its build rule."""

    name: str
    stride: int
    n_context: int
    max_horizon: int
    target_every: int
    split_set: str
    clips: tuple[DsertClip, ...]

    def __len__(self) -> int:
        return len(self.clips)

    def __iter__(self) -> Iterator[DsertClip]:
        return iter(self.clips)

    def __getitem__(self, i: int) -> DsertClip:
        return self.clips[i]

    @property
    def clip_len(self) -> int:
        """Frames per clip: ``max_horizon + n_context`` (context of the longest horizon + the target)."""
        return self.max_horizon + self.n_context

    def target_image_ids(self) -> list[int]:
        return [c.target_image_id for c in self.clips]

    def head(self, n: int) -> DsertClipSet:
        """The first ``n`` clips (smoke runs), same name and rule."""
        return DsertClipSet(self.name, self.stride, self.n_context, self.max_horizon, self.target_every,
                            self.split_set, self.clips[:n])

    def to_json(self) -> dict:
        body = {
            "format": FORMAT, "name": self.name, "dataset": "dsert", "split": "test", "split_set": self.split_set,
            "fps": FPS, "stride": self.stride, "step_s": self.stride / FPS, "n_context": self.n_context,
            "max_horizon": self.max_horizon, "clip_len": self.clip_len, "target_every": self.target_every,
            "rule": ("DSERT-RoLL dsert_v1 test (official val); per sequence, targets T = first labelled frame + "
                     "(max_horizon + n_context - 1)*stride + k*target_every; every frame T - j*stride, j < clip_len, "
                     "labelled; target with >= 1 visible box (common FOV, any class) in both rgb and thermal; "
                     "frames = T-(clip_len-1)*stride .. T ascending (last = target)"),
            "n_clips": len(self.clips),
            "clips": [{**asdict(c), "frames": list(c.frames), "image_ids": list(c.image_ids)} for c in self.clips],
        }
        body["sha256"] = hashlib.sha256(json.dumps(body["clips"], sort_keys=True).encode()).hexdigest()
        return body

    @classmethod
    def from_json(cls, obj: Mapping) -> DsertClipSet:
        if obj.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} clip set: format={obj.get('format')!r}")
        clips = tuple(DsertClip(clip_id=int(c["clip_id"]), sequence=c["sequence"], weather=c["weather"],
                                light=c["light"], frames=tuple(int(f) for f in c["frames"]),
                                image_ids=tuple(int(i) for i in c["image_ids"])) for c in obj["clips"])
        if [c.clip_id for c in clips] != list(range(len(clips))):
            raise ValueError("clip_id must equal the clip's position")
        return cls(obj["name"], int(obj["stride"]), int(obj["n_context"]), int(obj["max_horizon"]),
                   int(obj["target_every"]), obj["split_set"], clips)

    @classmethod
    def load(cls, name: str = DEFAULT_DSERT_CLIP_SET, directory: Path | None = None) -> DsertClipSet:
        path = (CLIP_SETS_DIR if directory is None else Path(directory)) / f"{name}.json"
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))

    def save(self, directory: Path | None = None) -> Path:
        """Write ``<name>.json``; returns its path."""
        directory = CLIP_SETS_DIR if directory is None else Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.json"
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")
        return path


def build_clip_set(stride: int = DEFAULT_STRIDE, n_context: int = DEFAULT_N_CONTEXT,
                   max_horizon: int = DEFAULT_MAX_HORIZON, target_every: int = DEFAULT_TARGET_EVERY, *,
                   root: Path | None = None, split_set: Mapping | None = None) -> DsertClipSet:
    """Clips over every sequence of the DSERT test split, from ``label.pkl`` only (no image is read).

    ``root`` / ``split_set`` default to ``$IRWM_DATA_ROOT/dsert-roll`` and the committed ``dsert_v1``.
    """
    from irwm.data.dsert import SPLIT_SET, DsertSplit

    splits = {m: DsertSplit.load(m, "test", root, split_set=split_set) for m in ("rgb", "thermal")}  # type: ignore[arg-type]
    rgb, th = splits["rgb"], splits["thermal"]
    if rgb.image_ids().tolist() != th.image_ids().tolist():
        raise ValueError("DSERT rgb and thermal test splits list different frames")
    by_seq: dict[str, list] = {}
    for r in rgb.records:
        by_seq.setdefault(r.sequence, []).append(r)
    clips: list[DsertClip] = []
    for seq in sorted(by_seq):
        recs = {r.frame_idx: r for r in by_seq[seq]}
        n = max_horizon + n_context
        for t in candidate_targets(list(recs), stride, n_context, max_horizon, target_every):
            target = recs[t]
            if len(target.boxes) == 0 or len(th.by_image_id(target.image_id).boxes) == 0:
                continue
            frames = tuple(t - k * stride for k in range(n - 1, -1, -1))
            clips.append(DsertClip(len(clips), seq, target.weather, target.light, frames,
                                   tuple(recs[f].image_id for f in frames)))
    name = clip_set_name(stride, n_context, max_horizon, target_every)
    split_name = SPLIT_SET if split_set is None else str(split_set.get("split_set", SPLIT_SET))
    return DsertClipSet(name, stride, n_context, max_horizon, target_every, split_name, tuple(clips))


if __name__ == "__main__":
    import argparse
    from collections import Counter

    from irwm.utils.paths import load_env

    ap = argparse.ArgumentParser(description="Build and commit the DSERT world-model clip set.")
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    ap.add_argument("--n-context", type=int, default=DEFAULT_N_CONTEXT)
    ap.add_argument("--max-horizon", type=int, default=DEFAULT_MAX_HORIZON)
    ap.add_argument("--target-every", type=int, default=DEFAULT_TARGET_EVERY)
    args = ap.parse_args()
    load_env()
    cs = build_clip_set(args.stride, args.n_context, args.max_horizon, args.target_every)
    path = cs.save()
    print(f"{cs.name}: {len(cs)} clips over {len({c.sequence for c in cs})} sequences -> {path}")
    print(f"  weather: {dict(sorted(Counter(c.weather for c in cs).items()))}")
    print(f"  light:   {dict(sorted(Counter(c.light for c in cs).items()))}")
    print(f"  weather x light: {dict(sorted(Counter(f'{c.weather}/{c.light}' for c in cs).items()))}")
