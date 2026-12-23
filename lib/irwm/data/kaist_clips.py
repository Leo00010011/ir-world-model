"""World-model clips over the KAIST-Paired test split: condition D of ``notebooks/kaist/kaist_dataset_stats.ipynb``.

A clip is ``clip_len`` frames one every ``stride`` frames of a 20 Hz KAIST video: ``t, t+s, …, t+(L-1)s``.
The first ``L-1`` frames are the world-model context; the last one is the target (the frame that is
forecast, encoded for real, and scored). Default ``L = 5`` (4 context + 1 target, DINO-Foresight's
``sequence_length``) at ``s = 4`` (5 Hz, 0.20 s per step, inside DINO-Foresight's 0.118–0.235 s training range).

**Condition D** (notebook section 4, user choice 2026-12-02):

- context frames only need an image (KAIST has an image for every 20 Hz frame);
- the target must be annotated in **both** cameras (KAIST-Paired) and hold **≥ 1 box in both cameras**. As in the
  notebook, a "box" is any bbGt line, ignore classes (``people``, ``person?``, ``unpaired``) included;
- clips never overlap in time: greedy max-disjoint packing by earliest start (all clips have the same span).

Paired test labels exist only on frames ≡ 19 (mod 20), 20 frames apart, so at ``s = 4`` (span 16) no two
candidate clips overlap and every annotated target with boxes ends exactly one clip.
Videos: the test split of ``irwm.data.kaist`` (set06–set11, day + night).

One clip set is shared by both cameras: a clip lists frame indices and ``image_id``s (identical for both
cameras), never pixels. The committed set lives in ``irwm/data/clip_sets/<name>.json`` with its frame list
``<name>_frames.txt`` (imageSets format, read by ``slurm/stage_data.sh``), and is read with
``KaistClipSet.load(name)``, which needs neither the dataset nor an env var. Rebuild with::

    py -m irwm.data.kaist_clips            # writes the default set from $IRWM_DATA_ROOT
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import irwm.data
from irwm.data.kaist import CAMERA, SPLIT_SETS, TIME_OF_DAY, image_id_of, kaist_paired_root, kaist_root

FORMAT = "irwm.kaist_clips/1"
FPS = 20
DEFAULT_STRIDE = 4
DEFAULT_CLIP_LEN = 5
DEFAULT_KAIST_CLIP_SET = "kaist_test_D_s4_c4f1"
CLIP_SETS_DIR = Path(irwm.data.__file__).parent / "clip_sets"


def clip_set_name(stride: int = DEFAULT_STRIDE, clip_len: int = DEFAULT_CLIP_LEN, condition: str = "D") -> str:
    """``kaist_test_<cond>_s<stride>_c<context>f1``."""
    return f"kaist_test_{condition}_s{stride}_c{clip_len - 1}f1"


@dataclass(frozen=True)
class KaistClip:
    """One clip: ``frames`` (20 Hz frame indices, ascending) and their ``image_ids``; the last one is the target."""

    clip_id: int
    set_name: str
    video: str
    frames: tuple[int, ...]
    image_ids: tuple[int, ...]
    time_of_day: str

    @property
    def target_frame(self) -> int:
        return self.frames[-1]

    @property
    def target_image_id(self) -> int:
        return self.image_ids[-1]

    @property
    def context_frames(self) -> tuple[int, ...]:
        return self.frames[:-1]

    def file_name(self, k: int, modality: str) -> str:
        """Path of frame ``k`` of the clip relative to ``kaist_root()``, e.g. ``images/set06/V000/lwir/I00019.jpg``."""
        return frame_file_name(self.set_name, self.video, self.frames[k], modality)

    def frames_back(self, n_back: int, stride: int) -> tuple[int, ...] | None:
        """The clip's frames with ``n_back`` extra steps of context before it (same target), or ``None`` if the
        video starts too late: ``(t - n_back·s, …, t - s, t, …, target)``. Used by multi-step roll-outs that keep the
        annotated target and start the context earlier (``projects/detection/wm_kaist_rollout.py``)."""
        first = self.frames[0] - n_back * stride
        return None if first < 0 else tuple(range(first, self.frames[0], stride)) + self.frames


def frame_file_name(set_name: str, video: str, frame: int, modality: str) -> str:
    """``images/<set>/<video>/<camera>/I#####.jpg`` relative to ``kaist_root()``."""
    return f"images/{set_name}/{video}/{CAMERA[modality]}/I{frame:05d}.jpg"


# --------------------------------------------------------------------------- pure selection rule
def valid_starts_d(n_frames: int, stride: int, clip_len: int, box_frames: Iterable[int]) -> list[int]:
    """Start frames ``t`` (ascending) whose clip fits in ``[0, n_frames)`` and whose target is in ``box_frames``.

    Condition D: nothing is required of the context frames.
    """
    span = (clip_len - 1) * stride
    return sorted(f - span for f in set(box_frames) if span <= f < n_frames)


def max_disjoint(starts: Sequence[int], stride: int, clip_len: int) -> list[int]:
    """Greedy earliest-start packing of equal-length clips: no two kept clips share a frame (notebook rule)."""
    span = (clip_len - 1) * stride
    chosen, free_from = [], 0
    for t in sorted(starts):
        if t >= free_from:
            chosen.append(t)
            free_from = t + span + 1
    return chosen


def _n_bbgt_lines(path: Path) -> int:
    """Number of box lines in a bbGt file (every class, ignore classes included; header and blanks excluded)."""
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("%"))


def box_frames_both_cameras(set_name: str, video: str, paired_root: Path) -> set[int]:
    """Frames annotated in both cameras with ≥ 1 bbGt line in both (notebook ``frame_sets(..., "paired")``)."""
    per_cam = {}
    for cam in ("lwir", "visible"):
        d = paired_root / set_name / video / cam
        per_cam[cam] = {int(p.stem[1:]): p for p in d.glob("I*.txt")} if d.is_dir() else {}
    both = set(per_cam["lwir"]) & set(per_cam["visible"])
    return {f for f in both if all(_n_bbgt_lines(per_cam[c][f]) > 0 for c in per_cam)}


# --------------------------------------------------------------------------- clip set
@dataclass(frozen=True)
class KaistClipSet:
    """An ordered set of clips (by set, video, start frame; ``clip_id`` = position) plus its build rule."""

    name: str
    stride: int
    clip_len: int
    condition: str
    clips: tuple[KaistClip, ...]

    def __len__(self) -> int:
        return len(self.clips)

    def __iter__(self) -> Iterator[KaistClip]:
        return iter(self.clips)

    def __getitem__(self, i: int) -> KaistClip:
        return self.clips[i]

    def target_image_ids(self) -> list[int]:
        return [c.target_image_id for c in self.clips]

    def frame_entries(self) -> list[str]:
        """Every frame used by any clip as ``setXX/VYYY/I#####`` (imageSets format), sorted and unique."""
        return sorted({f"{c.set_name}/{c.video}/I{f:05d}" for c in self.clips for f in c.frames})

    def frame_entries_back(self, n_back: int) -> list[str]:
        """``frame_entries`` of every clip extended ``n_back`` steps back (clips that do not fit are skipped)."""
        ext = [(c, c.frames_back(n_back, self.stride)) for c in self.clips]
        return sorted({f"{c.set_name}/{c.video}/I{f:05d}" for c, fr in ext if fr is not None for f in fr})

    def to_json(self) -> dict:
        body = {
            "format": FORMAT, "name": self.name, "fps": FPS, "stride": self.stride, "clip_len": self.clip_len,
            "n_context": self.clip_len - 1, "step_s": self.stride / FPS, "condition": self.condition,
            "rule": ("KAIST-Paired test (set06-set11); target = last frame, annotated in both cameras with >= 1 bbGt "
                     "line (any class) in both; context frames: image only; greedy max-disjoint clips "
                     "(notebooks/kaist/kaist_dataset_stats.ipynb, condition D)"),
            "n_clips": len(self.clips),
            "clips": [{**asdict(c), "frames": list(c.frames), "image_ids": list(c.image_ids)} for c in self.clips],
        }
        body["sha256"] = hashlib.sha256(json.dumps(body["clips"], sort_keys=True).encode()).hexdigest()
        return body

    @classmethod
    def from_json(cls, obj: Mapping) -> KaistClipSet:
        if obj.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} clip set: format={obj.get('format')!r}")
        clips = tuple(KaistClip(clip_id=int(c["clip_id"]), set_name=c["set_name"], video=c["video"],
                                frames=tuple(int(f) for f in c["frames"]), image_ids=tuple(int(i) for i in c["image_ids"]),
                                time_of_day=c["time_of_day"]) for c in obj["clips"])
        if [c.clip_id for c in clips] != list(range(len(clips))):
            raise ValueError("clip_id must equal the clip's position")
        return cls(obj["name"], int(obj["stride"]), int(obj["clip_len"]), obj["condition"], clips)

    @classmethod
    def load(cls, name: str = DEFAULT_KAIST_CLIP_SET, directory: Path | None = None) -> KaistClipSet:
        path = (CLIP_SETS_DIR if directory is None else Path(directory)) / f"{name}.json"
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))

    def save(self, directory: Path | None = None) -> tuple[Path, Path]:
        """Write ``<name>.json`` and ``<name>_frames.txt``; returns both paths."""
        directory = CLIP_SETS_DIR if directory is None else Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        js, txt = directory / f"{self.name}.json", directory / f"{self.name}_frames.txt"
        js.write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")
        txt.write_text("\n".join(self.frame_entries()) + "\n", encoding="utf-8")
        return js, txt


def build_clip_set(stride: int = DEFAULT_STRIDE, clip_len: int = DEFAULT_CLIP_LEN,
                   root: Path | None = None, paired_root: Path | None = None) -> KaistClipSet:
    """Condition-D clips over every video of the KAIST test sets, read from the dataset (annotations + image dirs)."""
    root = kaist_root() if root is None else Path(root)
    paired_root = kaist_paired_root() if paired_root is None else Path(paired_root)
    clips: list[KaistClip] = []
    for s in SPLIT_SETS["test"]:
        for vdir in sorted((root / "images" / s).iterdir()):
            v = vdir.name
            n_frames = len(list((vdir / "lwir").glob("I*.jpg")))
            if n_frames != len(list((vdir / "visible").glob("I*.jpg"))):
                raise ValueError(f"{s}/{v}: lwir and visible frame counts differ")
            starts = valid_starts_d(n_frames, stride, clip_len, box_frames_both_cameras(s, v, paired_root))
            for t in max_disjoint(starts, stride, clip_len):
                frames = tuple(range(t, t + (clip_len - 1) * stride + 1, stride))
                clips.append(KaistClip(len(clips), s, v, frames, tuple(image_id_of(s, v, f"I{f:05d}") for f in frames),
                                       TIME_OF_DAY[s]))
    return KaistClipSet(clip_set_name(stride, clip_len), stride, clip_len, "D", tuple(clips))


if __name__ == "__main__":
    import argparse
    from collections import Counter

    from irwm.utils.paths import load_env

    ap = argparse.ArgumentParser()
    ap.add_argument("--back", type=int, default=0,
                    help="write <name>_back<N>_frames.txt of the committed set extended N steps back, then exit")
    args = ap.parse_args()
    if args.back:
        cs = KaistClipSet.load()
        out = CLIP_SETS_DIR / f"{cs.name}_back{args.back}_frames.txt"
        entries = cs.frame_entries_back(args.back)
        out.write_text("\n".join(entries) + "\n", encoding="utf-8")
        n = sum(c.frames_back(args.back, cs.stride) is not None for c in cs)
        print(f"{cs.name} back {args.back}: {n}/{len(cs)} clips fit, {len(entries)} frames -> {out}")
        raise SystemExit
    load_env()
    cs = build_clip_set()
    js, txt = cs.save()
    tod = Counter(c.time_of_day for c in cs)
    print(f"{cs.name}: {len(cs)} clips ({dict(tod)}), {len(cs.frame_entries())} frames -> {js}, {txt}")
