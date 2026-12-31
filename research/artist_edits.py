"""Third test set: shape edits modelled by artists and poses from an artist-made rig (MakeHuman, CC0).

Nothing is tuned here. The base meshes, edits and poses were fixed in this file before any merge was
scored, the method is methods.py as used on the first two sets, and every case is reported.

* Bases: six adult characters (three published face types, two sexes) on the 13,380-vertex body mesh.
* Sculpts, all published morph targets: ``session`` = eight random targets from the whole body,
  ``face`` = five random targets from the head, ``physique`` = the muscular or the heavy body type.
* Poses, all published: two body poses at full and one third strength, three facial expressions.
* Intended result: the rig refitted to the sculpted character (joints are defined by mesh vertices),
  then posed, which is how the published pipeline poses an edited character.

Download (72 MB, not committed): see ARCHIVE and research/README.md. ``--check`` only validates posing.
Writes results/artist_edits.json.
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from family2 import _init

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "makehuman" / "x" / "makehuman" / "data"
ARCHIVE = "github.com/makehumancommunity/makehuman at a8bc2d54ff0ac92e78ff71431b1023eda42bf482"
N_BODY = 13380
FACES = ("african", "asian", "caucasian")
SEXES = ("female", "male")
HEAD = ("cheek", "chin", "ears", "eyebrows", "eyes", "forehead", "head", "mouth", "nose")
BODY = ("armslegs", "hip", "neck", "stomach", "torso")
EXPRESSIONS = {
    "jaw drop": ("JawDrop",),
    "smile": ("MouthLeftPullUp", "MouthRightPullUp", "LeftCheekUp", "RightCheekUp"),
    "raised brows": ("LeftOuterBrowUp", "RightOuterBrowUp", "LeftInnerBrowUp", "RightInnerBrowUp"),
}


@cache
def base_obj() -> tuple[np.ndarray, np.ndarray]:
    verts, faces, group = [], [], ""
    for line in (DATA / "3dobjs" / "base.obj").read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            group = line.split()[1]
        elif line.startswith("f ") and group == "body":
            a, b, c, d = (int(x.split("/")[0]) - 1 for x in line.split()[1:])
            faces += [[a, b, c], [a, c, d]]
    return np.array(verts), np.array(faces)


@cache
def target(rel: str) -> np.ndarray:
    out = np.zeros_like(base_obj()[0])
    for line in (DATA / "targets" / rel).read_text().splitlines():
        if line and line[0].isdigit():
            i, *d = line.split()
            out[int(i)] = [float(x) for x in d]
    return out


def macro(sex: str, muscle: str = "average", weight: str = "average") -> np.ndarray:
    return target(f"macrodetails/universal-{sex}-young-{muscle}muscle-{weight}weight.target")


def random_targets(groups: tuple[str, ...], count: int, seed: int) -> np.ndarray:
    """Sum of ``count`` targets, at most one from each control (``x-incr`` and ``x-decr`` are one)."""
    controls: dict[str, list[str]] = {}
    for g in groups:
        for p in sorted((DATA / "targets" / g).glob("*.target")):
            controls.setdefault(f"{g}/{p.stem.rsplit('-', 1)[0]}", []).append(f"{g}/{p.name}")
    gen = np.random.default_rng(seed)
    picks = gen.choice(sorted(controls), count, replace=False)
    return np.sum([target(controls[c][gen.integers(len(controls[c]))]) for c in picks], axis=0)


@cache
def rig() -> tuple[list[str], dict[str, str | None], dict[str, list[int]], np.ndarray]:
    """Bones parents-first, parent names, head-joint vertices and normalised body weights."""
    skel = json.loads((DATA / "rigs" / "default.mhskel").read_text())
    parent = {b: v["parent"] for b, v in skel["bones"].items()}
    order: list[str] = []
    while len(order) < len(parent):
        order += [b for b in parent if b not in order and (parent[b] is None or parent[b] in order)]
    weights = np.zeros((len(order), N_BODY))
    for b, pairs in json.loads((DATA / "rigs" / "default_weights.mhw").read_text())["weights"].items():
        for v, w in pairs:
            if v < N_BODY:
                weights[order.index(b), v] = w
    total = weights.sum(axis=0)
    weights[order.index("root"), total == 0] = 1.0
    heads = {b: skel["joints"][skel["bones"][b]["head"]] for b in order}
    return order, parent, heads, weights / weights.sum(axis=0)


@cache
def bvh(rel: str) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray]]]:
    """Rest joint positions and, per frame, each joint's rotation vector, all with y up."""
    from scipy.spatial.transform import Rotation

    text = (DATA / rel).read_text()
    head, motion = text.split("MOTION")
    stack: list[str] = []
    rest: dict[str, np.ndarray] = {}
    channels: list[tuple[str, str]] = []
    name = ""
    for line in head.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] in ("ROOT", "JOINT"):
            name = t[1]
        elif t[0] == "End":
            name = "end of " + stack[-1]
        elif t[0] == "{":
            stack.append(name)
        elif t[0] == "}":
            stack.pop()
        elif t[0] == "OFFSET":
            up = rest[stack[-2]] if len(stack) > 1 else np.zeros(3)
            rest[name] = up + np.array([float(x) for x in t[1:4]])
        elif t[0] == "CHANNELS":
            channels += [(name, c) for c in t[2:]]
    values = np.array([[float(x) for x in s.split()] for s in re.split(r"Frame Time:.*\n", motion)[1].splitlines() if s.strip()])  # fmt: skip
    z_up = np.ptp([p[2] for p in rest.values()]) > np.ptp([p[1] for p in rest.values()])
    turn = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) if z_up else np.eye(3)
    frames = []
    for row in values:
        spec: dict[str, tuple[str, list[float]]] = {}
        for (joint, c), x in zip(channels, row, strict=True):
            if c.endswith("rotation"):
                axes, angles = spec.get(joint, ("", []))
                spec[joint] = (axes + c[0], [*angles, x])
        frames.append({j: turn @ Rotation.from_euler(a, v, degrees=True).as_rotvec() for j, (a, v) in spec.items()})  # fmt: skip
    return {j: turn @ p for j, p in rest.items()}, frames


def pose(full: np.ndarray, rotations: list[dict[str, np.ndarray]], strength: float = 1.0) -> np.ndarray:
    """Linear blend skinning of the body, with the joints taken from ``full`` itself."""
    from scipy.spatial.transform import Rotation

    order, parent, heads, weights = rig()
    glob: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    out = np.zeros((N_BODY, 3))
    for i, b in enumerate(order):
        r = np.eye(3)
        for rot in rotations:
            r = r @ Rotation.from_rotvec(strength * rot.get(b, np.zeros(3))).as_matrix()
        pivot = full[heads[b]].mean(axis=0)
        up = parent[b]
        pr, pt = glob[up] if up else (np.eye(3), np.zeros(3))
        glob[b] = (pr @ r, pt + pr @ (pivot - r @ pivot))
        out += weights[i][:, None] * (full[:N_BODY] @ glob[b][0].T + glob[b][1])
    return out


def poses() -> dict[str, tuple[str, list[dict[str, np.ndarray]], float]]:
    names = json.loads((DATA / "poseunits" / "face-poseunits.json").read_text())["framemapping"]
    units = bvh("poseunits/face-poseunits.bvh")[1]
    out = {}
    for name in ("benchmark", "tpose"):
        frame = bvh(f"poses/{name}.bvh")[1][:1]
        out[name] = ("body", frame, 1.0)
        out[f"{name} third"] = ("body", frame, 1 / 3)
    for name, parts in EXPRESSIONS.items():
        out[name] = ("face", [units[names.index(p)] for p in parts], 1.0)
    return out


def characters() -> list[tuple[str, str]]:
    return [(f, s) for f in FACES for s in SEXES]


def sculpts(index: int, sex: str) -> list[tuple[str, str, np.ndarray]]:
    """(scope of the poses it is paired with, name, offsets); seeds differ per character."""
    out = [("body", f"session {k}", random_targets(HEAD + BODY, 8, 100 * index + k)) for k in range(4)]
    out += [
        ("body", "physique muscular", macro(sex, muscle="max") - macro(sex)),
        ("body", "physique heavy", macro(sex, weight="max") - macro(sex)),
    ]
    return out + [("face", f"face {k}", random_targets(HEAD, 5, 100 * index + 50 + k)) for k in range(4)]


def character(face: str, sex: str) -> np.ndarray:
    return base_obj()[0] + macro(sex) + target(f"macrodetails/{face}-{sex}-young.target")


def run(index: int) -> list[dict[str, object]]:
    import methods
    import quality

    from hel.mesh import Mesh

    face, sex = characters()[index]
    raw = character(face, sex)
    size = float(np.linalg.norm(np.ptp(raw[:N_BODY], axis=0)))  # unit diagonal, as in the other sets
    base = Mesh(raw[:N_BODY] / size, base_obj()[1])
    ctx = methods.Context.of(base)
    out: list[dict[str, object]] = []
    for pose_name, (scope, rot, strength) in poses().items():
        a = base.with_vertices(pose(raw, rot, strength) / size)
        for kind, name, offsets in sculpts(index, sex):
            if kind != scope:
                continue
            b = base.with_vertices((raw + offsets)[:N_BODY] / size)
            truth = pose(raw + offsets, rot, strength) / size
            right, wrong = methods.lft(ctx, a, b), methods.lft(ctx, b, a)
            merged = {
                "told_order": right, "wrong_order": wrong, "both_ways_pick": methods.lft_pick(ctx, a, b),
                "offsets": methods.offsets(ctx, a, b), "released": methods.band_add(ctx, a, b),
                "csculpt": methods.csculpt_merge(ctx, a, b),
            }  # fmt: skip
            move = [float(np.linalg.norm(m.vertices - base.vertices, axis=1).mean()) for m in (a, b)]
            turn = [float(methods.rotation_deg(ctx, m.vertices).mean()) for m in (a, b)]
            score = [methods.detail_score(ctx, m.vertices, a, b) for m in (right, wrong)]
            out.append({
                "mesh": f"{face} {sex}", "pose": pose_name, "scope": scope, "sculpt": name,
                "position_pct": {k: round(quality.position_error(m, truth), 5) for k, m in merged.items()},
                "move_pct": [round(100 * x, 4) for x in move], "turn_deg": [round(x, 3) for x in turn],
                "score": score, "displacement_right": move[0] > move[1], "rotation_right": turn[0] > turn[1],
                "score_right": score[0] <= score[1],
            })  # fmt: skip
    return out


def check() -> None:
    order, _, heads, weights = rig()
    raw = character("asian", "male")
    assert np.abs(pose(raw, []) - raw[:N_BODY]).max() < 1e-9, "zero pose must be the identity"
    faces = base_obj()[1]
    e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]]), axis=1), axis=0)

    def length(x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)

    print("bones", len(order), "weights sum to 1:", np.allclose(weights.sum(axis=0), 1))
    joints = np.array([base_obj()[0][heads[b]].mean(axis=0) for b in order])
    for rel in ("poses/benchmark.bvh", "poses/tpose.bvh", "poseunits/face-poseunits.bvh"):
        rest = np.array([bvh(rel)[0][b] for b in order])
        a, b = rest - rest.mean(axis=0), joints - joints.mean(axis=0)
        print(rel, "rest-pose joint mismatch, % of height:", round(100 * float(np.linalg.norm(a - b, axis=1).max() / np.ptp(b[:, 1])), 2))  # fmt: skip
    for name, (_, rot, strength) in poses().items():
        x = pose(raw, rot, strength)
        ratio = length(x) / np.maximum(length(raw[:N_BODY]), 1e-9)
        move = np.linalg.norm(x - raw[:N_BODY], axis=1)
        print(f"{name:16s} edge stretch 1/50/99% {np.percentile(ratio, [1, 50, 99]).round(2)} moved mean {move.mean():.2f} max {move.max():.2f}")  # fmt: skip
    for i, (_, sex) in enumerate(characters()):
        size = [round(float(np.linalg.norm(o[:N_BODY], axis=1).max()), 2) for _, _, o in sculpts(i, sex)]
        print("largest sculpt offsets (decimetres)", size)


def main() -> None:
    if "--check" in sys.argv:
        return check()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=6, initializer=_init) as pool:
        rows = [r for part in pool.map(run, range(len(characters()))) for r in part]
    doc = {"generated_by": "research/artist_edits.py", "source": ARCHIVE, "rows": rows}
    (HERE / "results" / "artist_edits.json").write_text(json.dumps(doc, indent=1) + "\n")

    def line(label: str, sub: list[dict[str, object]]) -> None:
        err = {k: np.array([r["position_pct"][k] for r in sub]) for k in sub[0]["position_pct"]}  # type: ignore[index, attr-defined]
        text = f"{label:18s} n={len(sub):3d} " + " ".join(f"{k} {v.mean():.3f}" for k, v in err.items())
        for c in ("displacement", "rotation", "score"):
            ok = np.array([bool(r[f"{c}_right"]) for r in sub])
            text += f" | {c} {ok.sum()} -> {np.where(ok, err['told_order'], err['wrong_order']).mean():.3f}"
        print(text)

    line("all", rows)
    for key in ("scope", "pose", "mesh"):
        for v in dict.fromkeys(str(r[key]) for r in rows):
            line(v, [r for r in rows if r[key] == v])
    for v in ("session", "physique muscular", "physique heavy"):
        line(v, [r for r in rows if str(r["sculpt"]).startswith(v)])
    print(f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
