"""Precomputed progressive geometry for the browser viewer.

The browser does not solve eigenproblems: ``hel export-web`` runs the real codec and stores, for each
layer prefix, the decoded vertex positions as float16, together with the real bit counts. The viewer
morphs between them as layers "arrive" at a simulated bandwidth.

Layout (little-endian)::

    magic "HELW", u32 version = 1
    u32 n_vertices, u32 n_faces, u32 n_modes (features on, off), u32 n_layers, u32 n_crease_edges
    f32 centre xyz, f32 scale                      positions are stored as (p - centre) / scale
    u32 connectivity_bits
    per mode, per layer: f32 bits beyond connectivity (header + geometry) for that prefix, f32 rms_pct
                         (symmetric surface RMS, % of diagonal); connectivity + this = whole stream
    u32 faces[n_faces * 3], u32 crease edge pairs[n_crease_edges * 2]
    per mode, per layer: f16 positions[n_vertices * 3]
    f16 reference positions[n_vertices * 3]
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from hel import container, metrics
from hel.features import crease_edges
from hel.mesh import Mesh

MAGIC = b"HELW"
VERSION = 1


def export(mesh: Mesh, out: Path, step: float = 1 / 2048) -> dict[str, object]:
    modes = []
    ref: Mesh | None = None
    conn_bits = 0
    for features in (True, False):
        prep = container.prepare(mesh, container.Settings(step=step, features=features))
        enc = container.encode_prepared(prep)
        ref = prep.mesh
        conn_bits = enc.block_bits["connectivity"]
        total = container.decode(enc.data, reuse=prep).layers_total
        layers = []
        for k in range(1, total + 1):
            dec = container.decode(enc.data, k, reuse=prep)
            rep = metrics.compare(ref, dec.mesh, samples=8000)
            layers.append((enc.file_bits(k) - conn_bits, rep.rms_pct, dec.mesh.vertices))
        modes.append(layers)
    assert ref is not None
    lo, hi = ref.vertices.min(axis=0), ref.vertices.max(axis=0)
    centre = (lo + hi) / 2
    scale = float(np.linalg.norm(hi - lo) / 2) or 1.0
    creases = crease_edges(ref)
    n_layers = len(modes[0])

    def f16(p: np.ndarray) -> bytes:
        return bytes(((p - centre) / scale).astype("<f2").tobytes())

    parts = [
        MAGIC,
        struct.pack("<IIIIII", VERSION, ref.n_vertices, ref.n_faces, len(modes), n_layers, len(creases)),
        struct.pack("<4f", *centre.tolist(), scale),
        struct.pack("<I", conn_bits),
    ]
    for layers in modes:
        for bits, rms, _ in layers:
            parts.append(struct.pack("<ff", bits, rms))
    parts.append(ref.faces.astype("<u4").tobytes())
    parts.append(creases.astype("<u4").tobytes())
    for layers in modes:
        for _, _, pos in layers:
            parts.append(f16(pos))
    parts.append(f16(ref.vertices))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"".join(parts))
    return {
        "vertices": ref.n_vertices,
        "bytes": out.stat().st_size,
        "layers": [[round((b + conn_bits) / ref.n_vertices, 3), round(r, 4)] for b, r, _ in modes[0]],
    }
