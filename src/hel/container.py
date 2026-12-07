"""The ``.hel`` container and the encode/decode pipeline.

Layout (little-endian)::

    magic  b"HEL1"
    header struct HEADER (see below)
    block  connectivity
    block  base                  feature flags + pinned grid positions
    block  check                 u32 basis signature per patch
    u8     layer count, then one block per layer (bands lowest first)

Every block is ``u32 length, u32 CRC32, bytes``. A damaged block is reported, and so is a decoder
whose rebuilt basis differs from the encoder's (see :func:`hel.spectral.signature`).

The decoder needs only the header and the connectivity to rebuild the patches and, after the base
block, the pinned set and the spectral bases; each layer then refines the free vertices.
"""

from __future__ import annotations

import itertools
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

from hel import cacoder, connectivity, progressive, remesh
from hel.coder import Decoder, Encoder
from hel.features import DEFAULT_THRESHOLD, decode_mask, encode_mask, feature_mask
from hel.mesh import Mesh, clean
from hel.patches import TARGET_VERTICES, partition, seam_mask
from hel.quantize import (
    Grid,
    band_steps,
    decode_pinned,
    dequantize_coeffs,
    encode_pinned,
    quantize_coeffs,
    snap,
    unsnap,
)
from hel.spectral import PatchBasis, build_bases, project, reconstruct, signature

MAGIC = b"HEL1"
# version, flags, residual coder, n_vertices, n_faces, patch target, seed, step, slope, threshold,
# origin xyz, unit
HEADER = struct.Struct("<BBBIIIIddddddd")
VERSION = 2
BLOCK_OVERHEAD = 8  # u32 length + u32 CRC32
FLAG_FEATURES = 1
CODER_ARITHMETIC = 0
CODER_CA = 1


@dataclass(frozen=True)
class Settings:
    step: float = 1.0 / 1024
    slope: float = 1.0
    features: bool = True
    threshold: float = DEFAULT_THRESHOLD
    patch_target: int = TARGET_VERTICES
    seed: int = 0
    residual_coder: int = CODER_ARITHMETIC
    relax: int = 0  # rounds of the optional tangential pre-pass (hel.remesh); 0 = off


@dataclass
class Encoded:
    data: bytes
    mesh: Mesh  # what was coded, in decoder vertex order
    original: Mesh | None = None  # the input before any pre-pass, in decoder vertex order
    block_bits: dict[str, int] = field(default_factory=dict)

    def file_bits(self, layers: int | None = None) -> int:
        """Whole-stream bits needed to decode the first ``layers`` layers (the file size for all)."""
        return self.block_bits["header"] + self.block_bits["connectivity"] + self.geometry_bits(layers)

    def geometry_bits(self, layers: int | None = None) -> int:
        """Bits for the base block plus the first ``layers`` layers (all by default)."""
        keys = sorted(k for k in self.block_bits if k.startswith("layer"))
        keys = keys if layers is None else keys[:layers]
        return self.block_bits["base"] + sum(self.block_bits[k] for k in keys)


@dataclass
class Prepared:
    """Everything the encoder derives from the mesh that does not depend on the rate."""

    mesh: Mesh
    conn: bytes
    labels: np.ndarray
    feat: np.ndarray
    pinned: np.ndarray
    bases: list[PatchBasis]
    grid: Grid
    settings: Settings
    original: Mesh  # the input before the optional pre-pass, in decoder vertex order


def prepare(mesh: Mesh, settings: Settings) -> Prepared:
    mesh = clean(mesh)
    conn, order, faces = connectivity.encode(mesh.faces, mesh.n_vertices)
    original = Mesh(mesh.vertices[order], faces)
    m = remesh.relax_tangential(original, settings.relax)
    labels = partition(m.faces, m.n_vertices, settings.patch_target, settings.seed)
    feat = feature_mask(m, settings.threshold) if settings.features else np.zeros(m.n_vertices, dtype=bool)
    pinned = feat | seam_mask(m.faces, labels, m.n_vertices)
    bases = build_bases(m.faces, labels, pinned)
    return Prepared(m, conn, labels, feat, pinned, bases, Grid.of(m.vertices), settings, original)


def _block(data: bytes) -> bytes:
    return struct.pack("<II", len(data), zlib.crc32(data) & 0xFFFFFFFF) + data


def encode_prepared(prep: Prepared, step: float | None = None, slope: float | None = None) -> Encoded:
    s = prep.settings
    step = s.step if step is None else step
    slope = s.slope if slope is None else slope
    m = prep.mesh
    ids = np.flatnonzero(prep.pinned)
    q_pin = snap(m.vertices[ids], prep.grid, step)
    pinned_pos = m.vertices.copy()
    pinned_pos[ids] = unsnap(q_pin, prep.grid, step)
    base = Encoder()
    if s.features:
        encode_mask(base, prep.feat, m.faces)
    encode_pinned(base, q_pin, ids, m.faces, m.n_vertices)
    base_bytes = base.finish()
    coeffs = project(prep.bases, m.vertices, pinned_pos)
    q = [
        quantize_coeffs(c, band_steps(b.size, step, prep.grid.unit, slope))
        for b, c in zip(prep.bases, coeffs, strict=True)
    ]
    edges = progressive.bounds(max((b.size for b in prep.bases), default=0))
    layers = [_code_layer(q, lo, hi, s.residual_coder) for lo, hi in itertools.pairwise(edges)]
    flags = FLAG_FEATURES if s.features else 0
    header = HEADER.pack(
        VERSION, flags, s.residual_coder, m.n_vertices, m.n_faces, s.patch_target, s.seed,
        step, slope, s.threshold, *prep.grid.origin.tolist(), prep.grid.unit,
    )  # fmt: skip
    check = struct.pack(f"<{len(prep.bases)}I", *(signature(b) for b in prep.bases))
    parts = [
        MAGIC,
        header,
        _block(prep.conn),
        _block(base_bytes),
        _block(check),
        struct.pack("<B", len(layers)),
    ]
    parts += [_block(layer) for layer in layers]
    # Every byte is accounted for: fixed header and framing, connectivity, base, layers (with their
    # 8-byte block framing), so file_bits() of all layers equals the file size.
    bits = {
        "header": (len(MAGIC) + HEADER.size + 1 + 3 * BLOCK_OVERHEAD + len(check)) * 8,
        "connectivity": len(prep.conn) * 8,
        "base": len(base_bytes) * 8,
    }
    for i, layer in enumerate(layers):
        bits[f"layer{i}"] = (len(layer) + BLOCK_OVERHEAD) * 8
    return Encoded(b"".join(parts), m, original=prep.original, block_bits=bits)


def _code_layer(q: list[np.ndarray], lo: int, hi: int, coder: int) -> bytes:
    if coder == CODER_CA:
        return cacoder.encode_layer(q, lo, hi)
    if coder != CODER_ARITHMETIC:
        raise ValueError(f"unknown residual coder {coder}")
    return progressive.encode_layer(q, lo, hi)


def _decode_layer(data: bytes, sizes: list[int], lo: int, hi: int, coder: int) -> list[np.ndarray]:
    if coder == CODER_CA:
        return cacoder.decode_layer(data, sizes, lo, hi)
    if coder != CODER_ARITHMETIC:
        raise ValueError(f"unknown residual coder {coder}")
    return progressive.decode_layer(data, sizes, lo, hi)


def encode(mesh: Mesh, settings: Settings | None = None) -> Encoded:
    return encode_prepared(prepare(mesh, settings or Settings()))


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError("truncated .hel container")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def block(self) -> bytes:
        n, crc = struct.unpack("<II", self.take(8))
        data = self.take(n)
        if zlib.crc32(data) & 0xFFFFFFFF != crc:
            raise ValueError("corrupt .hel container: block checksum mismatch")
        return data


@dataclass
class Decoded:
    mesh: Mesh
    layers_used: int
    layers_total: int
    feature_mask: np.ndarray
    pinned_mask: np.ndarray
    labels: np.ndarray


def decode(data: bytes, layers: int | None = None, reuse: Prepared | None = None) -> Decoded:
    """Decode the first ``layers`` layers (all when ``None``).

    ``reuse`` lets a caller that already holds the bases for this connectivity (benchmarks) skip
    rebuilding them; the decoder never needs it.
    """
    r = _Reader(data)
    if r.take(4) != MAGIC:
        raise ValueError("not a .hel file")
    hdr = HEADER.unpack(r.take(HEADER.size))
    version, flags, coder, n, nf, target, seed, step, slope, _threshold = hdr[:10]
    origin = np.array(hdr[10:13])
    unit = float(hdr[13])
    if version != VERSION:
        raise ValueError(f"unsupported .hel version {version}")
    if not (step > 0 and unit > 0 and np.isfinite([step, slope, unit, *origin]).all()):
        raise ValueError("corrupt .hel header")
    grid = Grid(origin, unit)
    faces = connectivity.decode(r.block(), n, nf)
    labels = partition(faces, n, target, seed)
    seams = seam_mask(faces, labels, n)
    base = Decoder(r.block())
    feat = decode_mask(base, faces, n) if flags & FLAG_FEATURES else np.zeros(n, dtype=bool)
    pinned = feat | seams
    ids = np.flatnonzero(pinned)
    pinned_pos = np.zeros((n, 3))
    pinned_pos[ids] = unsnap(decode_pinned(base, ids, faces, n), grid, step)
    if reuse is not None and np.array_equal(reuse.mesh.faces, faces) and np.array_equal(reuse.pinned, pinned):
        bases = reuse.bases
    else:
        bases = build_bases(faces, labels, pinned)
    check = r.block()
    if len(check) != 4 * len(bases):
        raise ValueError("corrupt .hel container: basis check block")
    expected = struct.unpack(f"<{len(bases)}I", check)
    for p, (b, want) in enumerate(zip(bases, expected, strict=True)):
        if signature(b) != want:
            raise ValueError(
                f"decoder basis for patch {p} differs from the encoder's (numerical mismatch between "
                "machines); refusing to decode wrong bands"
            )
    sizes = [b.size for b in bases]
    (n_layers,) = struct.unpack("<B", r.take(1))
    edges = progressive.bounds(max(sizes, default=0))
    if n_layers != len(edges) - 1:
        raise ValueError("corrupt .hel container: layer count")
    use = n_layers if layers is None else max(0, min(layers, n_layers))
    q = [np.zeros((0, 3), dtype=np.int64) for _ in sizes]
    for i in range(use):
        part = _decode_layer(r.block(), sizes, edges[i], edges[i + 1], coder)
        q = [np.vstack([a, b]) for a, b in zip(q, part, strict=True)]
    coeffs = [dequantize_coeffs(qp, band_steps(k, step, unit, slope)) for qp, k in zip(q, sizes, strict=True)]
    positions = reconstruct(bases, coeffs, pinned_pos, pinned)
    return Decoded(Mesh(positions, faces), use, n_layers, feat, pinned, labels)


def encode_at_rate(prep: Prepared, bits_per_vertex: float, iterations: int = 16) -> Encoded:
    """Bisect the quantiser step (log scale) so geometry bits per vertex land at or below the target."""
    n = prep.mesh.n_vertices
    lo, hi = np.log(1.0 / 65536), np.log(1.0 / 8)
    best: Encoded | None = None
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        enc = encode_prepared(prep, step=float(np.exp(mid)))
        if enc.geometry_bits() / n <= bits_per_vertex:
            best, hi = enc, mid
        else:
            lo = mid
    return best if best is not None else encode_prepared(prep, step=float(np.exp(hi)))
