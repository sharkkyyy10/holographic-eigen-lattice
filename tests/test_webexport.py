import struct
from pathlib import Path

import numpy as np

from hel import assets, webexport


def test_export_web_layout_and_progressive_numbers(tmp_path: Path) -> None:
    out = tmp_path / "k.bin"
    info = webexport.export(assets.knot(n_along=120, n_around=16), out)
    data = out.read_bytes()
    assert data[:4] == b"HELW"
    version, n, nf, modes, layers, nc = struct.unpack_from("<6I", data, 4)
    assert (version, modes, layers) == (1, 2, 6)
    off = 4 + 24 + 16 + 4
    table = np.frombuffer(data, "<f4", modes * layers * 2, off).reshape(modes, layers, 2)
    off += modes * layers * 8
    assert np.all(np.diff(table[:, :, 0], axis=1) > 0)  # bits grow with layers
    assert table[0, -1, 1] < table[0, 0, 1]  # error falls
    faces = np.frombuffer(data, "<u4", nf * 3, off).reshape(nf, 3)
    assert faces.max() == n - 1
    off += nf * 12 + nc * 8
    assert len(data) == off + (modes * layers + 1) * n * 6
    ref = np.frombuffer(data, "<f2", n * 3, len(data) - n * 6).astype(float)
    assert np.abs(ref).max() <= 1.0 + 1e-3  # normalised to the unit ball
    assert info["vertices"] == n
