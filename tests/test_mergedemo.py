import math
import struct
from pathlib import Path

from hel import mergedemo


def test_merge_demo_export(tmp_path: Path) -> None:
    out = tmp_path / "m.bin"
    info = mergedemo.export(out)
    data = out.read_bytes()
    assert data[:4] == b"HELM"
    version, n, nf, n_patches, n_scen = struct.unpack_from("<5I", data, 4)
    assert (version, n_scen) == (1, 2)
    expected = 4 + 20 + 16 + nf * 16 + n_scen * (12 + n_patches * 8 + n * 18) + n * 6
    assert len(data) == expected
    clean, conflict = info["pose + sculpt"], info["pose + counter-pose"]
    assert clean["conflicts"] == 0 and clean["rms_pct"] < 0.5  # type: ignore[index,operator]
    assert conflict["conflicts"] > 0 and math.isnan(conflict["rms_pct"])  # type: ignore[index,operator,arg-type]
