"""Command-line interface: ``hel``."""

from __future__ import annotations

from pathlib import Path

import typer

from hel import __version__, assets, bench, config, container, metrics
from hel.mesh import load, save

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Holographic Eigen-Lattice")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("bench")
def bench_cmd(
    quick: bool = typer.Option(False, "--quick", help="CI configuration (under 2 minutes)."),
    full: bool = typer.Option(False, "--full", help="Full configuration used for committed results."),
    out: Path = typer.Option(Path("results/mbb.json"), "--out"),
    seed: int = typer.Option(1234, "--seed"),
    detail_out: Path | None = typer.Option(None, "--detail", help="Per-asset results (default with --full)."),
) -> None:
    """Run the Meaning Budget Benchmark and write an MBB result file."""
    if quick == full:
        raise typer.BadParameter("pass exactly one of --quick or --full")
    doc, detail = bench.run(quick=quick, seed=seed, log=typer.echo)
    bench.write(doc, out)
    typer.echo(f"wrote {out}")
    if detail_out is not None or full:
        path = detail_out or out.with_name("bench_detail.json")
        bench.write(detail, path)
        typer.echo(f"wrote {path}")


@app.command("assets")
def assets_cmd(out: Path = typer.Option(Path("data"), "--out", help="Output folder.")) -> None:
    """Write the procedural test meshes: creature.ply, bracket.ply, knot.ply."""
    for path in assets.write_all(out):
        typer.echo(f"wrote {path}")


def _onoff(value: str) -> bool:
    if value not in ("on", "off"):
        raise typer.BadParameter("use 'on' or 'off'")
    return value == "on"


@app.command("encode")
def encode_cmd(
    src: Path = typer.Argument(..., exists=True, help="Input mesh (PLY, OBJ, ...)."),
    out: Path = typer.Option(..., "--out", help="Output .hel file."),
    bits_per_vertex: float | None = typer.Option(None, "--bits-per-vertex", help="Geometry budget."),
    step: float = typer.Option(1 / 1024, "--step", help="Quantiser step as a fraction of the diagonal."),
    features: str = typer.Option("on", "--features", help="Pin sharp creases: on or off."),
    relax: int = typer.Option(
        0, "--relax", help="Rounds of tangential relaxation before coding (moves vertices along the surface)."
    ),
) -> None:
    """Encode a mesh into a progressive .hel stream."""
    settings = container.Settings(step=step, features=_onoff(features), relax=relax)
    prep = container.prepare(load(src), settings)
    enc = (
        container.encode_prepared(prep)
        if bits_per_vertex is None
        else container.encode_at_rate(prep, bits_per_vertex)
    )
    out.write_bytes(enc.data)
    n = prep.mesh.n_vertices
    typer.echo(
        f"{n} vertices: geometry {enc.geometry_bits() / n:.2f} bits/vertex, "
        f"connectivity {enc.block_bits['connectivity'] / n:.2f} bits/vertex, "
        f"whole file {enc.file_bits() / n:.2f} bits/vertex ({len(enc.data)} bytes) -> {out}"
    )


@app.command("decode")
def decode_cmd(
    src: Path = typer.Argument(..., exists=True, help="Input .hel file."),
    out: Path = typer.Option(..., "--out", help="Output mesh."),
    layers: str = typer.Option("all", "--layers", help="'all' or how many layers to decode."),
) -> None:
    """Decode a .hel stream, optionally only its first layers."""
    count = None if layers == "all" else int(layers)
    dec = container.decode(src.read_bytes(), count)
    save(dec.mesh, out)
    typer.echo(f"decoded {dec.layers_used}/{dec.layers_total} layers -> {out}")


@app.command("metrics")
def metrics_cmd(
    reference: Path = typer.Argument(..., exists=True),
    other: Path = typer.Argument(..., exists=True),
) -> None:
    """Symmetric RMS and Hausdorff surface distance, as % of the reference bounding-box diagonal."""
    rep = metrics.compare(load(reference), load(other))
    typer.echo(f"rms {rep.rms_pct:.4f}% hausdorff {rep.hausdorff_pct:.4f}% (of bounding-box diagonal)")


@app.command("export-web")
def export_web_cmd(
    src: Path = typer.Argument(..., exists=True, help="Input mesh."),
    out: Path = typer.Option(..., "--out", help="Output .bin for the site viewer."),
    step: float = typer.Option(1 / 2048, "--step", help="Quantiser step as a fraction of the diagonal."),
) -> None:
    """Write precomputed progressive positions (float16 per layer) for the browser viewer."""
    from hel import webexport

    info = webexport.export(load(src), out, step)
    typer.echo(f"wrote {out}: {info}")


@app.command("merge")
def merge_cmd(
    base: Path = typer.Argument(..., exists=True, help="Common ancestor (git %O)."),
    ours: Path = typer.Argument(..., exists=True, help="Our version (git %A)."),
    theirs: Path = typer.Argument(..., exists=True, help="Their version (git %B)."),
    out: Path = typer.Option(..., "--out", help="Merged mesh (for a git driver, %A)."),
    report: Path | None = typer.Option(None, "--report", help="Write the per-patch band map as JSON."),
    threshold: float = typer.Option(0.002, "--threshold", help="Change threshold, fraction of diagonal."),
    prefer: str = typer.Option("ours", "--prefer", help="Side that wins a conflicting band: ours or theirs."),
) -> None:
    """Three-way merge by frequency band. Exits 1 if both sides changed the same band of a patch
    substantially and differently (the --prefer side is written for those bands)."""
    import json

    from hel import merge

    res = merge.merge(load(base), load(ours), load(theirs), threshold=threshold, prefer=prefer)
    save(res.mesh, out)
    if report is not None:
        report.write_text(json.dumps(res.report(), indent=2) + "\n")
    patches = int(res.labels.max()) + 1
    typer.echo(f"merged {patches} patches into {out}; {len(res.conflicts)} band conflicts")
    for side, err in res.resampled.items():
        typer.echo(f"  {side} was resampled onto the base connectivity (surface error {err:.4f}%)")
    for c in res.conflicts:
        typer.echo(
            f"  conflict: patch {c.patch} {c.band} band "
            f"(ours {c.ours_change:.4f}, theirs {c.theirs_change:.4f})"
        )
    if res.conflicts:
        raise typer.Exit(1)


@app.command("export-merge-demo")
def export_merge_demo_cmd(
    out: Path = typer.Option(Path("site/public/data/merge-demo.bin"), "--out", help="Output .bin."),
    results: Path = typer.Option(Path("results/merge.json"), "--results", help="Merge accuracy results."),
) -> None:
    """Write the band-merge scenarios (pose + sculpt, pose + counter-pose) for the site demo."""
    import json

    from hel import mergedemo

    typer.echo(f"wrote {out}: {mergedemo.export(out)}")
    results.parent.mkdir(parents=True, exist_ok=True)
    doc = {"generated_by": "hel export-merge-demo", "cases": mergedemo.validation()}
    results.write_text(json.dumps(doc, indent=2) + "\n")
    typer.echo(f"wrote {results}")


@app.command("similar", hidden=not config.MOONSHOT)
def similar_cmd(
    asset: str = typer.Argument(..., help="A mesh file, or a built-in library name such as 'bracket'."),
    library: Path | None = typer.Option(None, "--library", help="Folder of meshes (default: built-in)."),
) -> None:
    """Rank a library of shapes by spectral (ShapeDNA-style) distance to ASSET."""
    from hel import fingerprint as fp

    if library is None:
        lib = [fp.fingerprint(m, name) for name, _, m in fp.library()]
    else:
        lib = [fp.fingerprint(load(p), p.stem) for p in sorted(library.glob("*.ply"))]
    by_name = {f.name: f for f in lib}
    query = by_name[asset] if asset in by_name else fp.fingerprint(load(Path(asset)), Path(asset).stem)
    for i, (name, dist) in enumerate(fp.rank(query, lib), start=1):
        typer.echo(f"{i:>2}. {name:<24} {dist:.4f}")


@app.command("export-fingerprints", hidden=not config.MOONSHOT)
def export_fingerprints_cmd(
    out: Path = typer.Option(Path("site/public/data/fingerprints.json"), "--out"),
) -> None:
    """Write the built-in library's spectral fingerprints and distances for the site."""
    from hel import fingerprint as fp

    typer.echo(f"wrote {out}: {fp.export(out)}")
