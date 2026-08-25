"""The ``semkin`` command-line interface."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(
    name="semkin",
    help="Video -> detection -> tracking -> Lagrangian kinematics.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
models_app = typer.Typer(help="Model weight registry and cache.",
                         no_args_is_help=True)
app.add_typer(models_app, name="models")


def _load(config_path: Path):
    from semantic_kinematics.config import load_config

    return load_config(config_path)


def _run(config_path: Path, to: str, force: list[str], force_all: bool,
         verbose: bool) -> None:
    from semantic_kinematics.pipeline import run_pipeline

    result = run_pipeline(_load(config_path), to=to, force=force,
                          force_all=force_all, verbose=verbose)
    for stage, key in result.keys.items():
        if stage in result.dirs:
            hit = " (cache hit)" if stage in result.skipped else ""
            typer.echo(f"{stage:<10} {key}{hit}  {result.dirs[stage]}")


@app.command()
def run(
    config: Path,
    to: str = typer.Option("viz", help="last stage to run"),
    force: list[str] = typer.Option([], "--force", "-f",
                                    help="recompute this stage and downstream"),
    force_all: bool = typer.Option(False, help="recompute everything"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the pipeline end to end (or up to --to)."""
    _run(config, to, force, force_all, verbose)


@app.command()
def detect(config: Path,
           verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Run only the detection stage (plus missing upstreams)."""
    _run(config, "detect", [], False, verbose)


@app.command()
def track(config: Path,
          verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Run through the tracking stage."""
    _run(config, "track", [], False, verbose)


@app.command()
def kinematics(config: Path,
               verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Run through the kinematics stage."""
    _run(config, "kinematics", [], False, verbose)


@app.command()
def viz(config: Path,
        verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Run through the rendering stage."""
    _run(config, "viz", [], False, verbose)


@app.command()
def validate(config: Path) -> None:
    """Validate a config (schema, registries, model availability). No compute."""
    import importlib

    from semantic_kinematics.detect import get_detector
    from semantic_kinematics.kinematics import get_window_metric
    from semantic_kinematics.models import is_cached
    from semantic_kinematics.track import get_tracker, get_transform
    from semantic_kinematics.viz import get_renderer

    cfg = _load(config)
    # Plugins register their schemes at import time, same as run_pipeline.
    for module in cfg.plugins:
        importlib.import_module(module)
    get_detector(cfg.detection.scheme).config_model.model_validate(
        cfg.detection.params
    )
    get_tracker(cfg.tracking.scheme).config_model.model_validate(
        cfg.tracking.params
    )
    for post in cfg.tracking.postprocess:
        get_transform(post.scheme).config_model.model_validate(post.params)
    for metric in cfg.kinematics.metrics:
        get_window_metric(metric)
    for renderer in cfg.visualization.renderers:
        get_renderer(renderer)
    if not cfg.video.path.is_file():
        raise typer.BadParameter(f"video not found: {cfg.video.path}")
    model = cfg.detection.params.get("model", {})
    if isinstance(model, dict) and model.get("name"):
        cached = is_cached(model["name"])
        typer.echo(f"model {model['name']}: "
                   f"{'cached' if cached else 'NOT cached (semkin models fetch)'}")
    typer.echo(f"config OK: {cfg.name}")


@app.command()
def info(config: Path) -> None:
    """Print stage keys and cache status without running anything."""
    from semantic_kinematics.core.video import VideoSource
    from semantic_kinematics.pipeline import ArtifactStore
    from semantic_kinematics.pipeline.runner import STAGE_ORDER, _keys

    cfg = _load(config)
    with VideoSource(cfg.video.path, frame_range=cfg.video.frame_range) as video:
        keys = _keys(cfg, video.fingerprint)
    store = ArtifactStore(cfg.artifacts_dir / cfg.name)
    for stage in STAGE_ORDER:
        status = "complete" if store.is_complete(stage, keys[stage]) else "-"
        typer.echo(f"{stage:<10} {keys[stage]}  {status}")


@app.command()
def registry() -> None:
    """List registered detectors, trackers, transforms, and window metrics."""
    from semantic_kinematics.detect import registered_detectors
    from semantic_kinematics.kinematics import registered_window_metrics
    from semantic_kinematics.track import (
        registered_trackers,
        registered_transforms,
    )
    from semantic_kinematics.viz import registered_renderers

    typer.echo(f"detectors:  {', '.join(registered_detectors())}")
    typer.echo(f"trackers:   {', '.join(registered_trackers())}")
    typer.echo(f"transforms: {', '.join(registered_transforms())}")
    typer.echo(f"metrics:    {', '.join(registered_window_metrics())}")
    typer.echo(f"renderers:  {', '.join(registered_renderers())}")


@app.command()
def train(config: Path) -> None:
    """Fine-tune a detector (phase 2 — not yet implemented)."""
    from semantic_kinematics.training.finetune import train_maskrcnn

    train_maskrcnn(Path("."), Path("."))


@models_app.command("list")
def models_list() -> None:
    """Registry entries and their cache status."""
    from semantic_kinematics.models import is_cached, load_registry

    for name, entry in load_registry().items():
        size_mb = entry["size_bytes"] / 1e6
        status = "cached" if is_cached(name) else "-"
        typer.echo(f"{name:<24} {size_mb:8.1f} MB  {status:<7} {entry['domain']}")


@models_app.command("fetch")
def models_fetch(name: str, force: bool = typer.Option(False)) -> None:
    """Download (and verify) a model into the local cache."""
    from semantic_kinematics.models import fetch

    typer.echo(str(fetch(name, force=force)))


@models_app.command("verify")
def models_verify(
    name: str = typer.Argument(None),
    all_models: bool = typer.Option(False, "--all"),
) -> None:
    """Re-hash cached models against their registry pins."""
    from semantic_kinematics.models import load_registry, verify

    names = list(load_registry()) if all_models else [name]
    if names == [None]:
        raise typer.BadParameter("give a model name or --all")
    for n in names:
        ok = verify(n)
        typer.echo(f"{n}: {'verified' if ok else 'not cached'}")


@models_app.command("import")
def models_import(name: str, path: Path) -> None:
    """Copy locally held weights into the cache slot for a registry name."""
    from semantic_kinematics.models import import_local

    typer.echo(str(import_local(name, path)))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
