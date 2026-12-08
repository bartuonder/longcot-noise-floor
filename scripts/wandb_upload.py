"""Copy the training curves of downloaded runs into a private W&B project.

The CSV files stay the source of truth: this is a view of them made after the
fact, so nothing in training depends on it. Without --confirm nothing is sent.
Sending needs wandb (the version pinned for the pods) and WANDB_API_KEY.
"""

import argparse
import json
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from scripts.tables import read_csv

PROJECT = "longcot-noise-floor"
# Host names, command lines and package lists stay out of the upload.
META_KEYS = (
    "config_hash",
    "seeds",
    "data_sha256",
    "preregistered",
    "price_per_hour_usd",
    "started_at",
    "finished_at",
)


def finished_runs(root: Path) -> list[Path]:
    folders = (path.parents[1] for path in root.glob("*/train/metrics.csv"))
    return sorted(f for f in folders if run_meta(f).get("finished_at"))


def run_meta(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "train/meta.json").read_text(encoding="utf-8"))


def run_config(meta: dict[str, Any]) -> dict[str, Any]:
    hardware = meta["hardware"]
    return {
        **meta["config"],
        **{key: meta[key] for key in META_KEYS if key in meta},
        "commit": meta["git"]["commit"],
        "gpus": hardware["gpus"],
        "pod_id": hardware["pod_id"],
        "torch": hardware["torch"],
    }


def history(folder: Path) -> dict[int, dict[str, float]]:
    """Training and validation values of every step, in step order."""
    points = {}
    for row in read_csv(folder / "train/metrics.csv"):
        step = int(row.pop("step"))
        points[step] = {f"train/{name}": float(value) for name, value in row.items()}
    for row in read_csv(folder / "train/validation.csv"):
        points.setdefault(int(row["step"]), {})["validation/loss"] = float(row["loss"])
    return dict(sorted(points.items()))


def ensure_private(access: Callable[[], str | None], create: Callable[[], None]) -> None:
    """Create the project if it is missing and refuse to go on unless it is private."""
    if access() is None:
        create()
    found = access()
    if found != "PRIVATE":
        raise SystemExit(f"project {PROJECT} has access {found!r}, not PRIVATE: nothing sent")


def connect(entity: str | None) -> tuple[Any, Any, str]:
    import wandb
    from wandb_gql import gql

    api = wandb.Api()
    entity = entity or api.default_entity
    query = gql(
        "query Access($entity: String!, $name: String!) "
        "{ project(entityName: $entity, name: $name) { access } }"
    )

    def access() -> str | None:
        found = api.client.execute(query, {"entity": entity, "name": PROJECT})["project"]
        return found["access"] if found else None

    def create() -> None:
        values = {"entityName": entity, "name": PROJECT, "access": "PRIVATE"}
        api.client.execute(api.CREATE_PROJECT, values)

    ensure_private(access, create)
    return wandb, api, entity


def send(wandb: Any, entity: str, folder: Path, directory: str) -> None:
    quiet = wandb.Settings(
        console="off",
        disable_code=True,
        disable_git=True,
        x_disable_machine_info=True,
        x_disable_meta=True,
        x_disable_stats=True,
        x_save_requirements=False,
    )
    run = wandb.init(
        entity=entity,
        project=PROJECT,
        id=folder.name,
        name=folder.name,
        job_type="train",
        config=run_config(run_meta(folder)),
        dir=directory,
        settings=quiet,
        resume="allow",
    )
    for step, values in history(folder).items():
        run.log(values, step=step)
    run.finish()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/runs"))
    parser.add_argument("--entity", help="W&B user or team; the key's default if omitted")
    parser.add_argument("--confirm", action="store_true", help="send; otherwise a dry run")
    args = parser.parse_args(argv)
    folders = finished_runs(args.root)
    for folder in folders:
        print(f"{folder.name}: {len(history(folder))} steps")
    if not args.confirm:
        print(f"dry run: {len(folders)} runs would go to the private project {PROJECT}")
        return
    wandb, api, entity = connect(args.entity)
    done = {r.id for r in api.runs(f"{entity}/{PROJECT}") if r.state == "finished"}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        for folder in folders:
            if folder.name not in done:
                send(wandb, entity, folder, directory)
                print(f"sent {folder.name}")
    print(f"https://wandb.ai/{entity}/{PROJECT}")


if __name__ == "__main__":
    main()
