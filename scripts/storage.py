"""Keep run outputs in a private Hugging Face repository, with checksum verification.

The pod uploads and verifies before it may remove itself; the home machine
downloads from the repository, so it does not need to be online at that moment.
"""

import hashlib
import os
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, get_session, snapshot_download
from huggingface_hub.utils import build_hf_headers

from scripts.checksums import verify_manifest
from src.common.files import sha256_file

DEFAULT_REPO = "Bartu0nder/longcot-noise-floor-runs"
# gpu_log.csv keeps growing; a copy is uploaded instead. The fp32 weights of a full
# run are also inside its last checkpoint, and the bf16 export is what is evaluated.
NOT_UPLOADED = ("gpu_log.csv", "final/model.safetensors")


class VerificationError(RuntimeError):
    pass


def repository() -> str:
    return os.environ.get("RESULTS_REPO") or DEFAULT_REPO


def require_private(api: Any, repo_id: str) -> None:
    """Create the repository if needed and refuse to use it unless it is private."""
    api.create_repo(repo_id, private=True, exist_ok=True)
    if api.repo_info(repo_id).private is not True:
        raise VerificationError(f"{repo_id} is not private; nothing was uploaded")


def check_upload_quota(repo_id: str, *, probe_bytes: int = 1 << 20) -> None:
    """Refuse early when the account cannot store more: ask for an upload slot, send nothing.

    The Git LFS batch endpoint answers 403 when the private storage limit is reached.
    Asking for a slot for a made-up object stores nothing.
    """
    media = "application/vnd.git-lfs+json"
    body = {
        "operation": "upload",
        "transfers": ["basic", "multipart"],
        "hash_algo": "sha256",
        "objects": [{"oid": os.urandom(32).hex(), "size": probe_bytes}],
    }
    response = get_session().post(
        f"https://huggingface.co/{repo_id}.git/info/lfs/objects/batch",
        json=body,
        headers=build_hf_headers() | {"Accept": media, "Content-Type": media},
        timeout=30,
    )
    if response.status_code != 200:
        raise VerificationError(
            f"{repo_id} refuses new files (HTTP {response.status_code}): {response.text[:200]}"
        )


def files_to_upload(run_dir: Path) -> list[Path]:
    """Every output, but only the newest checkpoint of each training stage."""
    selected = []
    for path in sorted(Path(run_dir).rglob("*")):
        relative = path.relative_to(run_dir).as_posix()
        if not path.is_file() or relative.endswith((".tmp", *NOT_UPLOADED)):
            continue
        if path.parent.name == "checkpoints" and path != max(path.parent.glob("step-*.pt")):
            continue
        selected.append(path)
    return selected


def git_blob_id(path: Path) -> str:
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(local: Path, remote: Any) -> bool:
    if remote.size != local.stat().st_size:
        return False
    if remote.lfs is not None:
        return remote.lfs.sha256 == sha256_file(local)
    return remote.blob_id == git_blob_id(local)


def upload_run(api: Any, run_dir: Path, run_id: str, repo_id: str) -> int:
    """Upload a run and check every file against what the server stored."""
    require_private(api, repo_id)
    local = {f"{run_id}/{p.relative_to(run_dir).as_posix()}": p for p in files_to_upload(run_dir)}
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
        for name, path in local.items()
    ]
    api.create_commit(repo_id, operations, commit_message=f"add run {run_id}")
    remote = {info.path: info for info in api.get_paths_info(repo_id, list(local))}
    bad = [name for name, p in local.items() if name not in remote or not _matches(p, remote[name])]
    if bad:
        raise VerificationError(f"{len(bad)} files differ after upload, e.g. {bad[:3]}")
    return len(local)


def markers(api: Any, run_id: str, repo_id: str) -> list[str]:
    """Which of DONE and FAILED the repository holds for a run."""
    found = api.get_paths_info(repo_id, [f"{run_id}/DONE", f"{run_id}/FAILED"])
    return [info.path.rsplit("/", 1)[-1] for info in found]


def download_run(run_id: str, results_dir: Path, repo_id: str) -> Path:
    """Fetch a run without its checkpoints and verify it against its manifest."""
    snapshot_download(
        repo_id,
        local_dir=results_dir,
        allow_patterns=[f"{run_id}/*"],
        ignore_patterns=["*/checkpoints/*"],
    )
    folder = Path(results_dir) / run_id
    if (folder / "SHA256SUMS").exists() and (bad := verify_manifest(folder)):
        raise VerificationError(f"downloaded files differ from the manifest: {bad[:3]}")
    return folder
