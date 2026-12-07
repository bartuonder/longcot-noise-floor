"""The few RunPod REST v2 calls this project needs.

Reference: https://docs.runpod.io/api-reference-v2/overview
"""

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

BASE_URL = "https://api.runpod.io/v2"


class RunPodError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"RunPod API {status}: {message}")
        self.status = status


def _describe(error: urllib.error.HTTPError, secrets: list[str]) -> str:
    """The problem description, with every secret we sent blanked out."""
    try:
        problem = json.loads(error.read())
        parts = [problem.get(name) for name in ("title", "detail", "errors")]
        message = "; ".join(str(part) for part in parts if part) or str(error.reason)
    except (ValueError, AttributeError):
        message = str(error.reason)
    for secret in secrets:
        message = message.replace(secret, "<redacted>")
    return message[:600]


class RunPod:
    def __init__(self, api_key: str, *, opener: Callable[..., Any] = urllib.request.urlopen):
        self._api_key = api_key
        self._open = opener

    @classmethod
    def from_env(cls) -> "RunPod":
        key = os.environ.get("RUNPOD_API_KEY")
        if not key:
            raise SystemExit("RUNPOD_API_KEY is not set")
        return cls(key)

    def _call(self, method: str, path: str, body: dict | None = None) -> Any:
        request = urllib.request.Request(
            f"{BASE_URL}{path}",
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "pod-launcher/1.0",
            },
        )
        try:
            with self._open(request, timeout=60) as response:
                payload = response.read()
        except urllib.error.HTTPError as error:
            sent = [v for k, v in (body or {}).get("env", {}).items() if k != "PUBLIC_KEY"]
            secrets = [self._api_key, *(v for v in sent if len(v) >= 8)]
            raise RunPodError(error.code, _describe(error, secrets)) from None
        return json.loads(payload) if payload else None

    def list_pods(self) -> list[dict]:
        return self._call("GET", "/pods")["pods"]

    def get_pod(self, pod_id: str) -> dict:
        return self._call("GET", f"/pods/{pod_id}")

    def create_pod(self, spec: dict) -> dict:
        return self._call("POST", "/pods", spec)

    def stop_pod(self, pod_id: str) -> None:
        self._call("POST", f"/pods/{pod_id}/action", {"action": "stop"})

    def terminate_pod(self, pod_id: str) -> None:
        try:
            self._call("DELETE", f"/pods/{pod_id}")
        except RunPodError as error:
            if error.status != 404:  # already gone
                raise
