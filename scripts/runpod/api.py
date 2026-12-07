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
            # Only the problem title: a full body could echo request values.
            try:
                message = json.loads(error.read()).get("title", error.reason)
            except (ValueError, AttributeError):
                message = error.reason
            raise RunPodError(error.code, str(message)) from None
        return json.loads(payload) if payload else None

    def list_pods(self) -> list[dict]:
        return self._call("GET", "/pods")["pods"]

    def get_pod(self, pod_id: str) -> dict:
        return self._call("GET", f"/pods/{pod_id}")

    def create_pod(self, spec: dict) -> dict:
        return self._call("POST", "/pods", spec)

    def terminate_pod(self, pod_id: str) -> None:
        try:
            self._call("DELETE", f"/pods/{pod_id}")
        except RunPodError as error:
            if error.status != 404:  # already gone
                raise
