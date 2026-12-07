"""Job files (`jobs/<run_id>.yaml`): what one pod runs and what it may cost."""

from pydantic import Field

from src.common.config import StrictConfig

# The pod removes itself after this multiple of the approved duration.
WATCHDOG_FACTOR = 1.25


class Stage(StrictConfig):
    name: str
    # `{repo}`, `{venvs}`, `{volume}` and `{out}` are filled in on the pod.
    command: list[str]
    # Files under `{out}` whose modification shows the stage is advancing.
    progress: list[str] = []
    stall_minutes: float = 15.0


class Job(StrictConfig):
    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    purpose: str
    gpu_type: str
    gpu_count: int = 1
    disk_gb: int = 60
    estimated_hours: float = Field(gt=0)
    environments: list[str] = ["train", "vllm"]
    # Upload the tokenized subsets from `data/processed` before starting.
    needs_data: bool = False
    stages: list[Stage]
    # Time the pod waits after finishing so results can be fetched.
    grace_minutes: float = 15.0

    @property
    def max_hours(self) -> float:
        return self.estimated_hours * WATCHDOG_FACTOR
