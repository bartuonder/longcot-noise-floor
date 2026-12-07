"""Log GPU temperature, clocks, power and memory every 30 seconds (pod only)."""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from src.common.logs import CsvLogger

FIELDS = ("time", "gpu", "temperature_c", "sm_clock_mhz", "power_w", "memory_gib", "utilization")


def sample(nvml) -> list[dict]:
    rows = []
    for index in range(nvml.nvmlDeviceGetCount()):
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        rows.append(
            {
                "time": round(time.time(), 1),
                "gpu": index,
                "temperature_c": nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU),
                "sm_clock_mhz": nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM),
                "power_w": nvml.nvmlDeviceGetPowerUsage(handle) / 1000,
                "memory_gib": round(nvml.nvmlDeviceGetMemoryInfo(handle).used / 2**30, 3),
                "utilization": nvml.nvmlDeviceGetUtilizationRates(handle).gpu,
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    import pynvml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args(argv)
    pynvml.nvmlInit()
    log = CsvLogger(args.out, FIELDS)
    while True:
        for row in sample(pynvml):
            log.log(**row)
        time.sleep(args.seconds)


if __name__ == "__main__":
    main()
