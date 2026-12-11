"""GPU environment helpers for Cloud Run GPU training jobs."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)


def log_gpu_environment() -> None:
    """Log runtime GPU/CUDA info (Cloud Run mounts drivers at /usr/local/nvidia)."""
    logger.info("LD_LIBRARY_PATH=%s", os.environ.get("LD_LIBRARY_PATH", ""))
    try:
        import implicit.gpu

        logger.info("implicit HAS_CUDA=%s", implicit.gpu.HAS_CUDA)
    except ImportError:
        logger.warning("implicit is not installed")

    if shutil.which("nvidia-smi") is None:
        logger.warning("nvidia-smi not found; ALS will run on CPU")
        return
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in result.stdout.strip().splitlines():
        logger.info("gpu: %s", line)


def skip_eval_from_env() -> bool:
    """Return True when SKIP_EVAL is set (recommended for 1h Cloud Run GPU timeout)."""
    return os.environ.get("SKIP_EVAL", "").strip().lower() in {"1", "true", "yes"}
