from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def _run(command: list[str], cwd: Optional[str] = None, timeout_s: float = 5.0) -> str:
    try:
        result = subprocess.run(command, cwd=cwd, check=False, capture_output=True, text=True, timeout=timeout_s)
    except Exception as exc:
        return f"unavailable: {exc}"
    output = (result.stdout or result.stderr or "").strip()
    return output if output else f"exit_code={result.returncode}"


def collect_system_info(cl_lattice_path: Optional[str] = None, include_tt_smi: bool = False) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "env": {
            key: os.environ.get(key)
            for key in (
                "HF_MODEL",
                "MESH_DEVICE",
                "TT_VISIBLE_DEVICES",
                "TT_CACHE_PATH",
                "TT_METAL_HOME",
                "PYTHONPATH",
            )
            if os.environ.get(key) is not None
        },
    }
    if include_tt_smi:
        info["tt_smi"] = _run(["tt-smi"], timeout_s=5.0)
    if cl_lattice_path:
        path = Path(cl_lattice_path)
        info["cl_lattice_path"] = str(path)
        info["cl_lattice_commit"] = _run(["git", "rev-parse", "HEAD"], cwd=str(path))
        info["cl_lattice_status"] = _run(["git", "status", "--short"], cwd=str(path))
    return info


def write_system_info(path: Path, cl_lattice_path: Optional[str] = None, include_tt_smi: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(collect_system_info(cl_lattice_path, include_tt_smi=include_tt_smi), indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

