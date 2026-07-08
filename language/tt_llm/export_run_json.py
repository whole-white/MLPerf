#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _read_text(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _parse_mlperf_summary(text: Optional[str]) -> Dict[str, str]:
    if not text:
        return {}

    parsed: Dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower().replace(" ", "_")
        value = value.strip()
        if key and value:
            parsed[key] = value
    return parsed


def export_run_json(
    run_dir: str | Path,
    output_dir: str | Path = "data/llm",
    timestamp: Optional[str] = None,
) -> Path:
    run_path = Path(run_dir)
    output_path = Path(output_dir)
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    mlperf_summary_text = _read_text(run_path / "mlperf_log_summary.txt")
    payload = {
        "timestamp": stamp,
        "run_dir": str(run_path),
        "config": _read_json(run_path / "resolved_config.json"),
        "system_info": _read_json(run_path / "system_info.json"),
        "mlperf_summary": _parse_mlperf_summary(mlperf_summary_text),
        "mlperf_summary_text": mlperf_summary_text,
        "tt_metrics_summary": _read_json(run_path / "tt_metrics_summary.json"),
        "tt_metrics": _read_jsonl(run_path / "tt_metrics.jsonl"),
        "warmup_metrics": _read_jsonl(run_path / "warmup_metrics.jsonl"),
    }

    output_path.mkdir(parents=True, exist_ok=True)
    archive_path = output_path / f"{stamp}.json"
    archive_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    return archive_path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Export a completed TT LLM MLPerf run to a timestamped JSON file")
    p.add_argument("--run-dir", required=True, help="Completed run output directory")
    p.add_argument("--output-dir", default="data/llm", help="Directory for timestamped JSON archives")
    p.add_argument("--timestamp", default=None, help="Override archive timestamp, e.g. 20260708_153000")
    return p


def main() -> None:
    args = parser().parse_args()
    archive_path = export_run_json(args.run_dir, args.output_dir, timestamp=args.timestamp)
    print(archive_path)


if __name__ == "__main__":
    main()
