#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional


def parse_mesh_shape(value: str):
    parts = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) != 2:
        raise ValueError("--mesh-shape must use two comma-separated integers, e.g. 1,2")
    return parts


def parse_ids(value: Optional[str]) -> Optional[List[int]]:
    if not value:
        return None
    ids = [int(part.strip()) for part in value.split(",") if part.strip()]
    return ids or None


def resolve_fabric_config(ttnn, value: Optional[str]):
    if not value:
        return None
    name = value.strip()
    if not name or name.lower() in {"0", "false", "none", "disabled"}:
        return None
    if not name.startswith("FABRIC_"):
        name = f"FABRIC_{name}"
    return getattr(ttnn.FabricConfig, name)


def main() -> None:
    parser = argparse.ArgumentParser("Probe Tenstorrent mesh open without loading a model")
    parser.add_argument("--cl-lattice-path", type=str, default=None)
    parser.add_argument("--mesh-shape", type=str, default="1,2")
    parser.add_argument("--tt-visible-devices", type=str, default=None)
    parser.add_argument("--physical-device-ids", type=str, default=None)
    parser.add_argument("--use-physical-device-ids", action="store_true")
    parser.add_argument("--fabric-config", type=str, default="FABRIC_1D_RING")
    parser.add_argument("--trace-region-size", type=int, default=None)
    parser.add_argument("--num-command-queues", type=int, default=1)
    args = parser.parse_args()

    visible_devices = args.tt_visible_devices or args.physical_device_ids
    if visible_devices:
        os.environ["TT_VISIBLE_DEVICES"] = visible_devices

    if args.cl_lattice_path:
        sys.path.insert(0, str(Path(args.cl_lattice_path).expanduser()))

    import ttnn  # type: ignore

    mesh_shape = parse_mesh_shape(args.mesh_shape)
    physical_device_ids = parse_ids(args.physical_device_ids)

    print(f"TT_VISIBLE_DEVICES={os.environ.get('TT_VISIBLE_DEVICES')}", flush=True)
    print(f"available_device_ids={ttnn.get_device_ids()}", flush=True)
    print(
        "opening mesh "
        f"shape={mesh_shape} physical_device_ids={physical_device_ids if args.use_physical_device_ids else None} "
        f"fabric_config={args.fabric_config}",
        flush=True,
    )

    fabric_value = resolve_fabric_config(ttnn, args.fabric_config)
    if fabric_value is not None:
        ttnn.set_fabric_config(fabric_value)

    open_kwargs = {
        "mesh_shape": ttnn.MeshShape(*mesh_shape),
        "num_command_queues": args.num_command_queues,
    }
    if args.use_physical_device_ids and physical_device_ids is not None:
        open_kwargs["physical_device_ids"] = physical_device_ids
    if args.trace_region_size is not None:
        open_kwargs["trace_region_size"] = args.trace_region_size

    mesh_device = None
    try:
        mesh_device = ttnn.open_mesh_device(**open_kwargs)
        print(f"open ok num_devices={mesh_device.get_num_devices()}", flush=True)
    finally:
        if mesh_device is not None:
            ttnn.close_mesh_device(mesh_device)
        if fabric_value is not None:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()