"""CLI: parametrically generate a batch of UAV airframes as native USD."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from uav_foundation_isaaclab.airframes.sampling import DEFAULT_PREFIX, sample_airframe
from uav_foundation_isaaclab.airframes.usd import build_airframe_usd


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-generate UAV airframe USDs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prefix", type=str, default=DEFAULT_PREFIX)
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Optional JSON manifest path; defaults to <output-dir>/manifest.json")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    manifest_path = args.manifest or (args.output_dir / "manifest.json")
    records: list[dict] = []

    for variant_index in range(args.count):
        sample = sample_airframe(rng, variant_index, prefix=args.prefix)
        usd_path = args.output_dir / f"{sample.variant_id}.usd"
        build_airframe_usd(sample, usd_path)
        record = {"variant_id": sample.variant_id, "usd_path": str(usd_path), **asdict(sample)}
        record = {k: (list(v) if isinstance(v, tuple) else v) for k, v in record.items()}
        records.append(record)
        print(f"[{variant_index + 1:>4d}/{args.count}] {sample.variant_id} mass={sample.mass_kg:.3f}kg "
              f"l_arm={sample.arm_length_m*100:.1f}cm twr={sample.thrust_to_weight_ratio:.2f}")

    with manifest_path.open("w") as fp:
        json.dump({"prefix": args.prefix, "seed": args.seed, "count": args.count, "samples": records}, fp, indent=2)
    print(f"Wrote {args.count} airframes to {args.output_dir}; manifest: {manifest_path}")


if __name__ == "__main__":
    main()
