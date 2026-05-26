"""Run the P-opening figure block independently.

This entry point generates the figures in Online Appendix EC.9 and EC.10
without waiting for the large-N policy benchmark.  It uses the same bundled
paper pool, old-style with-replacement sampling, and seed as the paper
comparison runner.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from experiments import config
from experiments.exp_p_opening import run_more_boxes_experiment
from experiments.parallel import (
    checkpoint_path_for,
    clear_checkpoint,
    generate_instance_tasks,
    run_parallel,
)
from experiments.run_paper_comparison import _load_pools, _parse_range
from experiments.run_paper_shared import (
    _p_opening_worker,
    _redirect_outputs,
    _write_p_opening_outputs,
)


def _preset_defaults(preset: str) -> dict:
    if preset == "full":
        return {
            "n_range": "1:8",
            "instances": 200,
            "more_boxes_n_range": "1:7",
            "output_subdir": "p_opening_full",
        }
    if preset == "smoke":
        return {
            "n_range": "2:4",
            "instances": 10,
            "more_boxes_n_range": "1:3",
            "output_subdir": "p_opening_smoke",
        }
    return {
        "n_range": "2:7",
        "instances": 100,
        "more_boxes_n_range": "1:6",
        "output_subdir": "p_opening_diagnostic",
    }


def _apply_defaults(args):
    defaults = _preset_defaults(args.preset)
    for key, value in defaults.items():
        if key == "output_subdir":
            continue
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.output_dir is None:
        args.output_dir = os.path.join(
            os.path.dirname(__file__), "..", "output", defaults["output_subdir"]
        )
    return args


def _write_metadata(option_dir: Path, args, p_opening_pool) -> None:
    metadata = {
        "runner": "p_opening_figures",
        "seed": config.SEED,
        "pool_source": "bundled paper pool",
        "p_opening_pool": len(p_opening_pool),
        "p_opening_ratio": "n_P / (n_P + n_F)",
        "p_opening_source_convention": "P-F_ratios.ipynb",
        "sampling": "np.random.RandomState(seed).randint with replacement",
        "n_range": _parse_range(args.n_range),
        "instances": args.instances,
        "more_boxes_n_range": _parse_range(args.more_boxes_n_range),
        "outputs": [
            "figure_EC9a_p_ratio_vs_proportion.png",
            "figure_EC9b_weitzman_vs_proportion.png",
            "figure_EC10a_low_dispersion.png",
            "figure_EC10b_high_dispersion.png",
            "figure_EC10c_p_ratio_vs_dispersion.png",
            "figure_EC10d_p_ratio_vs_num_boxes.png",
        ],
    }
    with (option_dir / "p_opening_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
        fh.write("\n")


def _clear_p_opening_outputs(option_dir: Path) -> None:
    for name in [
        "shared_p_opening_option_seed0",
        "shared_p_opening_old_way_option_seed0",
        "more_boxes",
    ]:
        clear_checkpoint(checkpoint_path_for(str(option_dir), name))
    for name in [
        "p_opening_analysis.csv",
        "figure_EC9a_p_ratio_vs_proportion.png",
        "figure_EC9b_weitzman_vs_proportion.png",
        "figure_EC10a_low_dispersion.png",
        "figure_EC10b_high_dispersion.png",
        "figure_EC10c_p_ratio_vs_dispersion.png",
        "figure_EC10d_p_ratio_vs_num_boxes.png",
    ]:
        path = option_dir / name
        if path.exists():
            path.unlink()


def run(args) -> dict:
    root_dir = Path(args.output_dir).resolve()
    option_dir = root_dir / "option_1"
    option_dir.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        _clear_p_opening_outputs(option_dir)

    _redirect_outputs(option_dir)
    _, p_opening_pool, _ = _load_pools(args.legacy_pool_dir)
    n_range = _parse_range(args.n_range)
    more_boxes_n_range = _parse_range(args.more_boxes_n_range)

    _write_metadata(option_dir, args, p_opening_pool)

    print(
        "P-opening figure run: "
        f"seed={config.SEED}, pool={len(p_opening_pool)}, "
        "ratio=n_P/(n_P+n_F), "
        f"N={n_range}, instances={args.instances}"
    )

    tasks = generate_instance_tasks(
        n_range,
        lambda _n: args.instances,
        len(p_opening_pool),
        config.SEED,
        legacy_sampling=True,
    )
    p_records = run_parallel(
        _p_opening_worker,
        tasks,
        shared_data={"selected_boxes": p_opening_pool},
        n_workers=args.workers,
        checkpoint_path=checkpoint_path_for(str(option_dir), "shared_p_opening_old_way_option_seed0"),
        desc="P-opening",
    )
    df = _write_p_opening_outputs(
        p_records,
        p_opening_pool,
        n_range,
        args.instances,
        option_dir,
    )
    run_more_boxes_experiment(n_range=more_boxes_n_range, n_workers=args.workers)

    outputs = [
        option_dir / "p_opening_analysis.csv",
        option_dir / "figure_EC9a_p_ratio_vs_proportion.png",
        option_dir / "figure_EC9b_weitzman_vs_proportion.png",
        option_dir / "figure_EC10a_low_dispersion.png",
        option_dir / "figure_EC10b_high_dispersion.png",
        option_dir / "figure_EC10c_p_ratio_vs_dispersion.png",
        option_dir / "figure_EC10d_p_ratio_vs_num_boxes.png",
    ]
    print("\nP-opening figure outputs:")
    for path in outputs:
        print(f"  {path}")

    return {
        "output_dir": str(root_dir),
        "option_dir": str(option_dir),
        "rows": int(len(df)),
        "outputs": [str(path) for path in outputs],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run P-opening paper figures independently."
    )
    parser.add_argument("--preset", default="diagnostic",
                        choices=["smoke", "diagnostic", "full"])
    parser.add_argument("--n-range", default=None)
    parser.add_argument("--instances", type=int, default=None)
    parser.add_argument("--more-boxes-n-range", default=None)
    parser.add_argument("--workers", type=int, default=config.DEFAULT_WORKERS)
    parser.add_argument("--legacy-pool-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--fresh", action="store_true")
    args = _apply_defaults(parser.parse_args())
    run(args)


if __name__ == "__main__":
    main()
