"""Run and merge individual large-policy cases on Modal.

This utility is for resuming the expensive large-N policy block when only a
small number of hard instances remain.  Each remaining instance is run as an
independent Modal task and writes an individual fragment checkpoint, so progress
is visible even when some instances are much slower than the rest.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import modal


APP_NAME = "pandora-sequential-inspection-large-cases"
VOLUME_NAME = "pandora-paper-runs"
REMOTE_ROOT = "/root"
REMOTE_RESULTS = "/results"


app = modal.App(APP_NAME)
results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .workdir(REMOTE_ROOT)
    .add_local_python_source("pandora")
    .add_local_python_source("experiments")
    .add_local_file("requirements.txt", f"{REMOTE_ROOT}/requirements.txt")
    .add_local_dir("data", f"{REMOTE_ROOT}/data")
)


def _checkpoint_path(run_name: str) -> Path:
    return (
        Path(REMOTE_RESULTS)
        / run_name
        / "option_1"
        / ".checkpoints"
        / "shared_large_option_seed0.jsonl"
    )


def _fragment_dir(run_name: str) -> Path:
    return (
        Path(REMOTE_RESULTS)
        / run_name
        / "option_1"
        / ".checkpoints"
        / "shared_large_fragments"
    )


@app.function(
    image=image,
    volumes={REMOTE_RESULTS: results_volume},
    timeout=30 * 60,
    cpu=1,
    memory=4096,
)
def list_remaining_large_cases(run_name: str = "paper_full_shared_64cpu") -> list:
    """Return large-policy tasks that are not yet in the main checkpoint."""
    from experiments import config
    from experiments.parallel import generate_instance_tasks, _load_checkpoint
    from experiments.run_paper_comparison import _load_pools

    checkpoint_path = _checkpoint_path(run_name)
    _, completed = _load_checkpoint(str(checkpoint_path))
    main_pool, _, _ = _load_pools(None)

    tasks = generate_instance_tasks(
        range(2, 17),
        lambda n: 1000 if n <= config.DP_CUTOFF else 300,
        len(main_pool),
        config.SEED,
        legacy_sampling=True,
    )
    remaining = [task for task in tasks if task[1] >= 10 and task[0] not in completed]

    print(
        f"Large checkpoint has {len(completed)}/2100 records; "
        f"{len(remaining)} remaining.",
        flush=True,
    )
    return remaining


@app.function(
    image=image,
    volumes={REMOTE_RESULTS: results_volume},
    timeout=6 * 60 * 60,
    cpu=2,
    memory=8192,
)
def run_large_case(run_name: str, task: tuple) -> dict:
    """Run one large-policy instance and write a fragment checkpoint."""
    from experiments.parallel import _init_worker
    from experiments.run_paper_comparison import _load_pools
    from experiments.run_paper_shared import _large_policy_worker

    key, n_boxes, rep_idx, indices = task
    fragment_dir = _fragment_dir(run_name)
    fragment_dir.mkdir(parents=True, exist_ok=True)
    fragment_path = fragment_dir / f"{key}.json"

    if fragment_path.exists():
        return {"key": key, "status": "already_done"}

    main_pool, _, _ = _load_pools(None)
    _init_worker({"selected_boxes": main_pool})

    print(f"Starting large case {key} (N={n_boxes}, rep={rep_idx})", flush=True)
    started = time.time()
    result = _large_policy_worker(n_boxes, rep_idx, indices)
    elapsed = time.time() - started

    tmp_path = fragment_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump({"key": key, "result": result, "elapsed_seconds": elapsed}, fh)
        fh.write("\n")
    os.replace(tmp_path, fragment_path)
    results_volume.commit()

    print(f"Finished large case {key} in {elapsed:.1f}s", flush=True)
    return {"key": key, "status": "done", "elapsed_seconds": elapsed}


@app.function(
    image=image,
    volumes={REMOTE_RESULTS: results_volume},
    timeout=30 * 60,
    cpu=1,
    memory=4096,
)
def merge_large_case_fragments(run_name: str = "paper_full_shared_64cpu") -> dict:
    """Append completed fragment checkpoints to the main large checkpoint."""
    from experiments.parallel import _append_checkpoint, _load_checkpoint

    checkpoint_path = _checkpoint_path(run_name)
    fragment_dir = _fragment_dir(run_name)
    _, completed = _load_checkpoint(str(checkpoint_path))

    added = 0
    fragment_count = 0
    if fragment_dir.exists():
        for path in sorted(fragment_dir.glob("*.json")):
            fragment_count += 1
            with path.open("r", encoding="utf-8") as fh:
                entry = json.load(fh)
            key = entry["key"]
            if key not in completed:
                _append_checkpoint(str(checkpoint_path), key, entry["result"])
                completed[key] = entry["result"]
                added += 1

    results_volume.commit()
    print(
        f"Merged {added} new fragments; large checkpoint now has "
        f"{len(completed)}/2100 records.",
        flush=True,
    )
    return {
        "fragments": fragment_count,
        "added": added,
        "large_completed": len(completed),
        "large_remaining": 2100 - len(completed),
    }


@app.local_entrypoint()
def main(
    run_name: str = "paper_full_shared_64cpu",
    limit: int = 0,
    background: bool = False,
    merge_only: bool = False,
    list_only: bool = False,
):
    """Run all missing large-policy cases as independent Modal tasks."""
    if merge_only:
        summary = merge_large_case_fragments.remote(run_name)
        print(summary)
        return

    remaining = list_remaining_large_cases.remote(run_name)
    if limit and limit > 0:
        remaining = remaining[:limit]

    if list_only:
        print(json.dumps([task[0] for task in remaining], indent=2))
        return

    print(f"Dispatching {len(remaining)} large case(s).")
    if background:
        call_ids = []
        for task in remaining:
            call = run_large_case.spawn(run_name, task)
            call_ids.append(call.object_id)
            print(f"spawned {task[0]}: {call.object_id}")
        print(f"Spawned {len(call_ids)} background large-case task(s).")
        return

    if remaining:
        for result in run_large_case.map(
            [run_name] * len(remaining),
            remaining,
            order_outputs=False,
            return_exceptions=True,
        ):
            print(result)

    summary = merge_large_case_fragments.remote(run_name)
    print(summary)
