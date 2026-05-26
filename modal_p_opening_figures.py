"""Modal launcher for the independent P-opening figure block."""

from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path
import subprocess
import sys

import modal


APP_NAME = "pandora-sequential-inspection-p-opening"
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


def _default_run_name(preset: str) -> str:
    stamp = _dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"p_opening_{preset}_{stamp}"


@app.function(
    image=image,
    volumes={REMOTE_RESULTS: results_volume},
    timeout=24 * 60 * 60,
    cpu=64,
    memory=131072,
)
def run_p_opening_figures(
    preset: str = "full",
    workers: int = 64,
    fresh: bool = False,
    run_name: str | None = None,
) -> dict:
    if preset not in {"smoke", "diagnostic", "full"}:
        raise ValueError("preset must be one of: smoke, diagnostic, full")

    run_name = run_name or _default_run_name(preset)
    output_dir = Path(REMOTE_RESULTS) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "experiments.run_p_opening_figures",
        "--preset",
        preset,
        "--workers",
        str(workers),
        "--output-dir",
        str(output_dir),
    ]
    if fresh:
        cmd.append("--fresh")

    stdout_log = output_dir / "p_opening_stdout.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    with stdout_log.open("w", encoding="utf-8") as out:
        process = subprocess.Popen(
            cmd,
            cwd=REMOTE_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            out.write(line)
        return_code = process.wait()

    results_volume.commit()
    if return_code != 0:
        raise RuntimeError(
            f"P-opening figure run failed with exit code {return_code}; "
            f"see {stdout_log}"
        )

    return {
        "run_name": run_name,
        "volume": VOLUME_NAME,
        "remote_output_dir": f"/{run_name}",
        "download_command": (
            f"modal volume get {VOLUME_NAME} /{run_name} "
            "./modal_outputs --force"
        ),
    }


@app.local_entrypoint()
def main(
    preset: str = "full",
    workers: int = 64,
    fresh: bool = False,
    run_name: str = "",
    wait: bool = False,
):
    actual_run_name = run_name or _default_run_name(preset)
    kwargs = {
        "preset": preset,
        "workers": workers,
        "fresh": fresh,
        "run_name": actual_run_name,
    }
    if wait:
        result = run_p_opening_figures.remote(**kwargs)
        print("\nP-opening Modal run complete.")
        for key, value in result.items():
            print(f"{key}: {value}")
    else:
        call = run_p_opening_figures.spawn(**kwargs)
        print("\nP-opening Modal run spawned.")
        print(f"function_call_id: {call.object_id}")
        try:
            print(f"dashboard_url: {call.get_dashboard_url()}")
        except Exception:
            pass
        print(f"run_name: {actual_run_name}")
        print(f"volume: {VOLUME_NAME}")
        print(
            "download_command: "
            f"modal volume get {VOLUME_NAME} /{actual_run_name} "
            "./modal_outputs --force"
        )
