"""Modal entry point for the shared paper-scale numerical run.

This uses the shared per-instance runner:

    modal run modal_paper_shared_run.py --preset full --workers 64 --fresh --run-name paper_full_shared_64cpu

By default the local entry point starts a background Modal function call with
``spawn`` and returns immediately.  Pass ``--wait`` to block until completion.
"""

from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path
import subprocess
import sys

import modal


APP_NAME = "pandora-sequential-inspection-paper-shared"
VOLUME_NAME = "pandora-paper-runs"
REMOTE_ROOT = "/root"
REMOTE_RESULTS = "/results"


app = modal.App(APP_NAME)
results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "lmodern",
        "poppler-utils",
        "texlive-fonts-recommended",
        "texlive-latex-base",
        "texlive-latex-extra",
    )
    .pip_install_from_requirements("requirements.txt")
    .workdir(REMOTE_ROOT)
    .add_local_python_source("pandora")
    .add_local_python_source("experiments")
    .add_local_file("requirements.txt", f"{REMOTE_ROOT}/requirements.txt")
    .add_local_file("README.md", f"{REMOTE_ROOT}/README.md")
    .add_local_dir("data", f"{REMOTE_ROOT}/data")
    .add_local_dir("tests", f"{REMOTE_ROOT}/tests")
)


def _default_run_name(preset: str) -> str:
    stamp = _dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"shared_{preset}_{stamp}"


@app.function(
    image=image,
    volumes={REMOTE_RESULTS: results_volume},
    timeout=24 * 60 * 60,
    cpu=64,
    memory=131072,
)
def run_shared_paper(
    preset: str = "smoke",
    workers: int = 64,
    fresh: bool = True,
    run_name: str | None = None,
) -> dict:
    """Run the shared paper script inside one Modal worker."""
    if preset not in {"smoke", "diagnostic", "full"}:
        raise ValueError("preset must be one of: smoke, diagnostic, full")

    run_name = run_name or _default_run_name(preset)
    output_dir = Path(REMOTE_RESULTS) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "experiments.run_paper_shared",
        "--preset",
        preset,
        "--workers",
        str(workers),
        "--output-dir",
        str(output_dir),
        "--reference-figure-dir",
        f"{REMOTE_ROOT}/data/paper_reference_figures",
    ]
    if fresh:
        cmd.append("--fresh")

    stdout_log = output_dir / "modal_stdout.log"
    stderr_log = output_dir / "modal_stderr.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    with stdout_log.open("w", encoding="utf-8") as out, stderr_log.open(
        "w", encoding="utf-8"
    ) as err:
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
            f"shared paper run failed with exit code {return_code}; "
            f"see {stdout_log} and {stderr_log}"
        )

    pdf_name = {
        "smoke": "paper_comparison_smoke_report.pdf",
        "diagnostic": "paper_comparison_N2_7_report.pdf",
        "full": "paper_comparison_full_report.pdf",
    }[preset]
    return {
        "run_name": run_name,
        "volume": VOLUME_NAME,
        "remote_output_dir": f"/{run_name}",
        "remote_pdf": f"/{run_name}/{pdf_name}",
        "download_command": (
            f"modal volume get {VOLUME_NAME} /{run_name} "
            "./modal_outputs --force"
        ),
    }


@app.local_entrypoint()
def main(
    preset: str = "smoke",
    workers: int = 64,
    fresh: bool = True,
    run_name: str = "",
    wait: bool = False,
):
    """Launch the shared Modal run."""
    actual_run_name = run_name or _default_run_name(preset)
    kwargs = {
        "preset": preset,
        "workers": workers,
        "fresh": fresh,
        "run_name": actual_run_name,
    }
    if wait:
        result = run_shared_paper.remote(**kwargs)
        print("\nShared Modal run complete.")
        for key, value in result.items():
            print(f"{key}: {value}")
    else:
        call = run_shared_paper.spawn(**kwargs)
        print("\nShared Modal run spawned.")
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
