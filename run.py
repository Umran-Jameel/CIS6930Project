"""One command for generation, frozen CLIP evaluation, and analysis.

This file coordinates the work. The three scientific stages live in generate.py,
evaluate.py, and analyze.py so each stage can be read on its own.
"""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from common import CLIP_COMMIT, ROOT, config_fingerprint, load_config, sha256_file
from common import validate_config, write_json
from common import processor_name


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_output(*arguments: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *arguments], text=True,
            stderr=subprocess.DEVNULL, timeout=20,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/full.json")
    parser.add_argument("--output", type=Path, help="Fresh output directory (relative paths start at repo root).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config["evaluation"]["device"] = args.device
    if args.batch_size is not None:
        config["evaluation"]["batch_size"] = args.batch_size
    if args.output:
        config["output_dir"] = str(args.output)
    validate_config(config)
    output = ROOT / Path(config["output_dir"]).expanduser()
    # Refusing reuse prevents results from different experiments being mixed.
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}. Choose --output with a fresh path.")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    distributions = list(importlib.metadata.distributions())
    packages = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in distributions)
    (output / "environment.txt").write_text("\n".join(packages) + "\n")
    # A version string alone cannot identify a Git-installed package's revision.
    direct_urls = {dist.metadata["Name"]: json.loads(dist.read_text("direct_url.json"))
                   for dist in distributions if dist.read_text("direct_url.json")}
    write_json(output / "package_sources.json", direct_urls)
    # Include the exact local sources as well as the Git commit: a dirty checkout
    # can differ from its last commit, and those changes also affect the result.
    snapshot = output / "source"
    snapshot.mkdir()
    source_hashes = {}
    for path in sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("requirements*.txt")):
        (snapshot / path.name).write_bytes(path.read_bytes())
        source_hashes[path.name] = sha256_file(path)
    record = {
        "status": "running", "started_utc": utc_now(), "stage": "setup",
        "config": config, "config_sha256": config_fingerprint(config),
        "config_source": str(args.config.resolve()), "argv": sys.argv,
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--porcelain"),
        "clip_base_commit": CLIP_COMMIT, "source_sha256": source_hashes,
        "python": sys.version, "platform": platform.platform(),
        "processor": processor_name(),
    }
    (output / "source/git.diff").write_text(git_output("diff", "HEAD") + "\n")
    started = time.perf_counter()
    try:
        # Imports happen inside the recorded run, so a missing dependency leaves
        # a useful failure record instead of looking like a completed experiment.
        from generate import generate_dataset
        from evaluate import evaluate_models
        from analyze import analyze_results

        stages = [("generation", generate_dataset), ("evaluation", evaluate_models)]
        for name, stage in stages:
            record["stage"] = name
            write_json(output / "run.json", record)
            print(f"Starting {name}: {output}", flush=True)
            stage(config, output)
        record["stage"] = "analysis"
        write_json(output / "run.json", record)
        analyze_results(output)
        record["status"] = "completed"
        record["result"] = json.loads((output / "analysis/summary.json").read_text())
    except BaseException as error:
        record["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["finished_utc"] = utc_now()
        record["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / "run.json", record)
    print(f"Finished. Read {output / 'analysis/results.md'}", flush=True)


if __name__ == "__main__":
    main()
