"""Command-line entry points for verification and offline runs."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

from .benchmark import (
    CODE_TOKENS, DEV_SEEDS, EVAL_SEEDS, MAX_ATTEMPTS, SECOND_TRIAL_SECONDS, Attempt,
    develop, evaluate, function_name, json_value, write_json,
)
from .isolation import preflight
from .model import CONTEXT_TOKENS, TEMPERATURE, THREADS, TOP_P, LocalModel
from .report import write_report
from .tasks import TASKS


def verify() -> None:
    splits = Counter((task.split, task.family) for task in TASKS)
    if (len(TASKS) != 24 or len({task.id for task in TASKS}) != 24
            or len(splits) != 12 or set(splits.values()) != {2}
            or {task.split for task in TASKS} != {"dev", "eval"}
            or len({task.family for task in TASKS}) != 6):
        raise ValueError("Expected 24 unique tasks with two tasks per family in each split.")
    for task in TASKS:
        cases = task.public + task.private
        if (len(task.public) != 3 or len(task.private) != 6
                or len({json_value(case.args) for case in cases}) != len(cases)
                or not function_name(task).isidentifier()):
            raise ValueError(f"Invalid fixture structure for {task.id}.")
        for case in cases:
            actual = task.reference(*deepcopy(case.args))
            if json_value(actual) != json_value(case.expected):
                raise ValueError(f"Reference disagrees with a fixture for {task.id} ({case.tag}).")
    preflight()
    print(f"Verified {len(TASKS)} tasks, 216 fixtures, and the isolated worker.")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_development(path: Path, metadata: dict) -> dict[tuple[int, str], list[Attempt]]:
    summary = path / "summary.json"
    if summary.is_file():
        source = json.loads(summary.read_text(encoding="utf-8"))["metadata"]
    else:
        source = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if (source["status"] != "incomplete" or source["seeds"]
            or source["model_sha256"] != metadata["model_sha256"]
            or source.get("task_suite_sha256", metadata["task_suite_sha256"]) != metadata["task_suite_sha256"]
            or source["settings"] != metadata["settings"]
            or (path / "results.jsonl").stat().st_size):
        raise ValueError("Resume requires a development-only interrupted run with identical model and settings.")
    families = {task.id: task.family for task in TASKS if task.split == "dev"}
    replay: dict[tuple[int, str], list[Attempt]] = {}
    with (path / "attempts.jsonl").open(encoding="utf-8") as trace:
        for line in trace:
            row = json.loads(line)
            if row["condition"] == "distill":
                continue
            attempt = Attempt(**row)
            key = attempt.seed, attempt.task_id
            previous = replay.setdefault(key, [])
            if (attempt.condition != "dev" or attempt.seed not in DEV_SEEDS
                    or families.get(attempt.task_id) != attempt.family
                    or attempt.lesson_id is not None or attempt.attempt != len(previous) + 1
                    or attempt.attempt > MAX_ATTEMPTS or (previous and previous[-1].public_pass)):
                raise ValueError("Invalid development attempt history for resume.")
            previous.append(attempt)
    return replay


def run(path: Path, out: Path, trials: str, resume: Path | None = None) -> None:
    started = perf_counter()
    model_hash = sha256(path)
    verify()
    dev_tasks = [task for task in TASKS if task.split == "dev"]
    eval_tasks = [task for task in TASKS if task.split == "eval"]
    metadata = {
        "model": path.name,
        "model_sha256": model_hash,
        "task_suite_sha256": sha256(Path(__file__).with_name("tasks.py")),
        "runtime": "llama-cpp-python (CPU)",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "settings": {
            "threads": THREADS, "context_tokens": CONTEXT_TOKENS,
            "temperature": TEMPERATURE, "top_p": TOP_P, "code_tokens": CODE_TOKENS,
            "attempt_limits": {"single": 1, "retry": MAX_ATTEMPTS, "memory": MAX_ATTEMPTS},
        },
        "development_seeds": [], "seeds": [], "trial_policy": trials, "status": "incomplete",
        "memory_entries": [],
    }
    replay = read_development(resume, metadata) if resume else {}
    reused_ids = {(attempt.seed, attempt.task_id, attempt.attempt)
                  for group in replay.values() for attempt in group}
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "run.json", metadata)
    attempts: list[dict] = []
    results: list[dict] = []
    development_seconds = evaluation_seconds = 0.0
    development_started = evaluation_started = None
    try:
        model = LocalModel(path)
        metadata["runtime"] = f"llama-cpp-python {model.version} (CPU)"
        with (out / "attempts.jsonl").open("x", encoding="utf-8") as trace_file, \
                (out / "results.jsonl").open("x", encoding="utf-8") as results_file:
            def trace(row: dict) -> None:
                trace_file.write(json.dumps(row) + "\n")
                trace_file.flush()
                attempts.append(row)

            def record_result(row: dict) -> None:
                results_file.write(json.dumps(row) + "\n")
                results_file.flush()
                results.append(row)

            def progress(message: str) -> None:
                print(message, flush=True)

            development_started = perf_counter()
            memory = develop(model, dev_tasks, trace, progress, replay)
            development_seconds = perf_counter() - development_started
            development_started = None
            metadata["memory_entries"] = [asdict(entry) for entry in memory]
            write_json(out / "memory.json", metadata["memory_entries"])
            metadata["memory_sha256"] = sha256(out / "memory.json")
            metadata["development_seeds"] = [seed for seed in DEV_SEEDS if any(
                row["seed"] == seed and row["condition"] == "dev" for row in attempts
            )]
            progress(f"Froze {len(memory)} lessons across {len({entry.family for entry in memory})} families.")

            evaluation_started = perf_counter()
            metadata["seeds"].append(EVAL_SEEDS[0])
            evaluate(model, eval_tasks, memory, EVAL_SEEDS[0], trace, record_result, progress)
            if trials == "2" or (trials == "auto" and perf_counter() - evaluation_started <= SECOND_TRIAL_SECONDS):
                metadata["seeds"].append(EVAL_SEEDS[1])
                evaluate(model, eval_tasks, memory, EVAL_SEEDS[1], trace, record_result, progress)
            evaluation_seconds = perf_counter() - evaluation_started
            evaluation_started = None
        metadata["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        metadata["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        finished = perf_counter()
        metadata["development_seconds"] = (finished - development_started
                                           if development_started is not None else development_seconds)
        metadata["evaluation_seconds"] = (finished - evaluation_started
                                          if evaluation_started is not None else evaluation_seconds)
        metadata["wall_seconds"] = finished - started
        if resume:
            reused = [attempt for attempt in attempts if attempt["condition"] == "dev"
                      and (attempt["seed"], attempt["task_id"], attempt["attempt"]) in reused_ids]
            metadata["reused_development_attempts"] = len(reused)
            metadata["reused_development_seconds"] = sum(attempt["seconds"] for attempt in reused)
        for phase, conditions in (
            ("development", {"dev", "distill"}), ("evaluation", {"shared", "retry", "memory"}),
        ):
            for field in ("prompt_tokens", "completion_tokens"):
                metadata[f"{phase}_{field}"] = sum(
                    attempt[field] for attempt in attempts if attempt["condition"] in conditions
                )
        write_report(out, metadata, results, attempts)
    print(f"Results written to {out / 'report.md'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("verify", help="Verify all fixtures and run the worker preflight")
    runner = subcommands.add_parser("run", help="Build memory and run offline inference")
    runner.add_argument("--model", type=Path, required=True, help="Local Qwen GGUF model file")
    runner.add_argument("--out", type=Path, required=True, help="New directory for results")
    runner.add_argument("--trials", choices=("auto", "1", "2"), default="auto",
                        help="Automatic mode runs a second trial if the first takes at most 30 minutes")
    runner.add_argument("--resume-development", type=Path,
                        help="Reuse a development-only interrupted run with the same tasks and model settings")
    args = parser.parse_args()
    try:
        if args.command == "verify":
            verify()
        else:
            run(args.model, args.out, args.trials, args.resume_development)
    except KeyboardInterrupt:
        print("Run interrupted.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
