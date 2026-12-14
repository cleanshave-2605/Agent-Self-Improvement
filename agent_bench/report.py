"""Summarize complete task-and-seed comparisons from benchmark traces."""

from collections import Counter, defaultdict
from pathlib import Path
import json


CONDITIONS = {
    "single": "Single attempt",
    "retry": "Retries without memory",
    "memory": "Retries with memory",
}
OUTCOMES = ("helped", "unchanged", "worse")


def _group_results(results):
    by_task = defaultdict(dict)
    for row in results:
        key = row["seed"], row["task_id"]
        condition = row["condition"]
        if condition not in CONDITIONS:
            raise ValueError(f"Unrecognized condition {condition!r}")
        if condition in by_task[key]:
            raise ValueError(f"Duplicate result for {key} and {condition}")
        by_task[key][condition] = row
    return by_task


def _metrics(groups):
    scores = {}
    for condition in CONDITIONS:
        rows = [group[condition] for group in groups]
        solved = [row for row in rows if row["solved"]]
        scores[condition] = {
            "tasks": len(rows),
            "solved": len(solved),
            "pass_rate": len(solved) / len(rows) if rows else None,
            "mean_attempts_per_solved": (
                sum(row["attempts"] for row in solved) / len(solved) if solved else None
            ),
            "seconds": sum(row["seconds"] for row in rows),
            "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "completion_tokens": sum(row["completion_tokens"] for row in rows),
            "api_inference_usd": 0,
        }
    baseline = scores["retry"]["pass_rate"]
    for score in scores.values():
        rate = score["pass_rate"]
        score["delta_pp_vs_retry"] = 100 * (rate - baseline) if rate is not None else None
    return scores


def _trace(attempts):
    trace = defaultdict(lambda: defaultdict(list))
    for row in attempts:
        condition = row["condition"]
        if condition in {"shared", "retry", "memory"}:
            key = row["seed"], row["task_id"]
            trace[key][condition].append({
                "attempt": row["attempt"],
                "public_pass": row["public_pass"],
                "failure_tag": row.get("failure_tag"),
                "lesson_id": row.get("lesson_id"),
            })
    for conditions in trace.values():
        for rows in conditions.values():
            rows.sort(key=lambda row: row["attempt"])
    return trace


def _case(key, group, trace, lessons):
    retry, memory = group["retry"], group["memory"]
    delta = int(memory["solved"]) - int(retry["solved"])
    outcome = {1: "helped", 0: "unchanged", -1: "worse"}[delta]
    memory_trace = trace["shared"] + trace["memory"]
    mismatches = []
    for previous, current in zip(memory_trace, memory_trace[1:]):
        lesson = lessons.get(current["lesson_id"])
        previous_tag = previous["failure_tag"]
        if lesson and previous_tag and lesson["failure_tag"] != previous_tag:
            mismatches.append({
                "attempt": current["attempt"],
                "lesson_id": lesson["id"],
                "lesson_tag": lesson["failure_tag"],
                "preceding_failure_tag": previous_tag,
            })
    return {
        "seed": key[0],
        "task_id": key[1],
        "family": retry["family"],
        "outcome": outcome,
        "retry_solved": retry["solved"],
        "memory_solved": memory["solved"],
        "retry_attempts": retry["attempts"],
        "memory_attempts": memory["attempts"],
        "lesson_ids": list(dict.fromkeys(memory["lesson_ids"])),
        "tag_mismatches": mismatches,
        "trace": dict(trace),
    }


def _summary(metadata, results, attempts):
    groups = _group_results(results)
    complete = {key: group for key, group in sorted(groups.items()) if set(group) == CONDITIONS.keys()}
    seeds = list(dict.fromkeys([*metadata.get("seeds", []), *(seed for seed, _ in groups)]))
    trace = _trace(attempts)
    lessons = {lesson["id"]: lesson for lesson in metadata.get("memory_entries", [])}
    cases = [_case(key, group, trace[key], lessons) for key, group in complete.items()]
    counts = Counter(case["outcome"] for case in cases)
    exposed = Counter(case["outcome"] for case in cases if case["lesson_ids"])
    return {
        "metadata": metadata,
        "overall": _metrics(list(complete.values())),
        "by_seed": {
            str(seed): _metrics([group for (trial, _), group in complete.items() if trial == seed])
            for seed in seeds
        },
        "task_seed_pairs": len(complete),
        "partial_task_seed_pairs_excluded": len(groups) - len(complete),
        "paired_outcomes": {outcome: counts[outcome] for outcome in OUTCOMES},
        "paired_outcomes_with_retrieval": {outcome: exposed[outcome] for outcome in OUTCOMES},
        "cases": cases,
    }


def _table_cell(value):
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _condition_table(scores):
    lines = [
        "| Condition | Solved | Pass rate | Δ vs. retries (pp) | Attempts per solved task | Seconds | Prompt tokens | Completion tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, label in CONDITIONS.items():
        row = scores[condition]
        rate = row["pass_rate"]
        delta = row["delta_pp_vs_retry"]
        attempts = row["mean_attempts_per_solved"]
        cells = [
            label,
            f'{row["solved"]}/{row["tasks"]}',
            f"{rate:.1%}" if rate is not None else "—",
            f"{delta:+.1f}" if delta is not None else "—",
            f"{attempts:.2f}" if attempts is not None else "—",
            f'{row["seconds"]:.1f}',
            f'{row["prompt_tokens"]:,}',
            f'{row["completion_tokens"]:,}',
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _attempt_text(rows):
    labels = []
    for row in rows:
        status = "public pass" if row["public_pass"] else row["failure_tag"] or "public failure"
        labels.append(f'{row["attempt"]} {status}')
    return ", ".join(labels) or "—"


def _trace_rows(cases):
    rows = []
    for case in cases:
        traces = case["trace"]
        retry = "solved" if case["retry_solved"] else "failed"
        memory = "solved" if case["memory_solved"] else "failed"
        cells = [
            case["seed"],
            case["task_id"],
            f"{retry} → {memory}",
            case["outcome"],
            f'{case["retry_attempts"]} / {case["memory_attempts"]}',
            _attempt_text(traces.get("shared", [])),
            _attempt_text(traces.get("retry", [])),
            _attempt_text(traces.get("memory", [])),
            ", ".join(case["lesson_ids"]) or "—",
        ]
        rows.append("| " + " | ".join(map(_table_cell, cells)) + " |")
    return rows


def _lesson_evidence(case, lessons):
    task = _table_cell(case["task_id"])
    if not case["lesson_ids"]:
        return f'- **{task}**, seed {case["seed"]}. The memory condition retrieved zero lessons.'
    advice = []
    for lesson_id in case["lesson_ids"]:
        if lesson_id in lessons:
            lesson = lessons[lesson_id]
            advice.append(f'{lesson_id} (“{lesson["lesson"]}”)')
        else:
            advice.append(lesson_id)
    evidence = f'The memory condition received {_table_cell(", ".join(advice))}.'
    if case["tag_mismatches"]:
        mismatch = case["tag_mismatches"][0]
        evidence += (
            f' At attempt {mismatch["attempt"]}, the lesson targeted '
            f'`{mismatch["lesson_tag"]}` after a `{mismatch["preceding_failure_tag"]}` failure.'
        )
    return f'- **{task}**, seed {case["seed"]}. {evidence}'


def _markdown(summary):
    meta = summary["metadata"]
    lessons = {lesson["id"]: lesson for lesson in meta.get("memory_entries", [])}
    lines = [
        "# Agent Memory and Self-Improvement Benchmark",
        "",
        f'Run status **{meta.get("status", "unknown")}**.',
        f'Model **{_table_cell(meta.get("model", "unknown"))}**. '
        f'Runtime **{_table_cell(meta.get("runtime", "unknown"))}**.',
        f'Compared **{summary["task_seed_pairs"]}** complete task-and-seed pairs. '
        f'Excluded **{summary["partial_task_seed_pairs_excluded"]}** partial pairs.',
        "",
        "## Held-out results",
        "",
        *_condition_table(summary["overall"]),
        "",
        "Condition time and tokens include the shared first attempt in each condition. "
        "Local inference incurred USD 0 in API fees. A dash marks an undefined rate or mean.",
        "",
    ]
    for seed, scores in summary["by_seed"].items():
        lines.extend([f"### Seed {seed}", "", *_condition_table(scores), ""])

    lines.extend([
        "## Paired retry outcomes",
        "",
        "| Outcome | All pairs | Pairs with retrieved advice |",
        "|---|---:|---:|",
    ])
    for outcome in OUTCOMES:
        total = summary["paired_outcomes"][outcome]
        exposed = summary["paired_outcomes_with_retrieval"][outcome]
        lines.append(f"| {outcome.capitalize()} | {total} | {exposed} |")
    lines.extend([
        "",
        "Outcomes compare final pass/fail for retries without memory and retries with memory. "
        "The public-test history shows what each retry saw before private scoring.",
        "",
    ])
    if summary["cases"]:
        lines.extend([
            "| Seed | Task | Retry → memory | Outcome | Attempts (retry / memory) | Shared first attempt | Retry feedback | Memory feedback | Lessons |",
            "|---:|---|---|---|---|---|---|---|---|",
            *_trace_rows(summary["cases"]),
            "",
        ])
    if not any(summary["paired_outcomes_with_retrieval"].values()):
        lines.extend([
            "No held-out pair received a learned lesson, so the run provides no measured exposure to memory.",
            "",
        ])

    lines.extend(["### Retrieved advice", ""])
    for outcome, heading in (
        ("helped", "Helped"),
        ("unchanged", "Unchanged"),
        ("worse", "Worse"),
    ):
        examples = [case for case in summary["cases"] if case["outcome"] == outcome]
        if outcome != "worse":
            examples = [case for case in examples if case["lesson_ids"]][:1]
        if examples:
            lines.extend([
                f"**{heading}**",
                "",
                *[_lesson_evidence(case, lessons) for case in examples],
                "",
            ])
    if summary["paired_outcomes"]["worse"]:
        lines.extend([
            "The lesson text and preceding diagnostic provide evidence for assessing potentially "
            "misleading advice. Outcome changes and tag mismatches are descriptive evidence.",
            "",
        ])
    else:
        lines.extend(["No worse outcomes were observed among complete pairs.", ""])

    lines.extend(["## Run costs", ""])
    for key, label in (
        ("development_seconds", "Development and lesson building"),
        ("evaluation_seconds", "Held-out evaluation"),
        ("wall_seconds", "Final run wall time"),
    ):
        if key in meta:
            lines.append(f"- {label} took {meta[key]:.1f} seconds.")
    if meta.get("reused_development_attempts"):
        lines.append(
            f'- The run reused {meta["reused_development_attempts"]} earlier development attempts '
            f'and includes their tokens. Those attempts took {meta["reused_development_seconds"]:.1f} '
            'seconds before the final run began.'
        )
    for prefix, label in (("development", "Development"), ("evaluation", "Held-out evaluation")):
        prompt = meta.get(f"{prefix}_prompt_tokens")
        completion = meta.get(f"{prefix}_completion_tokens")
        if prompt is not None and completion is not None:
            lines.append(f"- {label} used {prompt:,} prompt and {completion:,} completion tokens in actual model calls.")
    noun = "lesson" if len(lessons) == 1 else "lessons"
    lines.append(f"- The frozen development memory contains {len(lessons)} {noun}.")
    if "model_sha256" in meta:
        lines.append(f'- Model SHA-256 `{meta["model_sha256"]}`.')
    lines.append("")
    return "\n".join(lines)


def write_report(out: Path, metadata: dict, results: list[dict], attempts: list[dict]) -> None:
    """Write Markdown and JSON using the same matched task-and-seed cohort."""
    summary = _summary(metadata, results, attempts)
    out.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n"),
        ("report.md", _markdown(summary)),
    ):
        temporary = out / f".{name}.tmp"
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(out / name)
