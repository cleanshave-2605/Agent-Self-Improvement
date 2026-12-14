"""Run development and paired evaluation with frozen lesson memory."""

import ast
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

from .isolation import run_candidate
from .model import Model
from .tasks import Case, Task


MAX_ATTEMPTS = 3
CODE_TOKENS = 384
LESSON_TOKENS = 64
DEV_SEEDS = (17, 18)
EVAL_SEEDS = (42, 123)
SECOND_TRIAL_SECONDS = 30 * 60
CONDITIONS = ("single", "retry", "memory")

CODE_SYSTEM = (
    "Write a standalone Python 3 module defining the requested function. Use only the "
    "standard library. Return the source code with no test calls, demonstrations, prints, "
    "or top-level assertions. An external harness will call the function. "
    "Follow the specification if debugging advice conflicts with it."
)
LESSON_SYSTEM = (
    "The repaired Python attempt passed the tests. Identify the concrete change "
    "that corrected the failure and generalize it into one debugging lesson. "
    "Start with an action verb and say what to do differently in a similar task. "
    "Use simple English with no code, numbers, examples, or test answers."
)
LESSON_GRAMMAR = '''
root ::= [A-Z] [A-Za-z'-]* ","? (" " word){3,23} "."
word ::= [A-Za-z] [A-Za-z'-]* ","?
'''


@dataclass(frozen=True)
class Attempt:
    seed: int
    task_id: str
    family: str
    condition: str
    attempt: int
    code: str | None
    public_pass: bool
    failure_tag: str | None
    feedback: str | None
    lesson_id: str | None
    prompt_tokens: int
    completion_tokens: int
    seconds: float


@dataclass(frozen=True)
class Lesson:
    id: str
    task_id: str
    family: str
    failure_tag: str
    seed: int
    attempt: int
    lesson: str


Trace = Callable[[dict], None]
Progress = Callable[[str], None]


def json_value(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True)


def brief(value: object, limit: int = 190) -> str:
    text = json_value(value)
    return text if len(text) <= limit else text[:limit] + "…"


def sampling_seed(seed: int, task_id: str, attempt: int | str) -> int:
    identity = f"{seed}/{task_id}/{attempt}".encode()
    return int.from_bytes(hashlib.sha256(identity).digest()[:4], "big") % (2**32 - 1)


def function_name(task: Task) -> str:
    return task.signature.split("(", 1)[0]


def extract_code(response: str) -> str | None:
    source = response.strip()
    fenced = re.findall(r"^[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```[ \t]*$",
                        source, re.MULTILINE | re.DOTALL)
    if len(fenced) > 1:
        return None
    if fenced:
        source = fenced[0].strip()
    else:
        source = re.sub(r"\A```(?:python|py)?[ \t]*\r?\n", "", source)
        source = re.sub(r"\r?\n[ \t]*```\Z", "", source).strip()
    return source if source and len(source) <= 10_000 else None


def prompt_for(task: Task, previous: Attempt | None, lesson: Lesson | None) -> str:
    example = task.public[0]
    arguments = ", ".join(brief(argument, 150) for argument in example.args)
    specification = [
        f"Function: {task.signature}\n{task.description}",
        f"Public example: {function_name(task)}({arguments}) should return {brief(example.expected)}.",
    ]
    if previous is None:
        return "\n\n".join(specification)
    lines = (previous.code or "").splitlines()
    rejected = "\n".join(f"{number:02d} | {line}" for number, line in enumerate(lines, start=1))
    sections = [
        f"Rejected source listing:\n{rejected or '(no valid source)'}",
        f"Public test feedback: {previous.feedback}",
    ]
    if lesson:
        sections.append(f"Debugging lesson from a different task: {lesson.lesson}")
    sections.extend(specification)
    sections.append(
        "Begin with a short Python comment starting with '# Fix:' that explains the needed change. "
        "Then implement the entire function using simple, explicit steps."
    )
    return "\n\n".join(sections)


def check_cases(task: Task, code: str, cases: Sequence[Case], *, disclose: bool) -> tuple[str | None, str | None]:
    executions = run_candidate(code, function_name(task), [case.args for case in cases])
    for case, execution in zip(cases, executions, strict=True):
        if execution.error:
            if not disclose:
                return case.tag, None
            return case.tag, f"Execution error for arguments {brief(case.args)}: {execution.error[:160]}"
        if json_value(execution.value) != json_value(case.expected):
            if not disclose:
                return case.tag, None
            detail = (f"{case.tag}: arguments {brief(case.args)} returned "
                      f"{brief(execution.value)}. Expected {brief(case.expected)}.")
            return case.tag, detail
    return None, None


def generate(
    model: Model,
    task: Task,
    seed: int,
    condition: str,
    trace: Trace,
    previous: Attempt | None = None,
    lesson: Lesson | None = None,
) -> Attempt:
    number = previous.attempt + 1 if previous else 1
    started = perf_counter()
    completion = model.complete(
        CODE_SYSTEM, prompt_for(task, previous, lesson),
        seed=sampling_seed(seed, task.id, number), max_tokens=CODE_TOKENS,
    )
    code = extract_code(completion.text)
    if not code:
        failure, feedback = "format", "Return one Python program with the requested function."
    else:
        try:
            ast.parse(code)
        except SyntaxError as exc:
            failure, feedback = "syntax", f"Python syntax error on line {exc.lineno}: {exc.msg}"
        else:
            failure, feedback = check_cases(task, code, task.public, disclose=True)
    attempt = Attempt(
        seed, task.id, task.family, condition, number, code, failure is None,
        failure, feedback, lesson.id if lesson else None, completion.prompt_tokens,
        completion.completion_tokens, perf_counter() - started,
    )
    trace(asdict(attempt))
    return attempt


def retrieve(memory: Sequence[Lesson], task: Task, failure_tag: str | None) -> Lesson | None:
    choices = (entry for entry in memory if entry.family == task.family)
    return min(choices, key=lambda entry: (entry.failure_tag != failure_tag, entry.id), default=None)


def retry(model: Model, task: Task, initial: Sequence[Attempt], condition: str,
          trace: Trace, memory: Sequence[Lesson] = ()) -> list[Attempt]:
    attempts = list(initial)
    while len(attempts) < MAX_ATTEMPTS and not attempts[-1].public_pass:
        previous = attempts[-1]
        lesson = retrieve(memory, task, previous.failure_tag) if condition == "memory" else None
        attempts.append(generate(model, task, previous.seed, condition, trace, previous, lesson))
    return attempts


def score(task: Task, final: Attempt) -> tuple[bool, float]:
    started = perf_counter()
    if not final.public_pass or final.code is None:
        return False, 0.0
    failure, _ = check_cases(task, final.code, task.private, disclose=False)
    return failure is None, perf_counter() - started


def safe_lesson(raw: str) -> str | None:
    lesson = raw.strip().removeprefix("- ").strip('"')
    if (re.fullmatch(r"[A-Za-z][A-Za-z ,'-]{14,218}[.!]?", lesson)
            and 4 <= len(lesson.split()) <= 24):
        return lesson
    return None


def distill(model: Model, task: Task, before: Attempt, after: Attempt, trace: Trace) -> Lesson | None:
    diagnostic = "The returned value differed from the expected result."
    if before.failure_tag in {"format", "syntax"}:
        diagnostic = "The submission was not valid Python source."
    elif before.feedback and before.feedback.startswith("Execution error"):
        diagnostic = "The candidate encountered an execution error on a public case."
    completion = model.complete(
        LESSON_SYSTEM,
        f"Public diagnostic: {diagnostic}\nFailure category: {before.failure_tag}\n"
        f"Failed source:\n{before.code or '(no source)'}\n\n"
        f"Repaired source:\n{after.code}\n\nWrite one debugging lesson about the fix.",
        seed=sampling_seed(after.seed, task.id, "lesson"), max_tokens=LESSON_TOKENS, grammar=LESSON_GRAMMAR,
    )
    lesson = safe_lesson(completion.text)
    trace({
        "seed": after.seed, "task_id": task.id, "family": task.family, "condition": "distill",
        "attempt": after.attempt, "accepted": lesson is not None,
        "proposed_lesson": completion.text,
        "prompt_tokens": completion.prompt_tokens, "completion_tokens": completion.completion_tokens,
    })
    if lesson and before.failure_tag:
        return Lesson(f"{task.id}:{after.seed}:{after.attempt}", task.id, task.family,
                      before.failure_tag, after.seed, after.attempt, lesson)
    return None


def develop(
    model: Model, tasks: Sequence[Task], trace: Trace, progress: Progress,
    replay: Mapping[tuple[int, str], Sequence[Attempt]] | None = None,
) -> tuple[Lesson, ...]:
    if any(task.split != "dev" for task in tasks):
        raise ValueError("Development can only read development tasks.")
    memory: dict[tuple[str, str, str], Lesson] = {}
    for seed in DEV_SEEDS:
        for task in tasks:
            previous = replay.get((seed, task.id), ()) if replay is not None else ()
            for attempt in previous:
                trace(asdict(attempt))
            initial = previous or [generate(model, task, seed, "dev", trace)]
            attempts = retry(model, task, initial, "dev", trace)
            final = attempts[-1]
            solved, _ = score(task, final)
            if solved and len(attempts) > 1:
                entry = distill(model, task, attempts[-2], final, trace)
                if entry:
                    memory.setdefault((entry.family, entry.failure_tag, entry.lesson.casefold()), entry)
            state = "pass" if solved else "fail"
            progress(f"Development {seed} | {task.id} | {state} in {len(attempts)} | {len(memory)} lessons")
        if len(memory) >= 4 and len({entry.family for entry in memory.values()}) >= 3:
            break
    return tuple(memory.values())


def result(task: Task, condition: str, attempts: list[Attempt], verdict: tuple[bool, float]) -> dict:
    solved, scoring_seconds = verdict
    return {
        "seed": attempts[0].seed,
        "task_id": task.id,
        "family": task.family,
        "condition": condition,
        "solved": solved,
        "attempts": len(attempts),
        "prompt_tokens": sum(attempt.prompt_tokens for attempt in attempts),
        "completion_tokens": sum(attempt.completion_tokens for attempt in attempts),
        "seconds": sum(attempt.seconds for attempt in attempts) + scoring_seconds,
        "lesson_ids": [attempt.lesson_id for attempt in attempts if attempt.lesson_id],
    }


def evaluate(
    model: Model, tasks: Sequence[Task], memory: tuple[Lesson, ...], seed: int,
    trace: Trace, record_result: Trace, progress: Progress,
) -> None:
    if any(task.split != "eval" for task in tasks):
        raise ValueError("Evaluation can only score held-out tasks.")
    if {task.id for task in tasks} & {entry.task_id for entry in memory}:
        raise ValueError("Lesson provenance overlaps with held-out tasks.")
    for index, task in enumerate(tasks):
        first = generate(model, task, seed, "shared", trace)
        first_verdict = score(task, first)
        record_result(result(task, "single", [first], first_verdict))
        states = {"single": first_verdict[0]}
        order = ("retry", "memory") if (index + seed) % 2 == 0 else ("memory", "retry")
        for condition in order:
            attempts = retry(model, task, [first], condition, trace, memory)
            verdict = first_verdict if len(attempts) == 1 else score(task, attempts[-1])
            record_result(result(task, condition, attempts, verdict))
            states[condition] = verdict[0]
        status = ", ".join(f"{condition} {'pass' if states[condition] else 'fail'}" for condition in CONDITIONS)
        progress(f"Evaluation {seed} | {task.id} | {status}")


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)
