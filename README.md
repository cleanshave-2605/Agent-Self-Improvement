# Agent Memory and Self-Improvement Benchmark

Does a coding agent fix more new Python tasks when it sees lessons distilled from its earlier fixes? This benchmark compares one attempt, up to three attempts with public-test feedback, and up to three attempts with the same feedback plus retrieved memory. It runs Qwen2.5-Coder-Instruct on CPU in the Python process.

## Run offline

Use Linux x86-64 with `/usr/bin/python3` (3.12 on the reference laptop), Bubblewrap (`bwrap`), and `libseccomp.so.2`. The project uses a Qwen Q4_K_M GGUF and the pinned CPU wheels under `assets/`. The command below uses the 3B model. If `.venv` is already set up, start with `verify`.

```sh
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip --no-index --find-links assets/wheelhouse -r requirements-cpu.txt
.venv/bin/python -m agent_bench verify
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m agent_bench run \
  --model assets/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --out runs/my-run
```

The output directory must be new. The default runs the second seed if evaluation on the first seed takes at most 30 minutes. Pass `--trials 1` or `--trials 2` to set the count explicitly. Candidate execution requires the worker preflight to pass.

If a run stops during development, start a new run with `--resume-development path/to/interrupted-run` to reuse its saved candidates. Use the same model, task suite, and generation settings. The new run builds its own memory snapshot and reports the reused work separately.

<details>
<summary>One-time download for a fresh checkout</summary>

```sh
mkdir -p assets/wheelhouse
/usr/bin/python3 -m pip download --only-binary=:all: \
  --index-url https://pypi.org/simple \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
  --dest assets/wheelhouse -r requirements-cpu.txt
curl -fL --retry 3 \
  https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  -o assets/qwen2.5-coder-3b-instruct-q4_k_m.gguf.part
printf '%s  %s\n' 724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7 \
  assets/qwen2.5-coder-3b-instruct-q4_k_m.gguf.part | sha256sum -c - && \
  mv assets/qwen2.5-coder-3b-instruct-q4_k_m.gguf.part \
    assets/qwen2.5-coder-3b-instruct-q4_k_m.gguf
```

The 3B GGUF is about 2.1 GB. The wheelhouse is specific to the operating system, architecture, and Python version used to download it. [Qwen model weights](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF) · [Runtime CPU wheels](https://abetlen.github.io/llama-cpp-python/whl/cpu/llama-cpp-python/)

</details>

## Experiment design

- **Tasks.** The suite has 12 development and 12 held-out tasks across ragged lists, boundaries, stable ordering, state updates, integer arithmetic, and text normalization. Each task has three public and six private cases with fixed expected values checked against a reference function.
- **Memory.** A development repair that passes both suites can yield one distilled lesson with task and failure provenance. Distillation uses a one-sentence output grammar to keep source code and numeric literals out of the lesson. The builder tries a second development seed if the first yields fewer than four lessons or lessons from fewer than three families. Evaluation uses the resulting frozen snapshot. Retrieval chooses one same-family lesson and prioritizes a matching failure tag.
- **Evaluation.** All three conditions start from the same generated answer per task and seed. The retry conditions use the same budgets and see feedback from public cases. Memory is eligible after a failed attempt. Each condition submits at its first public pass or when its budget ends. Private expected values stay in the scorer, and private scoring happens after submission.
- **Execution.** The candidate worker receives source and test inputs in a fresh Linux sandbox with limited filesystem access, blocked networking and subprocess creation, and bounded CPU time, memory, and output. The CPU model uses eight threads, a 2,048-token context, and up to 384 completion tokens per attempt.
- **Interpretation.** Pass rates use task-and-seed pairs. Attempts per solved task averages only successful submissions. Per-condition time and token counts charge the shared first attempt once to each condition. The report gives actual run totals separately. The small suite and fixed model make the results specific to this experiment.

## Reference laptop run

The 1.5B development pilots produced zero verified lessons. The measured run used Qwen2.5-Coder-3B-Instruct for development and all three evaluation conditions. Prompt, parser, and feedback calibration used development tasks. The final report covers both held-out seeds and includes a review of the tasks that received the frozen lesson. [Laptop benchmark report](runs/laptop-benchmark/report.md)

## Run artifacts

| File | Contents |
|---|---|
| `report.md` | Metrics, per-seed comparisons, retrieval exposure, and paired outcomes |
| `summary.json` | Machine-readable comparisons, model checksum, settings, and run totals |
| `run.json` | Initial run manifest for recovering interrupted development |
| `memory.json` | Frozen development lessons and provenance |
| `attempts.jsonl` | Generated candidates, public feedback, retrieval IDs, and inference usage |
| `results.jsonl` | Final scoring records for each held-out task and condition |
