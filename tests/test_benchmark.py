import re
import unittest

from agent_bench.benchmark import CODE_SYSTEM, develop, evaluate, extract_code
from agent_bench.model import Completion
from agent_bench.tasks import Case, Task


def echo(value):
    return value


def fixture(task_id, split):
    return Task(
        id=task_id, split=split, family="synthetic", signature=f"{task_id}(value)",
        description="Return the supplied value unchanged.",
        public=(Case(("public",), "public", "identity"),),
        private=(Case(("PRIVATE_INPUT",), "PRIVATE_INPUT", "identity"),), reference=echo,
    )


class ScriptedModel:
    def __init__(self):
        self.calls = []

    def complete(self, system, prompt, *, seed, max_tokens, grammar=None):
        self.calls.append((system, prompt, seed, max_tokens))
        if system != CODE_SYSTEM:
            return Completion("Preserve input values whenever the specification requires identity.", 12, 10)
        name = re.search(r"Function: (\w+)\(", prompt)[1]
        retry = "Public test feedback:" in prompt
        memory = "Debugging lesson from a different task:" in prompt
        output = "value" if retry and (name.startswith("dev") or memory) else "None"
        return Completion(f"def {name}(value):\n    return {output}\n", 16, 8)


class BenchmarkTests(unittest.TestCase):
    def test_extracts_single_python_block_from_chat_output(self):
        code = "def echo(value):\n    return value"
        self.assertEqual(extract_code(f"I fixed the return value.\n```python\n{code}\n```"), code)
        self.assertEqual(extract_code(f"```python\n{code}"), code)
        self.assertEqual(extract_code(f"{code}\n```"), code)
        self.assertIsNone(extract_code(f"```python\n{code}\n```\n```python\n{code}\n```"))

    def test_shared_attempt_and_private_isolation(self):
        model = ScriptedModel()
        dev, held_out = fixture("dev_echo", "dev"), fixture("eval_echo", "eval")
        trace, results = [], []
        memory = develop(model, [dev], trace.append, lambda _: None)
        self.assertEqual(len(memory), 1)
        self.assertEqual(memory[0].task_id, dev.id)
        dev_calls = len(model.calls)
        evaluate(model, [held_out], memory, 42, trace.append, results.append, lambda _: None)
        first, baseline_second, _, memory_second = model.calls[dev_calls:]
        self.assertNotIn("feedback", first[1])
        self.assertEqual(baseline_second[2], memory_second[2])
        self.assertNotIn(memory[0].lesson, baseline_second[1])
        self.assertIn(memory[0].lesson, memory_second[1])
        self.assertFalse(any("PRIVATE_INPUT" in prompt for _, prompt, _, _ in model.calls))
        self.assertEqual([(row["condition"], row["attempts"], row["solved"]) for row in results], [
            ("single", 1, False), ("retry", 3, False), ("memory", 2, True),
        ])
        self.assertEqual([row["prompt_tokens"] for row in results], [16, 48, 32])
        self.assertEqual(sum(row["condition"] == "shared" for row in trace), 1)

    def test_private_failure_does_not_trigger_retry(self):
        class PublicOnlyModel:
            def complete(self, *args, **kwargs):
                return Completion("def eval_echo(value):\n    return 'public'\n")

        traces, results = [], []
        evaluate(PublicOnlyModel(), [fixture("eval_echo", "eval")], (), 42,
                 traces.append, results.append, lambda _: None)
        self.assertEqual(len(traces), 1)
        self.assertTrue(traces[0]["public_pass"])
        self.assertTrue(all(row["attempts"] == 1 and not row["solved"] for row in results))

    def test_development_rejects_held_out_task(self):
        with self.assertRaisesRegex(ValueError, "only read development"):
            develop(ScriptedModel(), [fixture("eval_echo", "eval")], self.fail, self.fail)


if __name__ == "__main__":
    unittest.main()
