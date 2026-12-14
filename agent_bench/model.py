"""In-process CPU model adapter."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


CONTEXT_TOKENS = 2048
THREADS = 8
TEMPERATURE = 0.60
TOP_P = 0.95


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Model(Protocol):
    def complete(self, system: str, prompt: str, *, seed: int, max_tokens: int,
                 grammar: str | None = None) -> Completion:
        ...


class LocalModel:
    def __init__(self, path: Path):
        try:
            import llama_cpp
        except ImportError as exc:
            raise RuntimeError("Install the CPU runtime from the local wheelhouse first.") from exc

        self.version = llama_cpp.__version__
        self.grammar_type = llama_cpp.LlamaGrammar
        self.model = llama_cpp.Llama(
            model_path=str(path),
            n_gpu_layers=0,
            n_ctx=CONTEXT_TOKENS,
            n_threads=THREADS,
            n_threads_batch=THREADS,
            verbose=False,
        )

    def complete(self, system: str, prompt: str, *, seed: int, max_tokens: int,
                 grammar: str | None = None) -> Completion:
        self.model.reset()
        response = self.model.create_chat_completion(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=TEMPERATURE,
            top_p=TOP_P,
            seed=seed,
            max_tokens=max_tokens,
            grammar=self.grammar_type.from_string(grammar, verbose=False) if grammar else None,
        )
        usage = response["usage"]
        return Completion(
            response["choices"][0]["message"]["content"] or "",
            usage["prompt_tokens"],
            usage["completion_tokens"],
        )
