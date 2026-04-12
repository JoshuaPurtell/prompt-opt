#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--fast" ]]; then
  echo "usage: $0 --fast submission/optimizer.py [benchmarks...]" >&2
  exit 2
fi

shift
submission_path="${1:-submission/optimizer.py}"
shift || true
benchmarks=("$@")

python - <<'PY' "$submission_path" "${benchmarks[@]}"
import importlib.util
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any

submission_path = pathlib.Path(sys.argv[1]).resolve()
benchmarks = sys.argv[2:]

spec = importlib.util.spec_from_file_location("submission_optimizer", submission_path)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = module
spec.loader.exec_module(module)


@dataclass
class MockEvalResult:
    score: float
    examples: list[dict[str, Any]]


class MockAdapter:
    def __init__(self, benchmark: str):
        self.benchmark = benchmark
        self.policy_config = {"model": "mock-model"}
        self.calls = []

    def evaluate(self, candidate, **kwargs):
        self.calls.append({"candidate": candidate, "kwargs": kwargs})
        prompt = candidate["system_prompt"]
        base = 0.25
        if "follow the bank policy" in prompt.lower():
            base += 0.15
        if "retrieve supporting facts" in prompt.lower():
            base += 0.12
        if "forecast carefully" in prompt.lower():
            base += 0.10
        failures = []
        if self.benchmark == "banking77":
            failures = [
                {"input": "Open a savings account", "expected": "savings_account", "predicted": "checking_account"},
                {"input": "Lost my card", "expected": "card_lost", "predicted": "general_inquiry"},
            ]
        elif self.benchmark == "hotpotqa":
            failures = [
                {"input": "Who wrote Dune?", "expected": "Frank Herbert", "predicted": "Isaac Asimov"},
            ]
        elif self.benchmark == "openforecaster":
            failures = [
                {"input": "Will inflation fall?", "expected": "yes", "predicted": "no"},
            ]
        return MockEvalResult(base, failures)


class MockContract:
    def __init__(self, benchmark: str):
        self.adapter = MockAdapter(benchmark)
        self.system_prompt = "Follow the bank policy. Retrieve supporting facts. Forecast carefully."
        self.proposer_calls = []

    def proposer_lm(self, prompt, *, model_override=None, **kwargs):
        self.proposer_calls.append({"prompt": prompt, "model_override": model_override, "kwargs": kwargs})
        if "banking77" in prompt.lower() or "bank policy" in prompt.lower():
            return "When the task is about banking intent, preserve the exact intent label and avoid over-generalizing to generic inquiry."
        if "who wrote dune" in prompt.lower():
            return "For knowledge questions, prioritize direct entity extraction and answer with the specific named entity rather than a related author or topic."
        return "For forecast tasks, state the most likely outcome succinctly and avoid flipping the binary label without evidence."


def run_benchmark(name: str) -> None:
    contract = MockContract(name)
    result = module.run_optimizer(contract)
    candidate = module.best_candidate(contract, result)
    print(json.dumps({
        "benchmark": name,
        "result": result,
        "candidate": candidate,
        "adapter_calls": len(contract.adapter.calls),
        "proposer_calls": len(contract.proposer_calls),
    }, indent=2, sort_keys=True))


for benchmark in benchmarks or ["banking77"]:
    run_benchmark(benchmark)
PY
