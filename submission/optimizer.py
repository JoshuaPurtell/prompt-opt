"""Failure-driven dynamic instruction optimizer.

This module intentionally stays conservative:
- all scoring goes through ``contract.adapter.evaluate()``
- all LLM calls go through ``contract.proposer_lm``
- every proposer call passes ``model_override=contract.adapter.policy_config.get('model')``

The optimizer starts from the seed system prompt, scores it on the training split,
collects the failures, asks the proposer for a concise instruction fix, appends
that fix to the system prompt, and keeps the new prompt only when validation
improves. The loop runs for up to three rounds.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

_TRAIN_SPLITS = ("trainset", "train", "training")
_VAL_SPLITS = ("valset", "val", "validation", "dev")
_MAX_ROUNDS = 3
_MAX_FAILURES_FOR_PROMPT = 8


@dataclass
class EvalResult:
    score: float = float("-inf")
    raw: Any = None
    failures: list[dict[str, str]] = field(default_factory=list)
    total_examples: int = 0


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(value)


def _first_attr(obj: Any, names: Sequence[str]) -> Any:
    for name in names:
        if isinstance(obj, Mapping) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def _normalize_score(result: Any) -> float:
    if isinstance(result, (int, float)) and not isinstance(result, bool):
        return float(result)
    if isinstance(result, Mapping):
        for key in (
            "score",
            "mean_score",
            "accuracy",
            "objective",
            "reward",
            "val_score",
            "train_score",
        ):
            value = result.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    for name in ("score", "mean_score", "accuracy", "objective", "reward", "value"):
        value = _first_attr(result, (name,))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return float("-inf")


def _extract_examples(result: Any) -> list[dict[str, Any]]:
    payload = None
    if isinstance(result, Mapping):
        for key in ("examples", "records", "rows", "predictions", "details", "failures"):
            value = result.get(key)
            if isinstance(value, list):
                payload = value
                break
    else:
        for name in ("examples", "records", "rows", "predictions", "details", "failures"):
            value = getattr(result, name, None)
            if isinstance(value, list):
                payload = value
                break
    if not payload:
        return []
    normalized = []
    for item in payload:
        if isinstance(item, Mapping):
            normalized.append(dict(item))
        else:
            data = {}
            for key in ("input", "expected", "expected_output", "expected_answer", "gold", "target", "prediction", "predicted", "predicted_output", "output", "response", "correct", "is_correct", "passed"):
                if hasattr(item, key):
                    data[key] = getattr(item, key)
            normalized.append(data)
    return normalized


def _example_text(example: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = example.get(key)
        if value is not None:
            return _as_text(value)
    return ""


def _is_failure(example: Mapping[str, Any]) -> bool:
    for key in ("correct", "is_correct", "passed"):
        value = example.get(key)
        if isinstance(value, bool):
            return not value
    expected = _example_text(example, ("expected", "expected_output", "expected_answer", "gold", "target"))
    predicted = _example_text(example, ("predicted", "predicted_output", "prediction", "output", "response"))
    if expected and predicted:
        return expected.strip() != predicted.strip()
    return True


def _collect_failures(result: Any) -> list[dict[str, str]]:
    failures: list[dict[str, str]] = []
    for example in _extract_examples(result):
        if not _is_failure(example):
            continue
        failures.append(
            {
                "input": _example_text(example, ("input", "question", "prompt", "text", "query")),
                "expected": _example_text(example, ("expected", "expected_output", "expected_answer", "gold", "target")),
                "predicted": _example_text(example, ("predicted", "predicted_output", "prediction", "output", "response")),
            }
        )
    return failures


def _candidate_from_prompt(system_prompt: str) -> dict[str, str]:
    return {"system_prompt": system_prompt}


def _candidate_prompt(candidate: Any) -> str:
    if candidate is None:
        return ""
    if isinstance(candidate, Mapping):
        for key in ("system_prompt", "prompt", "instruction", "instructions", "text"):
            value = candidate.get(key)
            if isinstance(value, str):
                return value
    for name in ("system_prompt", "prompt", "instruction", "instructions", "text"):
        value = getattr(candidate, name, None)
        if isinstance(value, str):
            return value
    if isinstance(candidate, str):
        return candidate
    return ""


def _seed_system_prompt(contract: Any) -> str:
    sources = (
        _first_attr(contract, ("system_prompt", "seed_system_prompt", "initial_system_prompt")),
        _candidate_prompt(_first_attr(contract, ("candidate", "seed_candidate", "initial_candidate"))),
        _candidate_prompt(_first_attr(getattr(contract, "adapter", None), ("system_prompt", "seed_system_prompt", "initial_system_prompt"))),
        _candidate_prompt(_first_attr(getattr(contract, "task", None), ("system_prompt", "seed_system_prompt", "initial_system_prompt"))),
    )
    for source in sources:
        if isinstance(source, str) and source.strip():
            return source
    return ""


def _policy_model(contract: Any) -> Any:
    adapter = getattr(contract, "adapter", None)
    policy_config = getattr(adapter, "policy_config", {}) if adapter is not None else {}
    if isinstance(policy_config, Mapping):
        return policy_config.get("model")
    return getattr(policy_config, "get", lambda *_: None)("model")


def _call_proposer(contract: Any, prompt: str) -> str:
    proposer = getattr(contract, "proposer_lm")
    model_override = _policy_model(contract)

    call_variants = (
        lambda: proposer(prompt, model_override=model_override),
        lambda: proposer(messages=[{"role": "user", "content": prompt}], model_override=model_override),
        lambda: proposer({"messages": [{"role": "user", "content": prompt}]}, model_override=model_override),
    )
    last_error: Exception | None = None
    for call in call_variants:
        try:
            response = call()
            return _response_text(response)
        except TypeError as exc:
            last_error = exc
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("proposer_lm call failed without raising an exception")


def _response_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, Mapping):
        for key in ("text", "content", "message", "output", "response"):
            value = response.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, Mapping):
                inner = _response_text(value)
                if inner:
                    return inner
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            text = _response_text(choice)
            if text:
                return text
    for name in ("text", "content", "message", "output", "response"):
        value = getattr(response, name, None)
        if isinstance(value, str):
            return value
        if value is not None:
            inner = _response_text(value)
            if inner:
                return inner
    return _as_text(response)


def _trim_instruction(text: str) -> str:
    cleaned = re.sub(r"```(?:[a-zA-Z0-9_-]+)?", "", text).replace("```", "").strip()
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return " ".join(sentence.strip() for sentence in sentences[:3] if sentence.strip())


def _build_fix_prompt(system_prompt: str, failures: Sequence[Mapping[str, str]]) -> str:
    lines = [
        "You are improving a system prompt for an automated benchmark optimizer.",
        "Return a concise 1-3 sentence instruction fix that can be appended to the current system prompt.",
        "Focus on recurring failure patterns, not on any single example.",
        "Do not include bullets, markdown, or preamble.",
        "",
        "Current system prompt:",
        system_prompt.strip() or "<empty>",
        "",
        "Failing examples:",
    ]
    for index, example in enumerate(failures[:_MAX_FAILURES_FOR_PROMPT], start=1):
        lines.extend(
            [
                f"{index}. input: {example.get('input', '')}",
                f"   expected: {example.get('expected', '')}",
                f"   predicted: {example.get('predicted', '')}",
            ]
        )
    return "\n".join(lines)


def _evaluate_split(contract: Any, system_prompt: str, split: str) -> EvalResult:
    adapter = contract.adapter
    candidate = _candidate_from_prompt(system_prompt)
    attempts = (
        lambda: adapter.evaluate(candidate, split=split),
        lambda: adapter.evaluate(candidate, dataset=split),
        lambda: adapter.evaluate(candidate, subset=split),
        lambda: adapter.evaluate(candidate, mode=split),
        lambda: adapter.evaluate(candidate, split),
        lambda: adapter.evaluate(candidate),
    )
    last_error: Exception | None = None
    for attempt_fn in attempts:
        try:
            result = attempt_fn()
            return EvalResult(
                score=_normalize_score(result),
                raw=result,
                failures=_collect_failures(result),
                total_examples=len(_extract_examples(result)),
            )
        except TypeError as exc:
            last_error = exc
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("adapter.evaluate failed without raising an exception")


def _evaluate(contract: Any, system_prompt: str, split_names: Sequence[str]) -> EvalResult:
    last_error: Exception | None = None
    for split_name in split_names:
        try:
            return _evaluate_split(contract, system_prompt, split_name)
        except TypeError as exc:
            last_error = exc
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return _evaluate_split(contract, system_prompt, split_names[0])


def _append_instruction(system_prompt: str, instruction: str) -> str:
    instruction = _trim_instruction(instruction)
    if not instruction:
        return system_prompt
    prompt = system_prompt.strip()
    if not prompt:
        return instruction
    if instruction in prompt:
        return prompt
    return f"{prompt}\n\n{instruction}"


def run_optimizer(contract: Any) -> dict:
    """Run the bounded failure-driven instruction search.

    Returns a JSON-serializable dictionary with the full optimization trace.
    """

    seed_prompt = _seed_system_prompt(contract)
    current_prompt = seed_prompt
    best_prompt = seed_prompt

    train_result = _evaluate(contract, current_prompt, _TRAIN_SPLITS)
    best_val_result = _evaluate(contract, current_prompt, _VAL_SPLITS)
    best_score = best_val_result.score

    history: list[dict[str, Any]] = [
        {
            "round": 0,
            "stage": "seed",
            "train_score": train_result.score,
            "val_score": best_val_result.score,
            "failures": train_result.failures,
            "system_prompt": current_prompt,
        }
    ]

    for round_index in range(1, _MAX_ROUNDS + 1):
        failures = train_result.failures[:_MAX_FAILURES_FOR_PROMPT]
        if not failures:
            break

        prompt = _build_fix_prompt(current_prompt, failures)
        fix = _trim_instruction(_call_proposer(contract, prompt))
        if not fix:
            break

        candidate_prompt = _append_instruction(current_prompt, fix)
        if candidate_prompt == current_prompt:
            break

        candidate_train = _evaluate(contract, candidate_prompt, _TRAIN_SPLITS)
        candidate_val = _evaluate(contract, candidate_prompt, _VAL_SPLITS)

        round_record = {
            "round": round_index,
            "fix": fix,
            "train_score": candidate_train.score,
            "val_score": candidate_val.score,
            "train_failures": candidate_train.failures,
            "system_prompt": candidate_prompt,
        }

        if candidate_val.score > best_score:
            current_prompt = candidate_prompt
            train_result = candidate_train
            best_val_result = candidate_val
            best_score = candidate_val.score
            best_prompt = candidate_prompt
            round_record["accepted"] = True
        else:
            round_record["accepted"] = False
        history.append(round_record)

    return {
        "system_prompt": best_prompt,
        "best_system_prompt": best_prompt,
        "train_score": f"{train_result.score:.12g}",
        "val_score": f"{best_val_result.score:.12g}",
        "best_score": f"{best_score:.12g}",
        "rounds": json.dumps(history, ensure_ascii=False, sort_keys=True),
    }


def best_candidate(contract: Any, result: Any = None) -> dict[str, str]:
    """Return the best candidate prompt from a prior run result.

    If ``result`` is missing or does not contain a prompt, the optimizer is run
    once to produce a candidate.
    """

    if result is None:
        result = run_optimizer(contract)

    if isinstance(result, Mapping):
        for key in ("best_system_prompt", "system_prompt", "prompt"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return {"system_prompt": value}
        candidates = result.get("candidates")
        if isinstance(candidates, list) and candidates:
            best_item = None
            best_score = float("-inf")
            for item in candidates:
                if not isinstance(item, Mapping):
                    continue
                score = item.get("val_score", item.get("score", item.get("train_score", float("-inf"))))
                if isinstance(score, str):
                    try:
                        score = float(score)
                    except ValueError:
                        score = float("-inf")
                if isinstance(score, (int, float)) and float(score) > best_score:
                    best_score = float(score)
                    best_item = item
            if best_item is not None:
                prompt = _candidate_prompt(best_item)
                if prompt:
                    return {"system_prompt": prompt}

    prompt = _candidate_prompt(result)
    if prompt:
        return {"system_prompt": prompt}
    return {"system_prompt": _seed_system_prompt(contract)}


__all__ = ["best_candidate", "run_optimizer"]
