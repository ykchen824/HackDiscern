"""Lazy-imported Tinker SDK, Inkling-2-Mini renderer, loss, and backoff helpers."""

from __future__ import annotations

import asyncio
import inspect
import random
import time
from typing import Any, Awaitable, Callable, Sequence, TypeVar

T = TypeVar("T")

FREE_TINKER_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
FREE_TINKER_MAX_CONTEXT = 65536


def assert_free_tinker_model(
    base_model: str | None,
    context_window: int = FREE_TINKER_MAX_CONTEXT,
    allow_paid: bool = False,
) -> None:
    """Enforce Tinker `$0.00` free-tier model ID and 64K context guardrails."""
    if allow_paid:
        return
    if base_model is not None and base_model.strip() != FREE_TINKER_MODEL_ID:
        raise ValueError(
            f"Blocked non-free Tinker model_id {base_model!r}. "
            f"To guarantee $0.00 usage, use {FREE_TINKER_MODEL_ID!r} or pass --allow-paid-tinker."
        )
    if int(context_window) > FREE_TINKER_MAX_CONTEXT:
        raise ValueError(
            f"Blocked context_window={context_window} > {FREE_TINKER_MAX_CONTEXT}. "
            "Free Tinker tier is limited to 64K context; pass --allow-paid-tinker to override."
        )


def resolve_tokenizer_model_name(base_model: str, explicit: str | None = None) -> str:
    """Strip Tinker `:peft:...` suffixes to get the base HuggingFace/Tinker model ID."""
    if explicit and explicit.strip():
        return explicit.strip()
    if ":peft:" in base_model:
        return base_model.split(":peft:", 1)[0]
    if ":" in base_model and base_model.count(":") >= 2:
        return base_model.split(":", 1)[0]
    return base_model


def require_tinker_packages() -> tuple[Any, Any, Any]:
    """Import `tinker`, `tinker.types`, and `tinker_cookbook` lazily with clear error messages."""
    try:
        import tinker
        from tinker import types
    except ImportError as exc:
        raise ImportError(
            "Missing `tinker` package. Install Tinker dependencies via:\n"
            "  pip install -r requirements.txt"
        ) from exc

    try:
        import tinker_cookbook
    except ImportError as exc:
        raise ImportError(
            "Missing `tinker-cookbook` package. Install it via:\n"
            "  pip install tinker-cookbook tml-renderers"
        ) from exc

    return tinker, types, tinker_cookbook


def load_renderer_and_tokenizer(
    base_model: str,
    tokenizer_model: str | None = None,
    training_client: Any | None = None,
) -> tuple[Any, Any]:
    """Resolve tokenizer and `tinker_cookbook` renderer matching `Inkling-2-Mini-ugc-writer-v1`."""
    require_tinker_packages()
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    candidates = [base_model]
    stripped = resolve_tokenizer_model_name(base_model, tokenizer_model)
    if stripped not in candidates:
        candidates.append(stripped)

    last_exc: Exception | None = None
    for candidate in candidates:
        try:
            tokenizer = get_tokenizer(candidate)
            renderer_name = model_info.get_recommended_renderer_name(candidate)
            try:
                renderer = get_renderer(renderer_name, tokenizer, model_name=candidate)
            except TypeError:
                renderer = get_renderer(renderer_name, tokenizer)
            return renderer, tokenizer
        except Exception as exc:
            last_exc = exc

    if training_client is not None and hasattr(training_client, "get_tokenizer"):
        tokenizer = training_client.get_tokenizer()
        renderer_name = model_info.get_recommended_renderer_name(stripped)
        try:
            renderer = get_renderer(renderer_name, tokenizer, model_name=base_model)
        except TypeError:
            renderer = get_renderer(renderer_name, tokenizer)
        return renderer, tokenizer

    assert last_exc is not None
    raise last_exc


def _to_tml_chat_messages(messages: list[dict[str, str]]) -> list[Any]:
    """Convert standard `{role, content}` dicts into `tml_renderers.chat.Message` objects."""
    from tml_renderers import chat

    role_map = {
        "system": chat.AuthorKind.System,
        "user": chat.AuthorKind.User,
        "assistant": chat.AuthorKind.Assistant,
    }
    converted = []
    for m in messages:
        kind = role_map.get(m.get("role", "user").lower(), chat.AuthorKind.User)
        converted.append(
            chat.Message(
                content=chat.Text(str(m.get("content", ""))),
                author=chat.Author(kind),
            )
        )
    return converted


def _shrink_user_message(
    messages: list[dict[str, str]],
    keep_ratio: float,
) -> list[dict[str, str]]:
    """Trim the middle of the longest `user` message while preserving head task & tail audit prompt."""
    user_indices = [i for i, m in enumerate(messages) if m.get("role", "").lower() == "user"]
    if not user_indices:
        return messages
    target_idx = max(user_indices, key=lambda i: len(str(messages[i].get("content", ""))))
    content = str(messages[target_idx].get("content", ""))
    target_len = max(512, int(len(content) * max(0.1, min(0.95, keep_ratio))))
    if len(content) <= target_len:
        return messages
    head_len = int(target_len * 0.55)
    tail_len = max(128, target_len - head_len - 80)
    omitted = len(content) - head_len - tail_len
    trimmed = (
        content[:head_len]
        + f"\n\n... [MIDDLE TRUNCATED {omitted} CHARS TO FIT 64K CONTEXT] ...\n\n"
        + content[-tail_len:]
    )
    updated = [dict(m) for m in messages]
    updated[target_idx]["content"] = trimmed
    return updated


def _build_supervised_pair(
    messages: list[dict[str, str]],
    renderer: Any,
    effort: float,
) -> tuple[Any, Any]:
    from tinker_cookbook.renderers import TrainOnWhat

    try:
        try:
            return renderer.build_supervised_example(
                messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=effort
            )
        except TypeError:
            return renderer.build_supervised_example(
                messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
            )
    except (TypeError, AttributeError):
        tml_msgs = _to_tml_chat_messages(messages)
        try:
            return renderer.build_supervised_example(
                tml_msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=effort
            )
        except TypeError:
            return renderer.build_supervised_example(
                tml_msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
            )


def messages_to_tinker_datum(
    messages: list[dict[str, str]],
    renderer: Any,
    max_length: int = 65536,
    effort: float = 0.0,
) -> Any:
    """Convert chat messages into a Tinker `Datum` while never truncating the assistant target."""
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    cur_msgs = messages
    try:
        model_input, weights = _build_supervised_pair(cur_msgs, renderer, effort)
        for _ in range(6):
            length = getattr(model_input, "length", None)
            if length is None or length <= max_length - 16:
                break
            keep_ratio = ((max_length - 64) / float(length)) * 0.90
            shrunk = _shrink_user_message(cur_msgs, keep_ratio)
            if shrunk == cur_msgs:
                break
            cur_msgs = shrunk
            model_input, weights = _build_supervised_pair(cur_msgs, renderer, effort)
        return datum_from_model_input_weights(
            model_input, weights, max_length=max_length, reduction="mean"
        )
    except Exception:
        from tinker_cookbook.supervised.data import conversation_to_datum

        return conversation_to_datum(
            messages=cur_msgs,
            renderer=renderer,
            max_length=max_length,
        )


def build_generation_prompt(
    messages: list[dict[str, str]],
    renderer: Any,
    tokenizer: Any | None = None,
    effort: float = 0.0,
) -> Any:
    """Build a `ModelInput` prompt for Tinker `SamplingClient.sample`."""
    try:
        return renderer.build_generation_prompt(messages, effort=effort)
    except TypeError:
        try:
            return renderer.build_generation_prompt(messages)
        except (TypeError, AttributeError):
            pass
    except AttributeError:
        pass

    try:
        tml_msgs = _to_tml_chat_messages(messages)
        try:
            return renderer.build_generation_prompt(tml_msgs, effort=effort)
        except TypeError:
            return renderer.build_generation_prompt(tml_msgs)
    except Exception:
        if tokenizer is not None:
            from tinker import types

            joined = (
                "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in messages)
                + "\n\nASSISTANT:\n"
            )
            return types.ModelInput.from_ints(tokenizer.encode(joined))
        raise


def fit_generation_prompt_to_budget(
    messages: list[dict[str, str]],
    renderer: Any,
    tokenizer: Any | None = None,
    effort: float = 0.0,
    max_prompt_tokens: int = 63360,
) -> Any:
    """Build a generation ModelInput guaranteed to fit within `max_prompt_tokens`."""
    cur_msgs = messages
    model_input = build_generation_prompt(cur_msgs, renderer, tokenizer, effort=effort)
    for _ in range(6):
        length = getattr(model_input, "length", None)
        if length is None or length <= max_prompt_tokens:
            break
        keep_ratio = (max_prompt_tokens / float(length)) * 0.90
        shrunk = _shrink_user_message(cur_msgs, keep_ratio)
        if shrunk == cur_msgs:
            break
        cur_msgs = shrunk
        model_input = build_generation_prompt(cur_msgs, renderer, tokenizer, effort=effort)
    return model_input


def get_stop_sequences(renderer: Any) -> list[Any] | None:
    """Safely fetch stop sequences from renderer if supported."""
    if hasattr(renderer, "get_stop_sequences"):
        try:
            return renderer.get_stop_sequences()
        except Exception:
            return None
    return None


def _as_float_list(seq: Any) -> list[float]:
    if hasattr(seq, "tolist"):
        return [float(x) for x in seq.tolist()]
    return [float(x) for x in seq]


def compute_weighted_cross_entropy_loss(result: Any, batch: Sequence[Any]) -> float | None:
    """Compute exact weighted NLL loss from Tinker `forward_backward` result & batch."""
    outputs = getattr(result, "loss_fn_outputs", None)
    if not outputs:
        return getattr(result, "loss", None)

    total_nll = 0.0
    total_w = 0.0
    for out, datum in zip(outputs, batch):
        logprobs = _as_float_list(out["logprobs"])
        weights = _as_float_list(datum.loss_fn_inputs["weights"])
        for lp, w in zip(logprobs, weights):
            total_nll -= lp * w
            total_w += w

    if total_w <= 0.0:
        return None
    return round(total_nll / total_w, 6)


async def await_tinker_future(obj: Any) -> Any:
    """Await a Tinker APIFuture / BackcompatFuture without calling sync `.result()` in async."""
    if inspect.isawaitable(obj):
        return await obj
    if hasattr(obj, "result_async"):
        return await obj.result_async()
    if hasattr(obj, "result"):
        return obj.result()
    return obj


async def async_create_sampling_client(
    service_client: Any,
    base_model: str | None = None,
    model_path: str | None = None,
    allow_paid: bool = False,
    record_stability_info: bool = False,
) -> Any:
    """Create a Tinker SamplingClient asynchronously with free-tier guardrail."""
    if not model_path and base_model:
        assert_free_tinker_model(base_model, allow_paid=allow_paid)

    kwargs: dict[str, Any] = {}
    if model_path:
        kwargs["model_path"] = model_path
    else:
        kwargs["base_model"] = base_model

    if record_stability_info:
        try:
            sig = inspect.signature(service_client.create_sampling_client)
            if "record_stability_info" in sig.parameters:
                kwargs["record_stability_info"] = True
        except (TypeError, ValueError):
            pass

    res = service_client.create_sampling_client(**kwargs)
    return await await_tinker_future(res)


async def async_get_rl_sampling_client(
    training_client: Any,
    record_stability_info: bool = False,
    inflight: bool = False,
) -> Any:
    """Fetch a sampling client from `training_client`, probing optional v2 RL kwargs safely."""
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(training_client.save_weights_and_get_sampling_client)
        params = sig.parameters
        if record_stability_info and "record_stability_info" in params:
            kwargs["record_stability_info"] = True
        if inflight and "kind" in params:
            kwargs["kind"] = "inflight"
    except (TypeError, ValueError):
        pass
    res = training_client.save_weights_and_get_sampling_client(**kwargs)
    return await await_tinker_future(res)


async def async_save_weights_for_sampler(
    training_client: Any,
    name: str,
    ttl_seconds: int | None = None,
) -> Any:
    """Save sampler weights, attaching optional TTL for Tinker free storage hygiene."""
    kwargs: dict[str, Any] = {"name": name}
    if ttl_seconds is not None and ttl_seconds > 0:
        try:
            sig = inspect.signature(training_client.save_weights_for_sampler)
            if "ttl_seconds" in sig.parameters:
                kwargs["ttl_seconds"] = int(ttl_seconds)
        except (TypeError, ValueError):
            pass
    res = training_client.save_weights_for_sampler(**kwargs)
    return await await_tinker_future(res)


def is_retryable_tinker_error(exc: Exception) -> bool:
    """Heuristic check for transient rate-limit / throttling / network errors."""
    msg = str(exc).lower()
    retry_tokens = (
        "429",
        "rate limit",
        "ratelimit",
        "throttle",
        "too many requests",
        "timeout",
        "temporarily unavailable",
        "503",
        "502",
        "connection",
    )
    return any(tok in msg for tok in retry_tokens)


def call_with_backoff(
    fn: Callable[[], T],
    max_attempts: int = 8,
    base_delay_sec: float = 5.0,
    max_delay_sec: float = 120.0,
) -> T:
    """Execute a synchronous Tinker API call with exponential backoff and jitter."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            attempt += 1
            if attempt >= max_attempts or not is_retryable_tinker_error(exc):
                raise
            delay = min(max_delay_sec, base_delay_sec * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, 0.25 * delay)
            time.sleep(delay + jitter)


async def async_call_with_backoff(
    coro_fn: Callable[[], Awaitable[T]],
    max_attempts: int = 8,
    base_delay_sec: float = 5.0,
    max_delay_sec: float = 120.0,
) -> T:
    """Execute an async Tinker API call with non-blocking exponential backoff."""
    attempt = 0
    while True:
        try:
            return await coro_fn()
        except Exception as exc:
            attempt += 1
            if attempt >= max_attempts or not is_retryable_tinker_error(exc):
                raise
            delay = min(max_delay_sec, base_delay_sec * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, 0.25 * delay)
            await asyncio.sleep(delay + jitter)
