# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Tokenizer contract shared across pipeline ops and calibration.

Defines the minimal :class:`TokenizerLike` interface (a structural subset of a
Hugging Face tokenizer), the batch/output type aliases,
:func:`fallback_tokenizer` — a deterministic, dependency-free reference
implementation used when no tokenizer is configured and throughout the tests —
and :func:`load_hf_tokenizer`, the retrying HF loader shared by the tokenize
ops, supporting Transformers tokenizers and tokenizers v1.

Chat helpers select assistant messages, map generated ranges to token masks,
and isolate HF's compiled-template caches between threads.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Mapping,
    Protocol,
    Sequence,
    TypeAlias,
    Union,
    cast,
)

import numpy as np
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from zephon._internal.utils.thread_utils import suppress_library_threads
from zephon._internal.utils.torch_compat import _tensor_lock_ctx
from zephon.ops.config import LossScope

if TYPE_CHECKING:
    import tensorflow as tf
    import torch
    from transformers import BatchEncoding, PreTrainedTokenizerFast

TokenBatch: TypeAlias = Union[
    "np.ndarray",
    "torch.Tensor",
    "tf.Tensor",
    Sequence[int],
    Sequence[Sequence[int]],
]
TokenizerOutput: TypeAlias = Mapping[str, TokenBatch]


class TokenizerLike(Protocol):
    """Minimal interface used for tokenization."""

    name_or_path: str | None
    pad_token: int | str | None
    eos_token: int | str | None

    def __call__(
        self, texts: Sequence[str] | str, **kwargs: Any
    ) -> TokenizerOutput: ...


def encode_rendered_text(
    tokenizer: PreTrainedTokenizerFast,
    text: str,
    *,
    max_length: int | None = None,
    return_offsets_mapping: bool = False,
    add_special_tokens: bool = False,
    return_special_tokens_mask: bool = False,
) -> BatchEncoding:
    """Encode text, optionally letting the tokenizer postprocessor insert tokens.

    The optional special-token mask identifies tokens inserted by the tokenizer.
    Special tokens already present in the text count as input content.
    """
    kwargs: dict[str, Any] = {"add_special_tokens": add_special_tokens}
    if max_length is not None:
        kwargs.update(truncation=True, max_length=max_length)
    if return_offsets_mapping:
        kwargs["return_offsets_mapping"] = True
    if return_special_tokens_mask:
        kwargs["return_special_tokens_mask"] = True
    return tokenizer(text, **kwargs)


def thread_salted_template(template: str) -> str:
    """Return ``template`` plus a per-thread no-op salt expression.

    HF caches compiled chat templates process-wide by template text, and masked
    renders mutate AssistantTracker state on the cached object; the salt gives
    each thread its own template. An expression tag survives ``lstrip_blocks``
    untouched, and jinja's trailing-newline strip is replicated here, so the
    salted render is byte-identical.
    """
    for newline in ("\r\n", "\r", "\n"):
        if template.endswith(newline):
            template = template[: -len(newline)]
            break
    return template + f'{{{{ "zephon-render-slot-{threading.get_ident()}" and "" }}}}'


def selected_assistant_indices(
    messages: Sequence[Mapping[str, Any]], scope: LossScope
) -> set[int]:
    """Select raw assistant indices before rendering or truncation."""
    assistants = {
        i for i, message in enumerate(messages) if message.get("role") == "assistant"
    }
    if scope == "after_last_user":
        users = [
            i for i, message in enumerate(messages) if message.get("role") == "user"
        ]
        return {i for i in assistants if users and i > users[-1]}
    return assistants


def generation_mask(
    encoding: Any, spans: Sequence[tuple[int, int, int, int]], owners: set[int]
) -> np.ndarray:
    """Map selected generated ranges with HF's endpoint and early-break rules."""
    mask = np.zeros(len(encoding["input_ids"]), dtype=np.uint8)
    for owner, start, end, _ in spans:
        start_token = encoding.char_to_token(0, start)
        end_token = encoding.char_to_token(0, end - 1)
        if start_token is None:
            break
        if owner in owners:
            stop = end_token + 1 if end_token else len(mask)
            mask[start_token:stop] = 1
    return mask


def fallback_tokenizer() -> TokenizerLike:
    """Build a deterministic, dependency-free tokenizer.

    Reserves ``pad=0, bos=1, eos=2`` and hashes whitespace-split words to
    content ids, so it needs no model download. Used as the runtime fallback
    when no tokenizer is configured and as a stable stand-in in tests.
    """

    class _Tokenizer:
        name_or_path: str | None = "__fallback__"
        # Distinct ids so a bracketed sample reads naturally as
        # [bos=1, ..., eos=2] padded with pad=0.
        pad_token: int | str | None = 0
        pad_token_id: int | None = 0
        bos_token: int | str | None = 1
        bos_token_id: int | None = 1
        eos_token: int | str | None = 2
        eos_token_id: int | None = 2

        def __call__(
            self,
            texts: Sequence[str] | str,
            **kwargs: Any,
        ) -> TokenizerOutput:
            truncation = bool(kwargs.get("truncation", False))
            max_length = kwargs.get("max_length", None)
            padding = kwargs.get("padding", False)
            return_tensors = kwargs.get("return_tensors", None)

            max_len_int = int(max_length) if max_length is not None else None

            def encode_single(value: str) -> dict[str, list[int]]:
                # Offset content ids past the reserved range (pad=0, bos=1,
                # eos=2) so a hash collision can't masquerade as a special
                # token. PYTHONHASHSEED randomization across runs means
                # without the offset, content ids of 1 or 2 are possible and
                # tests like ``ids[0] != _BOS`` become flaky.
                tokens = [abs(hash(word)) % 10000 + 10 for word in value.split()]
                if truncation and max_len_int is not None:
                    tokens = tokens[:max_len_int]
                return {"input_ids": tokens, "attention_mask": [1] * len(tokens)}

            single_input = isinstance(texts, str)
            items = [texts] if single_input else list(texts)

            encoded = [encode_single(item) for item in items]
            input_ids: list[list[int]] = [item["input_ids"] for item in encoded]
            attention_masks: list[list[int]] = [
                item["attention_mask"] for item in encoded
            ]

            if padding:
                target = max(len(ids) for ids in input_ids) if input_ids else 0
                if padding == "max_length" and max_len_int is not None:
                    target = max_len_int

                pad_val = 0
                if isinstance(self.pad_token, int):
                    pad_val = self.pad_token
                elif self.pad_token is not None:
                    pad_val = 0

                def _pad(seq: list[int]) -> list[int]:
                    if len(seq) >= target:
                        return seq
                    return seq + [pad_val] * (target - len(seq))

                input_ids = [_pad(ids) for ids in input_ids]
                attention_masks = [_pad(mask) for mask in attention_masks]

            result: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_masks,
            }

            if single_input:
                result = {
                    "input_ids": input_ids[0] if input_ids else [],
                    "attention_mask": attention_masks[0] if attention_masks else [],
                }

            if return_tensors is None:
                return cast(TokenizerOutput, result)

            if return_tensors == "pt":
                try:  # pragma: no cover
                    import torch
                except Exception as exc:  # pragma: no cover
                    raise RuntimeError(
                        "return_tensors='pt' requested but torch is not available"
                    ) from exc
                with _tensor_lock_ctx():
                    return {key: torch.tensor(value) for key, value in result.items()}

            if return_tensors in ("np", "numpy"):
                try:  # pragma: no cover
                    import numpy as np
                except Exception as exc:  # pragma: no cover
                    raise RuntimeError(
                        "return_tensors='np' requested but numpy is not available"
                    ) from exc
                return {key: np.asarray(value) for key, value in result.items()}

            if return_tensors == "tf":
                try:  # pragma: no cover
                    import tensorflow as tf
                except Exception as exc:  # pragma: no cover
                    raise RuntimeError(
                        "return_tensors='tf' requested but tensorflow is not available"
                    ) from exc
                return {
                    key: tf.convert_to_tensor(value) for key, value in result.items()
                }

            raise ValueError(
                f"fallback tokenizer does not support return_tensors='{return_tensors}'"
            )

    return _Tokenizer()


# Transformers replaces its module with a lazy module during import. Concurrent
# cold imports can receive the original module without AutoTokenizer, even with
# the GIL enabled. Serialize imports, but keep tokenizer loading parallel below.
_IMPORT_LOCK = threading.Lock()


def load_hf_tokenizer(
    tokenizer_id: str | None,
    *,
    use_fast: bool | None = True,
    eos_token: str | None = None,
) -> TokenizerLike:
    """Load an HF tokenizer by id, with cloud resolution and retries.

    ``None`` / ``"__fallback__"`` return the dependency-free stub. Cloud URIs
    are resolved to a local cache path before loading. Transient load failures
    are retried with backoff; ``use_fast`` is dropped and the load retried once
    if the tokenizer class rejects the kwarg. ``eos_token`` is forwarded to
    ``from_pretrained``; HF derives ``eos_token_id`` from that string. Direct
    tokenizers v1 support is selected when Transformers cannot import, including
    when its dependency check rejects the installed tokenizers version.
    For tokenizer-only mirrors, restore any lost text splitting rules on
    Transformers 5 before returning the tokenizer.
    """
    # Before importing hf tokenizers we tell it we handle the parallelism and
    # not hf tokenizers. This avoids unforeseen effects when running multiple
    # op instances.
    suppress_library_threads()

    if tokenizer_id in (None, "__fallback__"):
        if eos_token is not None:
            raise ValueError(
                "eos_token cannot be applied to the fallback tokenizer; "
                "pass a real tokenizer_id"
            )
        return fallback_tokenizer()

    # Deferred: tokenizer_cloud pulls the io/storage stack into this otherwise light module.
    from zephon._internal.utils.tokenizer_cloud import resolve_tokenizer_id_with_retry

    factory: Callable[..., Any]
    uses_transformers = True
    with _IMPORT_LOCK:
        try:
            from transformers import AutoTokenizer

            factory = AutoTokenizer.from_pretrained
        except ImportError as exc:
            if not _tokenizers_v1_installed():
                raise
            from zephon._internal.utils.tokenizer_v1 import load_v1_tokenizer

            factory = load_v1_tokenizer
            uses_transformers = False
            logging.getLogger(__name__).warning(
                "Using the tokenizers v1 workaround because Transformers cannot import; "
                "saved tokenizer configuration replaces Transformers class defaults: %s",
                exc,
            )

    # Resolve before the HF retry — nesting would re-list the bucket on every
    # HF retry attempt.
    load_id = resolve_tokenizer_id_with_retry(tokenizer_id)

    @retry(
        wait=wait_random_exponential(multiplier=2, max=15),
        stop=stop_after_attempt(5),
        retry=retry_if_not_exception_type((TypeError, ValueError, ImportError)),
        reraise=True,
    )
    def _load_with_retry(model_id: str | None, **k: Any) -> Any:
        try:
            tokenizer = cast(Any, factory)(model_id, **k)
        except Exception as e:
            print(
                f"Error while instantiating tokenizer:\n\n{traceback.format_exc()}\n\n Will retry after some wait (unless this is the last iteration).",
                file=sys.stderr,
            )
            raise e
        return tokenizer

    kwargs: dict[str, Any] = {}
    if use_fast is not None:
        kwargs["use_fast"] = use_fast
    if eos_token is not None:
        kwargs["eos_token"] = eos_token
    try:
        tokenizer = _load_with_retry(load_id, **kwargs)
    except TypeError as exc:
        # Some tokenizers may not accept the `use_fast` kwarg; retry without
        # it so we surface the original failure instead of a signature
        # mismatch.
        if "use_fast" in kwargs and "use_fast" in str(exc):
            kwargs = dict(kwargs)
            kwargs.pop("use_fast", None)
            tokenizer = _load_with_retry(load_id, **kwargs)
        else:
            raise
    # Transformers 5 can return a fast backend even for use_fast=False.
    if uses_transformers and load_id is not None:
        _restore_mirror_splitting(tokenizer, Path(load_id), eos_token)
    return cast(TokenizerLike, tokenizer)


# Keep boundary cases separate. Llama and Phi-3 can agree on internal spaces
# but drop the first one, while OLMo and Phi-4 split domains and digit runs.
_PROBES = (
    "Hello, world.\n\nSee example.org: 12345 items  café\t中文!\n",
    " Hello",
    "  Hello",
    "Hello ",
    "e\u0301",
    "Ａ１２３",
    "a\u00a0b",
    "Hello\r\n\r\nworld",
)


def _probe_ids(backend: Any) -> dict[str, list[int]]:
    """Probe before the tokenizer is shared, then restore its runtime settings."""
    padding, truncation = backend.padding, backend.truncation
    dropout = getattr(backend.model, "dropout", None)
    try:
        if padding:
            backend.no_padding()
        if truncation:
            backend.no_truncation()
        if dropout:
            backend.model.dropout = None
        ids = {}
        for text in _PROBES:
            try:
                ids[text] = backend.encode(text, add_special_tokens=False).ids
            except Exception as exc:
                # Closed vocabularies can reject the sample itself. Compare
                # which inputs were accepted as well as the IDs they produced.
                message = str(exc)
                if "Missing [UNK] token" in message or "`unk_id` is missing" in message:
                    continue
                raise
        return ids
    finally:
        if dropout:
            backend.model.dropout = dropout
        if truncation:
            backend.enable_truncation(**truncation)
        if padding:
            backend.enable_padding(**padding)


def _saved_probe_ids(
    saved: Any, backend: Any, eos_token: str | None
) -> dict[str, list[int]]:
    """Apply the same EOS override to the reference, including its matching rules."""
    if eos_token is None:
        return _probe_ids(saved)
    eos_id = backend.token_to_id(eos_token)
    added = backend.get_added_tokens_decoder().get(eos_id)
    if added is None:
        return _probe_ids(saved)
    saved.add_tokens([added])
    # Transformers may have registered class defaults before the EOS token.
    saved_id = saved.token_to_id(eos_token)
    return {
        text: [eos_id if i == saved_id else i for i in row]
        for text, row in _probe_ids(saved).items()
    }


_NORMALIZATION_OPTIONS = (
    "do_lower_case",
    "do_lowercase",
    "do_lowercase_and_remove_accent",
    "strip_accents",
    "keep_accents",
    "tokenize_chinese_chars",
    "clean_text",
    "do_clean_text",
    "remove_space",
    "normalize",
    "normalize_text",
)


def _restore_mirror_splitting(
    tokenizer: Any, folder: Path, eos_token: str | None
) -> None:
    """Restore text splitting lost when Transformers 5 rebuilds a fast tokenizer."""
    path = folder / "tokenizer.json"
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        backend is None
        or not path.is_file()
        or int(version("transformers").split(".")[0]) < 5
    ):
        return
    model_config = folder / "config.json"
    if model_config.is_file():
        model = json.loads(model_config.read_bytes())
        model_type = model.get("model_type") if isinstance(model, dict) else None
        if isinstance(model_type, str) and model_type.strip():
            return

    from tokenizers import Tokenizer

    saved = Tokenizer.from_file(str(path))
    expected = _saved_probe_ids(saved, backend, eos_token)
    if _probe_ids(backend) == expected:
        return

    # An explicit override can legitimately change IDs. Don't guess which file wins.
    config = folder / "tokenizer_config.json"
    settings = json.loads(config.read_bytes()) if config.is_file() else {}
    # Only a top-level ByteLevel exposes this setting to Transformers.
    prefix = getattr(saved.pre_tokenizer, "add_prefix_space", None)
    requested = settings.get("add_prefix_space")
    if prefix is not None and requested is not None and requested != prefix:
        raise ValueError(
            f"{config} and {path} disagree on add_prefix_space. "
            "Align the two settings or pass the intended tokenizer explicitly."
        )

    # Llama and Phi-3 can lose their normalizer entirely. Never replace an
    # active one or undo an explicit choice such as BERT's do_lower_case=False.
    overrides = [key for key in _NORMALIZATION_OPTIONS if settings.get(key) is not None]
    if backend.normalizer is None and saved.normalizer is not None and not overrides:
        backend.normalizer = saved.normalizer
        # tokenizers 0.22 caches matches under the old normalizer.
        backend.add_tokens(list(backend.get_added_tokens_decoder().values()))
    backend.pre_tokenizer = saved.pre_tokenizer
    if _probe_ids(backend) != expected:
        hint = f"Check {', '.join(overrides)} in {config}. " if overrides else ""
        raise ValueError(
            f"{type(tokenizer).__name__} still disagrees with {path}. {hint}"
            "Include the model's config.json or pass the intended tokenizer explicitly."
        )
    logging.getLogger(__name__).warning(
        "%s loaded from %s tokenized text differently. Restored text splitting "
        "from tokenizer.json.",
        type(tokenizer).__name__,
        folder,
    )


def _tokenizers_v1_installed() -> bool:
    try:
        return int(version("tokenizers").split(".")[0]) >= 1
    except PackageNotFoundError:
        return False


__all__ = [
    "TokenBatch",
    "TokenizerLike",
    "TokenizerOutput",
    "fallback_tokenizer",
    "load_hf_tokenizer",
]
