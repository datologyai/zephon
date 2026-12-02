# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Canonical data model shared across the core data-loading pipeline."""

import warnings
from collections import Counter
from collections.abc import Sized
from dataclasses import dataclass, field, replace
from numbers import Integral
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Literal,
    Mapping,
    Protocol,
    Sequence,
    TypeAlias,
    cast,
)

from zephon._internal.utils.length_extraction import (
    TOKEN_FIELD_CANDIDATES as _TOKEN_FIELD_CANDIDATES,
)
from zephon._internal.utils.length_extraction import (
    detect_length_field as _detect_length_field,
)
from zephon._internal.utils.tensor_utils import (
    count_valid_tokens as _count_valid_tokens,
)
from zephon._internal.utils.tensor_utils import (
    flatten_sequences as _flatten_sequences,
)
from zephon._internal.utils.tensor_utils import (
    labels_to_loss_mask as _labels_to_loss_mask,
)
from zephon._internal.utils.tensor_utils import (
    mask_eos_labels as _mask_eos_labels,
)
from zephon._internal.utils.tensor_utils import (
    mask_padding_labels as _mask_padding_labels,
)
from zephon._internal.utils.tensor_utils import (
    mask_segment_start_labels as _mask_segment_start_labels,
)
from zephon._internal.utils.tensor_utils import (
    mask_unsupervised_labels as _mask_unsupervised_labels,
)
from zephon._internal.utils.tensor_utils import (
    padding_lengths_to_mask as _padding_lengths_to_mask,
)
from zephon._internal.utils.tensor_utils import (
    positions_from_segment_lengths as _positions_from_segment_lengths,
)
from zephon._internal.utils.tensor_utils import (
    positions_to_cu_seqlens as _positions_to_cu_seqlens,
)
from zephon._internal.utils.tensor_utils import (
    positions_to_document_ids as _positions_to_document_ids,
)
from zephon._internal.utils.tensor_utils import (
    resolve_dtype as _resolve_dtype,
)
from zephon._internal.utils.tensor_utils import (
    sequence_positions as _sequence_positions,
)
from zephon._internal.utils.tensor_utils import (
    slice_last_dim as _slice_last_dim,
)
from zephon._internal.utils.tensor_utils import (
    stack_sequences as _stack_sequences,
)

if TYPE_CHECKING:  # Precise typing when numpy/torch available to the type checker.
    import numpy as np
    from numpy.typing import NDArray
    from torch import Tensor

    _NumpyNumber: TypeAlias = np.number[Any]
    _NumpyTemporal: TypeAlias = np.datetime64 | np.timedelta64
    SamplePayloadArray: TypeAlias = NDArray[Any] | Tensor
else:  # Runtime fallback keeps optional dependencies optional.
    SamplePayloadArray = Any  # type: ignore[assignment]
    _NumpyNumber = Any  # type: ignore[assignment]
    _NumpyTemporal = Any  # type: ignore[assignment]


class FieldCollator(Protocol):
    """Assemble a named field that ordinary token stacking cannot handle.

    For example, image tensors need concatenation along their media axis, while
    model-specific multi-axis positions need their own padding and axis order.
    """

    def __call__(self, values: Sequence[Any], /, *, length: int, shifted: bool) -> Any:
        """Collate a field's values from the documents in one batch.

        ``length`` is the token length before next-token shifting. ``shifted``
        indicates whether token inputs/labels were shifted, so the callback can
        align its own fields. Its output is not cast, sliced or flattened again.
        """
        ...


DatasetId = int
ShardId = int
LocalSampleId = int
SampleId = tuple[DatasetId, ShardId, LocalSampleId]
LaneId = int
ChunkId = int
ChunkOffset = int
ComponentId = int
LineageIndex = int
LineagePath = tuple[LineageIndex, ...]
# Cursor order: chunk_id -> chunk_offset -> lineage path -> original sample id.
# ``sample_id`` comes last so it only breaks ties when both physical position
# and lineage are identical (for example across shards) while remaining useful
# for debugging.
SampleCursorKey = tuple[ChunkId, ChunkOffset, LineagePath, SampleId]


def _normalize_lineage(path: Iterable[int] | LineagePath) -> LineagePath:
    """Return an immutable lineage path tuple with input validation."""
    try:
        normalized = tuple(int(v) for v in path)  # type: ignore[arg-type]
    except TypeError as exc:  # noqa: BLE001
        raise TypeError("lineage paths must be iterable sequences of ints") from exc
    return normalized


@dataclass(frozen=True, slots=True)
class SampleCursor:
    """Stable ordering key that survives fan-out across the pipeline."""

    chunk_id: ChunkId
    chunk_offset: ChunkOffset
    sample_id: SampleId
    lineage: LineagePath = field(default_factory=tuple)

    @staticmethod
    def from_key(key: SampleCursorKey) -> "SampleCursor":
        chunk_id, chunk_offset, lineage, sample_id = key
        sid = cast(SampleId, tuple(int(x) for x in sample_id))
        return SampleCursor(
            int(chunk_id), int(chunk_offset), sid, _normalize_lineage(lineage)
        )

    def child(self, index: LineageIndex) -> "SampleCursor":
        """Return the cursor for the ``index``-th child of this element."""
        if index < 0:
            raise ValueError("lineage index must be non-negative")
        return SampleCursor(
            self.chunk_id,
            self.chunk_offset,
            self.sample_id,
            self.lineage + (int(index),),
        )

    def as_key(self) -> SampleCursorKey:
        """Return the canonical tuple key used in checkpoints and comparisons."""
        return (
            int(self.chunk_id),
            int(self.chunk_offset),
            self.lineage,
            self.sample_id,
        )

    @property
    def base_offset(self) -> tuple[int, int]:
        """Return ``(chunk_id, chunk_offset)`` for eviction/base-offset accounting."""
        return (self.chunk_id, self.chunk_offset)

    def _cmp_key(self) -> tuple[int, int, LineagePath, SampleId]:
        return (
            self.chunk_id,
            self.chunk_offset,
            self.lineage,
            self.sample_id,
        )

    def __lt__(self, other: "SampleCursor") -> bool:
        if not isinstance(other, SampleCursor):  # pyright: ignore[reportUnnecessaryIsInstance]
            return NotImplemented
        return self._cmp_key() < other._cmp_key()

    def __le__(self, other: "SampleCursor") -> bool:
        if not isinstance(other, SampleCursor):  # pyright: ignore[reportUnnecessaryIsInstance]
            return NotImplemented
        return self._cmp_key() <= other._cmp_key()

    def __gt__(self, other: "SampleCursor") -> bool:
        if not isinstance(other, SampleCursor):  # pyright: ignore[reportUnnecessaryIsInstance]
            return NotImplemented
        return self._cmp_key() > other._cmp_key()

    def __ge__(self, other: "SampleCursor") -> bool:
        if not isinstance(other, SampleCursor):  # pyright: ignore[reportUnnecessaryIsInstance]
            return NotImplemented
        return self._cmp_key() >= other._cmp_key()


@dataclass(frozen=True, slots=True)
class ContributorRef:
    """Reference to a contributing child derived from a base sample.

    ``cursor`` pinpoints the base offset and lineage; ``is_last_child=True``
    denotes the sole contributor (or tombstone) that closes that base offset for
    eviction purposes.
    """

    cursor: SampleCursor
    is_last_child: bool = True


# ``SampleMeta.tags`` key ``batch()`` sets on a record it padded for
# ``tokenize(padding=True)``: ``{"field": str | None, "padding_length": int,
# "left": bool}``. ``field`` is the padded token field, or ``None`` when the
# payload is itself the token row.
_BATCH_PADDING_TAG = "_batch_padding"


@dataclass(frozen=True, slots=True)
class SampleMeta:
    """Lightweight metadata that uniquely identifies a sample in a shard.

    ``lineage`` tracks the deterministic position of this record after any fan-out.
    Operators that split inputs must call :meth:`child` in the order elements are
    emitted so downstream consumers observe an ordering identical to the
    single-threaded execution semantics enforced by the runner.

    Contributor and tombstone flags are stored inside ``tags`` under
    ``"_contributors"`` and ``"_tombstone"`` because in simple pipelines
    (notify_monotone path) that increases the IPC overhead since the
    public schema grows.

    Component Contribution Tracking
    -------------------------------
    Samples track which mixture components they contain via two fields:

    ``component_sample_counts``: Maps component_id -> number of original samples
    from that component. For a regular sample this is ``{cid: 1}``. For a packed
    sample combining 3 from component 0 and 2 from component 1: ``{0: 3, 1: 2}``.

    ``component_token_counts``: Maps component_id -> token count from that component.
    None until packing occurs after tokenization. When packing tokenized samples,
    captures tokens per component, e.g., ``{0: 300, 1: 200}``.

    This design supports ensure_mixture tracking per-component contributions:

    - ``weight="samples"``: use ``component_sample_counts`` directly
    - ``weight="tokens"``: use ``component_token_counts`` if set, else distribute
      total token count proportionally by ``component_sample_counts``

    The separation allows packing before or after tokenization:

    - Pack before tokenize: only sample counts known at pack time
    - Pack after tokenize: both sample and token counts computed at pack time
    """

    sample_id: SampleId
    lane_id: LaneId
    chunk_id: ChunkId
    chunk_offset: ChunkOffset = 0
    component_sample_counts: dict[int, int] = field(default_factory=lambda: {0: 1})
    component_token_counts: dict[int, int] | None = None
    lineage: LineagePath = field(default_factory=tuple)
    tags: dict[str, Any] = field(default_factory=dict)

    def with_lineage(self, path: Iterable[int] | LineagePath) -> "SampleMeta":
        """Return a new ``SampleMeta`` where the lineage is replaced by ``path``."""
        normalized = _normalize_lineage(path)
        if normalized is self.lineage:
            return self
        return replace(
            self,
            lineage=normalized,
        )

    def child(self, index: LineageIndex) -> "SampleMeta":
        """Return metadata for the ``index``-th child emitted from this sample."""
        return replace(
            self,
            lineage=self.lineage + (int(index),),
        )

    @property
    def cursor(self) -> SampleCursor:
        """Return a ``SampleCursor`` ordering key for this metadata."""
        return SampleCursor(
            self.chunk_id, self.chunk_offset, self.sample_id, self.lineage
        )

    def as_cursor_key(self) -> SampleCursorKey:
        """Convenience helper returning the tuple form used for persistence."""
        return self.cursor.as_key()

    def contribution_refs(self) -> tuple[ContributorRef, ...]:
        """Return contributor references used for eviction/progress.

        Operators that don't set ``contributors`` (1:1 outputs) are treated as emitting
        a single contributor with ``is_last_child=True`` using their own cursor.
        """
        if self.contributors:
            return self.contributors
        return (ContributorRef(self.cursor, True),)

    def contribution_cursors(self) -> tuple[SampleCursor, ...]:
        """Return the cursors for all contributors."""
        return tuple(ref.cursor for ref in self.contribution_refs())

    @property
    def contributors(self) -> tuple[ContributorRef, ...]:
        val = self.tags.get("_contributors")
        if val is None:
            return ()
        if isinstance(val, tuple):
            return val
        return tuple(val)

    @property
    def tombstone(self) -> bool:
        return bool(self.tags.get("_tombstone", False))

    @property
    def is_sentinel(self) -> bool:
        """True for tombstones, flush sentinels, and end-of-data (EOD) sentinels."""
        return bool(
            self.tags.get("_tombstone")
            or self.tags.get("_flush_sentinel")
            or "_source_exhausted" in self.tags
        )

    @property
    def is_flush_sentinel(self) -> bool:
        """True if this record is a flush sentinel (triggers accumulator flush)."""
        return bool(self.tags.get("_flush_sentinel", False))

    @property
    def padding_length(self) -> int | None:
        """Trailing pad-token count of a flat ``pack_flat`` record, else ``None``."""
        packing = self.tags.get("_packing_metadata")
        if not packing:
            return None
        return packing.get("padding_length")

    def with_contributors(self, value: Iterable[ContributorRef] | None) -> "SampleMeta":
        """Return a new ``SampleMeta`` with contributors set/cleared in tags."""
        tags = dict(self.tags)
        if value:
            tags["_contributors"] = tuple(value)
        else:
            tags.pop("_contributors", None)
        return replace(self, tags=tags)

    def with_tombstone(self, value: bool = True) -> "SampleMeta":
        """Return a new ``SampleMeta`` with tombstone marker set/cleared in tags."""
        tags = dict(self.tags)
        if value:
            tags["_tombstone"] = True
        else:
            tags.pop("_tombstone", None)
        return replace(self, tags=tags)


def _token_padding(meta: SampleMeta, tokens_field: str | None) -> tuple[int, int]:
    """Return the (left, right) pad counts of a record's token row.

    Right padding includes a flat ``pack_flat`` record's ``padding_length``.
    Padding ``batch()`` added for ``tokenize(padding=True)`` counts only when
    it went into ``tokens_field`` (``None`` for a payload that is itself the
    token row), so another field read as tokens is not masked.
    """
    right = meta.padding_length or 0
    padded = meta.tags.get(_BATCH_PADDING_TAG)
    if not padded or padded["field"] != tokens_field:
        return 0, right
    if padded["left"]:
        return padded["padding_length"], right
    return 0, right + padded["padding_length"]


@dataclass(slots=True)
class SampleRecord:
    """Sample payload bundled with its metadata for transport through stages."""

    meta: SampleMeta
    payload: "SamplePayload"


def _rename_and_exclude_fields(
    result: dict[str, Any],
    rename_fields: Mapping[str, str] | None,
    exclude_fields: Sequence[str],
    *,
    allow_missing_sources: bool = False,
) -> dict[str, Any]:
    """Rename emitted fields, rejecting collisions before applying exclusions."""
    if rename_fields:
        missing = [key for key in rename_fields if key not in result]
        if missing and not allow_missing_sources:
            raise ValueError(
                f"rename_fields source keys not in output: {missing}; "
                + f"emitted keys: {list(result)}"
            )
        # Count final names of emitted fields, so swaps are allowed and missing
        # sources cannot introduce collisions in an empty batch.
        target_counts = Counter(rename_fields.get(key, key) for key in result)
        collisions = sorted(key for key, count in target_counts.items() if count > 1)
        if collisions:
            raise ValueError(f"rename_fields target keys collide: {collisions}")
        result = {rename_fields.get(key, key): value for key, value in result.items()}

    for field_name in exclude_fields:
        result.pop(field_name, None)
    return result


@dataclass(slots=True)
class SampleBatch:
    """A batch of SampleRecord."""

    records: tuple[SampleRecord, ...]

    # Eagerly computed (hot path) — direct slot access, zero cost after init.
    lane_ids: tuple[LaneId, ...] = field(init=False, repr=False, compare=False)
    chunk_ids: tuple[ChunkId, ...] = field(init=False, repr=False, compare=False)

    # Lazily computed (cold path) — only built on first access.
    _ids: "tuple[SampleId, ...] | None" = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )
    _lineage_paths: "tuple[LineagePath, ...] | None" = field(
        init=False,
        repr=False,
        compare=False,
        default=None,
    )

    def __post_init__(self) -> None:
        self.lane_ids = tuple(r.meta.lane_id for r in self.records)
        self.chunk_ids = tuple(r.meta.chunk_id for r in self.records)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def ids(self) -> tuple[SampleId, ...]:
        if self._ids is None:
            self._ids = tuple(r.meta.sample_id for r in self.records)
        return self._ids

    @property
    def lineage_paths(self) -> tuple[LineagePath, ...]:
        if self._lineage_paths is None:
            self._lineage_paths = tuple(r.meta.lineage for r in self.records)
        return self._lineage_paths

    def _extract_from_dicts(
        self,
        values: list[Any],
        tokens_field: str,
        extra_fields: Sequence[str],
    ) -> tuple[list[Any], list[str], dict[str, list[Any]], list[Any] | None]:
        """Extract tokens, texts, extra fields, and loss masks from dict payloads."""
        payloads: list[SamplePayloadDict] = []
        texts: list[str] = []
        for payload in values:
            if not isinstance(payload, dict):
                raise TypeError(f"Expected dict payload, got: {type(payload).__name__}")
            payloads.append(payload)
            texts.append(str(payload.get("text", "")))

        # Resolve tokens_field if "auto"
        resolved_tokens_field = tokens_field
        if tokens_field == "auto":
            resolved_tokens_field = _detect_length_field(payloads[0])
            if resolved_tokens_field is None:
                raise ValueError(
                    f"Cannot auto-detect tokens field. Payload keys: "
                    + f"{list(payloads[0].keys())}. Expected one of: "
                    + f"{', '.join(_TOKEN_FIELD_CANDIDATES)}"
                )

        # Validate tokens_field exists in all payloads
        for i, payload in enumerate(payloads):
            if resolved_tokens_field not in payload:
                raise ValueError(
                    f"Field '{resolved_tokens_field}' not found in payload at index {i}"
                )

        # Extract tokens
        token_lists = [payload[resolved_tokens_field] for payload in payloads]

        # Handle extra fields
        extra_data: dict[str, list[Any]] = {}
        for field_name in extra_fields:
            # Check field exists in all payloads
            for i, payload in enumerate(payloads):
                if field_name not in payload:
                    raise ValueError(
                        f"Extra field '{field_name}' not found in payload at index {i}"
                    )
            extra_data[field_name] = [payload[field_name] for payload in payloads]

        # Auto-surface the packing 'positions' field (document boundaries from
        # pack_flat) so callers don't have to thread it through extra_fields.
        if "positions" in payloads[0] and "positions" not in extra_data:
            for i, payload in enumerate(payloads):
                if "positions" not in payload:
                    raise ValueError(
                        f"'positions' present in some payloads but missing at index {i}"
                    )
            extra_data["positions"] = [payload["positions"] for payload in payloads]

        loss_mask_lists: list[Any] | None = None
        if "loss_mask" in payloads[0]:
            for i, payload in enumerate(payloads):
                if "loss_mask" not in payload:
                    raise ValueError(
                        f"'loss_mask' present in some payloads but missing at index {i}"
                    )
                mask_val = payload["loss_mask"]
                tokens_val = token_lists[i]
                if not isinstance(mask_val, Sized) or not isinstance(tokens_val, Sized):
                    raise ValueError(
                        f"'loss_mask' and '{resolved_tokens_field}' must be "
                        + f"sequences at index {i}"
                    )
                if len(mask_val) != len(tokens_val):
                    raise ValueError(
                        f"'loss_mask' length {len(mask_val)} does not match "
                        + f"'{resolved_tokens_field}' length {len(tokens_val)} "
                        + f"at index {i}"
                    )
            loss_mask_lists = [payload["loss_mask"] for payload in payloads]

        return token_lists, texts, extra_data, loss_mask_lists

    def _extract_from_arrays(
        self,
        items: list[SampleRecord],
    ) -> tuple[list[Any], list[str], dict[str, list[Any]], list[Any] | None]:
        """Extract tokens from array payloads (numpy/torch tensors)."""
        payloads = [r.payload for r in items]

        # Validate all payloads are array-like (have shape attr) not strings/bytes
        for i, p in enumerate(payloads):
            if isinstance(p, dict):
                raise TypeError(
                    "SampleBatch.to_training: mixed payload types at index "
                    f"{i} (expected all arrays, got dict)"
                )
            if not hasattr(p, "shape"):
                raise TypeError(
                    "SampleBatch.to_training expects dict or array-like "
                    "(numpy/torch) payloads"
                )

        return payloads, [""] * len(items), {}, None

    def to_training(
        self,
        *,
        tokens_field: str = "auto",
        return_labels: bool = False,
        dtype: Any = "auto",
        extra_fields: Sequence[str] = (),
        ignore_index: int = -100,
        rename_fields: Mapping[str, str] | None = None,
        flatten: bool = False,
        exclude_fields: Sequence[str] = (),
        return_num_valid_tokens: bool = False,
        return_loss_mask: bool = False,
        return_cu_seqlens: bool = False,
        return_document_ids: bool = False,
        return_padding_mask: bool = False,
        eos_mask_loss: bool = False,
        eos_token_id: int | None = None,
        position_mode: Literal["preserve", "sequence"] = "preserve",
        pad_to_length: int | None = None,
        pad_token_id: int | None = None,
        mask_segment_starts: bool = False,
        field_collators: Mapping[str, FieldCollator] | None = None,
    ) -> dict[str, Any]:
        """Convert batch to training-ready format with optional LM label generation.

        Supports individual token sequences, ``pack_flat`` output, and
        ``pack_sequences`` output merged by a ``pack_payloads`` callback. That
        callback must return a dictionary containing one concatenated token
        sequence per pack. To request document-boundary outputs or boundary loss
        masking, also supply scalar ``positions`` starting at zero in each
        subdocument.

        A ``"loss_mask"`` payload field (a per-token supervised-vs-not mask,
        e.g. from chat-template tokenization) is recognized automatically, like
        ``"positions"``. With ``return_labels=True`` it is consumed: labels
        whose mask entry (shifted into label alignment, ``mask[:, 1:]``) is 0
        are set to ``ignore_index``. Set ``return_loss_mask=True`` to emit the
        final label-aligned mask, derived as ``labels != ignore_index`` after
        supervision, padding, and optional EOS masking. Listing ``"loss_mask"`` in
        ``extra_fields`` together with ``return_labels`` is an error: extra
        fields are sliced input-aligned (``[:, :-1]``), the wrong alignment for
        a label mask. Without ``return_labels`` it is surfaced stacked and
        unshifted, like any data field.

        Args:
            tokens_field: Field name containing token IDs. "auto" detects
                common names (input_ids, tokens, token_ids, ids), in that order.
                An explicit field takes precedence. Independent of EOS masking;
                output uses "input_ids" before rename_fields.
            return_labels: If True, generates next-token prediction labels by
                shifting tokens. input_ids becomes tokens[:, :-1] and labels
                becomes tokens[:, 1:]. Extra fields are sliced like input_ids
                (drop the last token), so they stay aligned with it.
            dtype: Tensor dtype for stacking. Use "auto" to detect (prefers
                torch.long if available, else np.int64, else returns lists).
                Use None to explicitly return lists instead of tensors. This
                preserves scalar types in input sequences and padding tails;
                NumPy scalars are not recursively converted to Python scalars.
                A requested loss mask always uses float32 (Python floats for
                lists), independently of this dtype. Requested cumulative
                sequence lengths and per-row maxima use int32 (Python ints for
                lists). With flatten=True, the maximum is always a Python int.
            extra_fields: Additional fields to include and stack (e.g.,
                ["attention_mask"]). When return_labels=True they are sliced like
                input_ids (drop the last token) to stay aligned with it. A
                ``"positions"`` field (emitted by ``pack_flat``) is surfaced
                automatically and need not be listed here. Extra fields cannot
                overwrite generated output fields, such as input_ids or labels.
            pad_to_length: Optional fixed token length before next-token shifting.
                Right-pad shorter documents to this length; reject longer ones.
                This supports unequal-length documents that were not already
                padded by pack_flat. With return_labels=True, input_ids and
                labels each have pad_to_length - 1 tokens.
                Tokens use pad_token_id, ordinary token-aligned extra fields and
                supervision use zero, and positions start a separate padding
                segment. Padding and loss masks account for both existing padding
                and padding added here. With None, add no padding:
                tensor/array output requires stackable lengths, while dtype=None
                returns lists that may have different lengths.
                Already padded pack_flat output is supported: an equal target
                adds nothing, a larger target extends its padding, and a smaller
                target raises even if it would only remove existing padding.
            pad_token_id: Nonnegative padding token ID required with pad_to_length.
                May equal EOS: padding is identified by length, never token ID.
            mask_segment_starts: Exclude the prediction from the last token of
                one packed subdocument to the first token of the next. For
                tokens [a1, a2, b1, b2] with positions [0, 1, 0, 1], generated
                labels [a2, b1, b2] become [a2, ignore_index, b2]. This is useful
                when unrelated documents should not contribute boundary targets.
                Defaults to False, leaving those predictions supervised unless
                another mask excludes them. Requires return_labels=True and
                scalar payload positions that start at zero in each subdocument.
                The first token in each packed input has no preceding target.
                Existing supervision/padding masks still apply. This option does
                not change attention or model positions.
                Unlike eos_mask_loss, it also works without EOS and does not mask
                predictions after BOS when BOS and EOS share an ID. When both
                options are enabled, their loss exclusions are combined.
            field_collators: Optional field-name to callable mapping. Each callable
                receives ordered values and keyword-only length and shifted, once
                per batch. Values are the original unpadded field values;
                length is the token length before next-token shifting: either
                pad_to_length or the common token length when padding is omitted.
                shifted is return_labels. Without pad_to_length, all documents
                must have equal token lengths when using callbacks.
                Its result is emitted under that field's
                name without dtype conversion, token slicing or flattening.
                rename_fields/exclude_fields still apply. Fields are included
                automatically and must exist in every payload. Callbacks own
                media concatenation or model-position padding/slicing/stacking;
                they must be deterministic, stateless and must not mutate inputs.
                Generated/reserved fields cannot be overridden. Empty batches
                call each callback with empty values and length=pad_to_length or
                zero. Callbacks must return their empty result or raise a clear
                ValueError when they do not support empty batches.
            ignore_index: Loss-ignore sentinel (default ``-100``). With
                ``return_labels``, each record's pad labels are set to this
                value: trailing ones from ``meta.padding_length``, and those
                ``batch()`` added to ``tokens_field`` for
                ``tokenize(padding=True)`` on either side. With n leading pads
                the first n labels are masked, which includes the first real
                token, as nothing real precedes it.
            rename_fields: Optional ``{emitted_key: new_key}`` mapping applied to
                the output dict before exclusion (e.g. ``{"input_ids":
                "input"}``). Source keys must be present in the output, except
                for empty batches, where missing sources are ignored. All
                emitted fields are renamed, including for empty batches, and
                their final names must be unique. Swaps are allowed.
            flatten: Flatten stacked scalar token fields from ``[B, S]`` to
                ``[B * S]`` after per-sequence shifting and masking. The ids/texts
                fields remain per-record lists.
            exclude_fields: Output names to omit after renaming, e.g.
                ``("ids", "texts")``. Absent names are ignored.
            return_num_valid_tokens: Include a Python int counting labels unequal
                to ignore_index after masking (zero for empty batches). Requires
                return_labels=True.
            return_loss_mask: Include a label-aligned "loss_mask" with 1.0 for
                non-ignored labels and 0.0 otherwise. Requires return_labels=True.
                Uses float32 for tensors/arrays, Python floats for lists, and
                an empty list for empty batches. Follows flatten, rename_fields,
                and exclude_fields like other sequence fields.
            return_padding_mask: Include a boolean input-aligned "padding_mask",
                True only for trailing padding described by each record's
                ``meta.padding_length``, padding ``batch()`` added to
                ``tokens_field`` for ``tokenize(padding=True)`` (leading or
                trailing), plus padding added by pad_to_length (missing
                metadata means no pre-existing padding).
                Uses bool tensors/arrays or Python bools for lists. With labels,
                drops the last token like input_ids; then follows flatten,
                rename_fields, and exclude_fields. Independent of loss_mask:
                real unsupervised tokens are not padding. Requires 2-D scalar
                token rows for tensor/array output. Empty batches return [].
                Does not infer padding from token IDs or ignore_index.
            return_cu_seqlens: Include "cu_seqlens" and "max_seqlen" derived
                from zeros in input-aligned "positions". Requires a positions
                sequence matching the tokens in every payload, starting at zero
                in every nonempty input row. With flatten=False, boundaries
                have shape [B, K], where K is the largest boundary count in the
                batch, padded with each row's input length. Maxima have shape [B].
                With flatten=True, boundaries are one compact cumulative sequence
                across the batch, ending at the total input length, and the
                maximum is a Python int. Boundaries and per-row maxima use int32
                for tensors/arrays, Python ints for lists. Empty batches return
                []/[] for boundaries/maxima, or [0]/0 when flattened. Renaming
                and exclusion apply normally. Padding segments are preserved;
                this metadata does not itself enable attention masking or
                change labels. Always uses the payload positions, independently
                of position_mode. Works with or without return_labels.
            return_document_ids: Include "document_ids", an input-aligned
                per-token subdocument membership map of shape [batch, sequence].
                For positions [0, 1, 2, 0, 1], this emits IDs [1, 1, 1, 2, 2].
                Positive IDs start at one in each packed document; zero marks
                padding from metadata or pad_to_length, never inferred from token
                IDs or supervision. Requires scalar payload "positions" that
                reset to zero at subdocument starts. position_mode does not
                affect document IDs. With flatten,
                returns [tokens] with positive IDs unique across the batch.
                Uses int64 for torch/numpy and Python ints for lists. Empty
                batches return []. Follows shifting, renaming and exclusion.
                Unlike "ids", which contains record identities, there is one
                entry per token.
            eos_mask_loss: If True, set labels to ignore_index wherever the
                corresponding input token equals eos_token_id. Requires
                return_labels=True and a known EOS ID (see eos_token_id). For packed
                ``[BOS, A, EOS, BOS, B, EOS]``, this masks the EOS -> BOS
                prediction, not the A -> EOS or B -> EOS predictions. Requested
                loss masks and valid-token counts reflect this masking, together
                with padding and supervision masks.

                Defaults to False to preserve existing label generation. For
                documents bracketed with BOS and EOS, this keeps EOS -> BOS
                transitions supervised. Enable it when the training recipe
                excludes predictions made from EOS tokens.

                CAREFUL: matching is by token ID, not document boundaries. If
                BOS and EOS share an ID, this also masks predictions after BOS,
                including the first content token.
            eos_token_id: Nonnegative EOS ID, required when eos_mask_loss=True.
                Supplying an ID alone does not enable masking and warns when
                eos_mask_loss=False.
                Automatic EOS propagation is in progress; for now, account for
                Zephon EOS overrides and tokenizer defaults when choosing the ID.
            position_mode: How to emit model positions. "preserve" (default)
                forwards payload positions, sliced like input_ids, and omits
                them when absent. With pack_flat(emit_positions=True), these
                restart at zero for each packed segment: two three-token
                documents have positions ``[0, 1, 2, 0, 1, 2]``. Preserving them
                keeps the packer's document structure and existing caller
                behavior, and is a natural default for independent packed
                examples. It does not itself prevent attention across documents.

                "sequence" generates ``[0, 1, ..., S-1]`` in every input row,
                including when payload positions are absent. The same example
                becomes ``[0, 1, 2, 3, 4, 5]``. Use it for recipes that number a
                packed row continuously. Numbering restarts per row even with
                flatten=True. Generated positions use the input dtype/device;
                empty batches return an empty list.

                For reference, TorchTitan's packed-text loaders preserve
                segment-reset positions by default, whereas Megatron gives the
                user control via --reset-position-ids and defaults to continuous
                positions.

                Resetting is not required for standard RoPE correctness: with
                fixed rotary frequencies and isolated documents, a common
                position offset cancels from within-document attention scores.
                These choices can change training with cross-document attention
                or absolute position embeddings. They never change loss masking.
                Requested cu_seqlens/max_seqlen still use the original payload
                positions, so document boundaries survive continuous numbering;
                those original positions are still required for this metadata.

        Returns:
            Dictionary with:
            - "ids": List of sample IDs (always list, not stacked)
            - "texts": List of text strings (always list, not stacked)
            - "input_ids": Stacked token tensor (shifted if return_labels=True)
            - "labels": Shifted labels tensor (only if return_labels=True), with
              each record's trailing pad labels and loss-masked positions set to
              ignore_index
            - "positions": Payload positions sliced to match input_ids, or
              generated per-row positions when position_mode="sequence"
            - Any extra_fields as stacked tensors (shifted if return_labels=True)
            - "num_valid_tokens": Number of non-ignored labels (only if
              return_num_valid_tokens=True)
            - "loss_mask": Float mask of non-ignored labels if
              return_loss_mask=True; otherwise the raw payload mask if present
              and return_labels=False
            - "cu_seqlens", "max_seqlen": Cumulative segment boundaries and
              maximum segment lengths (only if return_cu_seqlens=True)
            - "padding_mask": Boolean input padding mask (only if
              return_padding_mask=True)
            - "document_ids": Input-aligned subdocument membership (only if
              return_document_ids=True), zero at padding

        Raises:
            TypeError: If payloads are neither dicts nor arrays, or exclude_fields
                is a string instead of a sequence of field names.
            ValueError: If tokens_field cannot be auto-detected or is missing,
                if a loss_mask is present in only some payloads or misaligned
                with the token field, if "loss_mask" is listed in extra_fields
                with return_labels=True, or if rename_fields references a
                missing source key in a nonempty batch or produces a key collision.
                Also if return_num_valid_tokens or return_loss_mask is used without
                return_labels, or an extra field would overwrite a generated
                output field. Also if requested padding lengths fall outside their
                token rows or tokens are not 2-D for a tensor/array padding mask.
                Also if requested boundaries cannot be derived from aligned,
                zero-start positions or represented as int32, position_mode is
                unknown, eos_token_id is not a nonnegative integer, or
                eos_mask_loss is used without
                return_labels=True or a known EOS ID.

        Warns:
            UserWarning: If eos_token_id is supplied with eos_mask_loss=False.
        """
        if isinstance(exclude_fields, str):
            raise TypeError("exclude_fields must be a sequence of names, not a string")
        if return_loss_mask and not return_labels:
            raise ValueError("return_loss_mask requires return_labels=True")
        if return_padding_mask and "padding_mask" in extra_fields:
            raise ValueError(
                "extra_fields cannot include 'padding_mask' with return_padding_mask=True"
            )
        if position_mode not in ("preserve", "sequence"):
            raise ValueError("position_mode must be 'preserve' or 'sequence'")
        if eos_token_id is not None and (
            isinstance(eos_token_id, bool)
            or not isinstance(eos_token_id, Integral)
            or eos_token_id < 0
        ):
            raise ValueError("eos_token_id must be a nonnegative integer or None")
        if eos_mask_loss and not return_labels:
            raise ValueError("eos_mask_loss requires return_labels=True")
        if eos_mask_loss and eos_token_id is None:
            raise ValueError("eos_mask_loss requires an explicit eos_token_id")
        if eos_token_id is not None and not eos_mask_loss:
            warnings.warn(
                "eos_token_id is ignored when eos_mask_loss=False; "
                + "set eos_mask_loss=True to enable EOS loss masking.",
                UserWarning,
                stacklevel=2,
            )
        if return_cu_seqlens and {"cu_seqlens", "max_seqlen"}.intersection(
            extra_fields
        ):
            raise ValueError(
                "extra_fields cannot include 'cu_seqlens' or 'max_seqlen' "
                + "with return_cu_seqlens=True"
            )
        if return_document_ids and "document_ids" in extra_fields:
            raise ValueError(
                "extra_fields cannot include 'document_ids' with return_document_ids=True"
            )
        if return_num_valid_tokens:
            if not return_labels:
                raise ValueError("return_num_valid_tokens requires return_labels=True")
            if "num_valid_tokens" in extra_fields:
                raise ValueError(
                    "extra_fields cannot include 'num_valid_tokens' "
                    + "with return_num_valid_tokens=True"
                )
        if return_labels and "loss_mask" in extra_fields:
            raise ValueError(
                "extra_fields cannot include 'loss_mask' with return_labels=True: "
                + "extra fields are input-aligned, not label-aligned. Use "
                + "return_loss_mask=True for the label-aligned mask, or "
                + "return_labels=False for the raw mask."
            )
        items = list(self.records)
        payloads = [record.payload for record in items]
        for index, payload in enumerate(payloads):
            if isinstance(payload, dict) and "packed_samples" in payload:
                if len(payload) != 1:
                    raise ValueError(
                        "Ambiguous pack_sequences envelope: 'packed_samples' must "
                        + "be the only outer field; put merged token/media fields inside it"
                    )
                merged = payload["packed_samples"]
                if not isinstance(merged, dict):
                    raise ValueError(
                        "to_training requires a merged token mapping inside "
                        + "'packed_samples'; provide pack_sequences(pack_payloads=...) "
                        + "to concatenate subdocuments and retain scalar boundary positions. "
                        + "pad_to_length and flatten do not merge subdocuments"
                    )
                payloads[index] = merged
        resolved_tokens_field = tokens_field
        if payloads and isinstance(payloads[0], dict) and tokens_field == "auto":
            resolved_tokens_field = _detect_length_field(payloads[0]) or "auto"
        collators = dict(field_collators or {})
        overlap = set(collators).intersection(extra_fields)
        if overlap:
            raise ValueError(
                f"field_collators and extra_fields overlap: {sorted(overlap)!r}"
            )
        reserved_fields = {
            "ids",
            "texts",
            "input_ids",
            "labels",
            "positions",
            "loss_mask",
            "padding_mask",
            "cu_seqlens",
            "max_seqlen",
            "num_valid_tokens",
            "document_ids",
        }
        reserved_fields.add(resolved_tokens_field)
        for name, collator in collators.items():
            if not name or name in reserved_fields:
                raise ValueError(
                    f"field_collators cannot override reserved field {name!r}"
                )
            if not callable(collator):
                raise TypeError(f"field_collators[{name!r}] must be callable")
        if pad_to_length is not None:
            if (
                isinstance(pad_to_length, bool)
                or not isinstance(pad_to_length, Integral)
                or pad_to_length < 0
            ):
                raise ValueError("pad_to_length must be a nonnegative integer or None")
            if pad_token_id is None:
                raise ValueError("pad_to_length requires pad_token_id")
        elif pad_token_id is not None:
            raise ValueError("pad_token_id requires pad_to_length")
        if pad_token_id is not None and (
            isinstance(pad_token_id, bool)
            or not isinstance(pad_token_id, Integral)
            or pad_token_id < 0
        ):
            raise ValueError("pad_token_id must be a nonnegative integer or None")
        if mask_segment_starts and not return_labels:
            raise ValueError("mask_segment_starts requires return_labels=True")
        if not items:
            empty: dict[str, Any] = {"ids": [], "texts": []}
            empty.update(
                {
                    name: collator((), length=pad_to_length or 0, shifted=return_labels)
                    for name, collator in collators.items()
                }
            )
            if return_num_valid_tokens:
                empty["num_valid_tokens"] = 0
            if return_loss_mask:
                empty["loss_mask"] = []
            if return_padding_mask:
                empty["padding_mask"] = []
            if return_document_ids:
                empty["document_ids"] = []
            if position_mode == "sequence":
                empty["positions"] = []
            if return_cu_seqlens:
                empty["cu_seqlens"] = [0] if flatten else []
                empty["max_seqlen"] = 0 if flatten else []
            return _rename_and_exclude_fields(
                empty, rename_fields, exclude_fields, allow_missing_sources=True
            )

        # Extract based on payload type
        if isinstance(payloads[0], dict):
            token_lists, texts, extra_data, loss_mask_lists = self._extract_from_dicts(
                payloads, resolved_tokens_field, (*extra_fields, *collators)
            )
        else:
            token_lists, texts, extra_data, loss_mask_lists = self._extract_from_arrays(
                items
            )

        if return_cu_seqlens or return_document_ids or mask_segment_starts:
            if "positions" not in extra_data:
                raise ValueError(
                    "return_cu_seqlens/return_document_ids/mask_segment_starts requires a 'positions' field in every payload; "
                    + "use pack_flat(emit_positions=True)"
                )
            for i, (tokens_row, positions_row) in enumerate(
                zip(token_lists, extra_data["positions"])
            ):
                if (
                    not isinstance(positions_row, Sized)
                    or not isinstance(tokens_row, Sized)
                    or len(positions_row) != len(tokens_row)
                ):
                    raise ValueError(
                        f"'positions' must match the token sequence length at index {i}"
                    )

        if collators and not isinstance(items[0].payload, dict):
            raise ValueError(
                "field_collators require mapping payloads with named fields"
            )
        custom_values = {name: extra_data.pop(name) for name in collators}
        # batch() padding for tokenize(padding=True) applies only to the field
        # it padded; a bare token-row payload has no field name.
        row_field = resolved_tokens_field if isinstance(payloads[0], dict) else None
        pad_counts = [_token_padding(r.meta, row_field) for r in items]
        left_pad_lengths = [lead for lead, _ in pad_counts]
        pad_lengths = [pad for _, pad in pad_counts]
        if pad_to_length is not None:
            lengths = [len(values) for values in token_lists]
            if any(
                not 0 <= lead + pad <= length
                for lead, pad, length in zip(left_pad_lengths, pad_lengths, lengths)
            ):
                raise ValueError(
                    "padding_length must lie within its token document's length"
                )
            for name, values in extra_data.items():
                if any(len(value) != length for value, length in zip(values, lengths)):
                    raise ValueError(
                        f"'{name}' must match tokens when padding; use field_collators for non-token fields"
                    )
            pad_lengths = [
                pad + pad_to_length - length
                for pad, length in zip(pad_lengths, lengths)
            ]
        collator_length = 0
        if collators:
            lengths = [len(values) for values in token_lists]
            if pad_to_length is None and len(set(lengths)) != 1:
                raise ValueError(
                    "field_collators require equal token lengths; set pad_to_length for unequal documents"
                )
            collator_length = pad_to_length if pad_to_length is not None else lengths[0]

        # Resolve dtype
        resolved_dtype, framework = _resolve_dtype(dtype)

        # Build base result
        result: dict[str, Any] = {
            "ids": [r.meta.sample_id for r in items],
            "texts": texts,
        }

        # Stack tokens
        tokens = _stack_sequences(
            token_lists,
            resolved_dtype,
            framework,
            length=pad_to_length,
            pad_value=pad_token_id or 0,
        )

        padding_mask = None
        if return_padding_mask or return_document_ids:
            padding_mask = _padding_lengths_to_mask(
                tokens,
                pad_lengths,
                framework,
                shifted=return_labels,
                left_pad_lengths=left_pad_lengths,
            )
            if return_padding_mask:
                result["padding_mask"] = padding_mask

        if return_labels:
            # Shift for next-token prediction: input = tokens[:-1], labels = tokens[1:]
            result["input_ids"] = _slice_last_dim(tokens, slice(None, -1), framework)
            labels = _slice_last_dim(tokens, slice(1, None), framework)
            # After the shift, a record's trailing padding_length labels are
            # exactly its right-pad tokens; mask by position, not by id. With n
            # left pads, the first n labels are pads or the first real token,
            # which has no real token before it to predict it from.
            if any(pad_lengths) or any(left_pad_lengths):
                # An all-padding row loses one padding label in the shift too.
                row_lengths = [
                    pad_to_length if pad_to_length is not None else len(row)
                    for row in token_lists
                ]
                label_pad_lengths = [
                    n - int(n > 0 and n == length)
                    for n, length in zip(pad_lengths, row_lengths)
                ]
                label_lead_lengths = [
                    n - int(n > 0 and n == length)
                    for n, length in zip(left_pad_lengths, row_lengths)
                ]
                labels = _mask_padding_labels(
                    labels,
                    label_pad_lengths,
                    ignore_index,
                    framework,
                    left_pad_lengths=label_lead_lengths,
                )
            result["labels"] = labels
        else:
            result["input_ids"] = tokens

        boundary_positions = None
        # Handle extra fields
        for field_name, field_lists in extra_data.items():
            # Final renaming cannot detect an input/label overwrite that already
            # happened here, so reject collisions before assigning extras.
            if field_name in result:
                raise ValueError(
                    f"extra_fields cannot overwrite generated field '{field_name}'"
                )
            if (
                field_name == "positions"
                and position_mode == "sequence"
                and not return_cu_seqlens
                and not return_document_ids
                and not mask_segment_starts
            ):
                # Sequence mode replaces emitted positions. Keep the original
                # resets only when boundaries or boundary-label masking need them.
                continue
            tails = None
            if field_name == "positions" and pad_to_length is not None:
                tails = [
                    _positions_from_segment_lengths((pad_to_length - len(value),))
                    for value in field_lists
                ]
            field_tensor = _stack_sequences(
                field_lists,
                resolved_dtype,
                framework,
                length=pad_to_length,
                tails=tails,
            )
            if field_name == "positions":
                boundary_positions = field_tensor

            if return_labels:
                # Shift extra fields to match input_ids shape
                result[field_name] = _slice_last_dim(
                    field_tensor, slice(None, -1), framework
                )
            else:
                result[field_name] = field_tensor

        if loss_mask_lists is not None:
            masks = _stack_sequences(
                loss_mask_lists, resolved_dtype, framework, length=pad_to_length
            )
            if return_labels:
                # The label at position i supervises token i+1, so the mask
                # shifts like labels (drop the first entry), not like inputs.
                result["labels"] = _mask_unsupervised_labels(
                    result["labels"],
                    _slice_last_dim(masks, slice(1, None), framework),
                    ignore_index,
                    framework,
                )
            elif "loss_mask" not in result:
                # extra_fields may have already emitted it explicitly.
                result["loss_mask"] = masks

        if mask_segment_starts:
            assert boundary_positions is not None
            result["labels"] = _mask_segment_start_labels(
                result["labels"], boundary_positions, ignore_index, framework
            )

        if eos_mask_loss:
            assert eos_token_id is not None  # Validated before extracting payloads.
            result["labels"] = _mask_eos_labels(
                result["labels"],
                result["input_ids"],
                eos_token_id,
                ignore_index,
                framework,
            )

        if return_loss_mask:
            result["loss_mask"] = _labels_to_loss_mask(
                result["labels"], ignore_index, framework
            )

        num_valid_tokens = None
        if return_num_valid_tokens:
            num_valid_tokens = _count_valid_tokens(
                result["labels"], ignore_index, framework
            )

        sequence_metadata: dict[str, Any] = {}
        if return_cu_seqlens:
            if (
                framework is not None
                and result["positions"].shape != result["input_ids"].shape
            ):
                raise ValueError("'positions' must match the input_ids shape")
            cu_seqlens, max_seqlen = _positions_to_cu_seqlens(
                result["positions"], framework, flatten=flatten
            )
            sequence_metadata = {"cu_seqlens": cu_seqlens, "max_seqlen": max_seqlen}

        if return_document_ids:
            result["document_ids"] = _positions_to_document_ids(
                result["positions"], padding_mask, framework, flatten=flatten
            )

        # Derive structural boundaries before replacing the model's positions.
        if position_mode == "sequence":
            result["positions"] = _sequence_positions(result["input_ids"], framework)

        if flatten:
            result = {
                k: v if k in ("ids", "texts") else _flatten_sequences(v, framework)
                for k, v in result.items()
            }

        if num_valid_tokens is not None:
            result["num_valid_tokens"] = num_valid_tokens
        result.update(sequence_metadata)
        for name, collator in collators.items():
            result[name] = collator(
                tuple(custom_values[name]),
                length=collator_length,
                shifted=return_labels,
            )

        return _rename_and_exclude_fields(result, rename_fields, exclude_fields)


# Payload typing --------------------------------------------------------------
SampleNumeric: TypeAlias = int | float | complex | _NumpyNumber

SamplePayloadAtom: TypeAlias = (
    bytes
    | memoryview
    | str
    | SampleNumeric
    | _NumpyTemporal
    | SamplePayloadArray
    | None
)
SamplePayload: TypeAlias = (
    SamplePayloadAtom | list["SamplePayload"] | dict[Any, "SamplePayload"]
)
SamplePayloadDict: TypeAlias = dict[Any, SamplePayload]


# Pipeline items travel between operators and stages; op authors annotate
# against this. The runner-boundary wire aliases (EngineSample, Microbatch,
# RunnerStage*, LazyPayload) live in zephon._internal.stream.
StreamItem: TypeAlias = SampleRecord | SampleBatch


__all__ = [
    "ChunkId",
    "ChunkOffset",
    "ComponentId",
    "ContributorRef",
    "DatasetId",
    "FieldCollator",
    "LaneId",
    "LineageIndex",
    "LineagePath",
    "LocalSampleId",
    "SampleBatch",
    "SampleCursor",
    "SampleCursorKey",
    "SampleId",
    "SampleMeta",
    "SampleNumeric",
    "SamplePayload",
    "SamplePayloadArray",
    "SamplePayloadAtom",
    "SamplePayloadDict",
    "SampleRecord",
    "ShardId",
    "StreamItem",
]
