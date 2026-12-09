# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Field discovery for structured payload types."""

import dataclasses
from functools import cache
from typing import Any


@cache
def struct_field_names(
    cls: type, *, include_non_init: bool = False
) -> tuple[str, ...] | None:
    """Return field names for dataclass/pydantic/attrs classes, else ``None``."""
    if dataclasses.is_dataclass(cls):
        # SHM reconstructs dataclasses through their constructor. A shallow
        # copy can also update stored fields excluded from that constructor.
        return tuple(
            f.name for f in dataclasses.fields(cls) if f.init or include_non_init
        )
    if hasattr(cls, "model_fields") and hasattr(cls, "model_construct"):
        model_fields: Any = getattr(cls, "model_fields")
        return tuple(model_fields.keys())  # pydantic
    if hasattr(cls, "__attrs_attrs__"):
        attrs_fields: Any = getattr(cls, "__attrs_attrs__")
        return tuple(a.name for a in attrs_fields)  # attrs
    return None
