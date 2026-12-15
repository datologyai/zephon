# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field

from zephon._internal.utils.struct_fields import struct_field_names


def test_constructor_fields_and_stored_fields() -> None:
    @dataclass
    class Batch:
        source: int
        derived: int = field(init=False)

    assert struct_field_names(Batch) == ("source",)
    assert struct_field_names(Batch, include_non_init=True) == ("source", "derived")
    assert struct_field_names(object) is None
