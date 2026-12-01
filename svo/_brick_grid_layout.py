"""Shared invariants of the packed host, device, and v1 file layouts."""

from types import MappingProxyType

import numpy as np

MAX_DEPTH = 10
BRICK_BITS = 3
RUN_LOG_BITS = 5
RUN_LOG_MASK = (1 << RUN_LOG_BITS) - 1
MAX_PAYLOAD_ROWS = np.iinfo(np.int32).max >> RUN_LOG_BITS
EMPTY_ENTRY = -1
HASH_MULTIPLIER = 0x9E3779B1
DIRECTORIES = ("direct", "hash")

# This order is part of the v1 file format. Only hash grids own hash_keys.
BUFFER_DTYPES = MappingProxyType({
    "directory": np.dtype(np.int32),
    "masks": np.dtype(np.uint64),
    "bases": np.dtype(np.int32),
    "runs": np.dtype(np.int32),
    "hash_keys": np.dtype(np.int32),
})

# Shift and mask pairs for interleaving a coordinate of up to MAX_DEPTH bits.
MORTON_SPREAD = ((16, 0x030000FF), (8, 0x0300F00F), (4, 0x030C30C3), (2, 0x09249249))
