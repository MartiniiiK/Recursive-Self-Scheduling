"""Bound inference batches and retry an exhausted chunk at a smaller size."""

from __future__ import annotations


def bounded_forward(items, batch_size: int, forward, *, on_retry=None) -> list:
    """Return one result per item in order, keeping successful chunks on OOM."""
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    output = []
    cursor = 0
    while cursor < len(items):
        chunk = items[cursor:cursor + batch_size]
        try:
            values = forward(chunk)
        except RuntimeError as exc:
            oom = (isinstance(exc, torch.OutOfMemoryError)
                   or "cuda out of memory" in str(exc).lower())
            if not oom or len(chunk) == 1:
                raise
        else:
            if len(values) != len(chunk):
                raise RuntimeError("policy did not return one result per input")
            output.extend(values)
            cursor += len(chunk)
            continue
        # The failed forward has unwound, including its activation references.
        batch_size = max(1, len(chunk) // 2)
        if on_retry is not None:
            on_retry(batch_size)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return output
