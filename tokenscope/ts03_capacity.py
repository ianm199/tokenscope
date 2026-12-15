"""Capacity checks for the TS03 fixed-width wire format and CUDA kernels."""

HASH_CHUNK = 1 << 20


def commitment_bytes(n: int) -> int:
    """Size of the four concurrent CUDA buffers during the coset transforms."""
    if n < 1 or n & (n - 1):
        raise ValueError("Expected a positive power-of-two commitment length")
    if n >= 1 << 32:
        raise ValueError(f"TS03 padded length {n} exceeds uint32. Segment the statement before proving.")
    return n * 24 + min(n // 8, HASH_CHUNK) * 64


def check_capacity(n: int, use_cuda: bool):
    minimum = commitment_bytes(n)
    if use_cuda:
        import cupy as cp

        free, _ = cp.cuda.runtime.memGetInfo()
        available = free + cp.get_default_memory_pool().free_bytes()
        if minimum > available:
            raise MemoryError(
                f"TS03 length {n} needs at least {minimum:,} GPU bytes before scratch space. "
                f"Only {available:,} bytes are available."
            )
