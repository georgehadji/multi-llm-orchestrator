"""
Multi-Level Cache Optimizer — Backward-compatibility shim
===========================================================
Canonical location: orchestrator/infrastructure/cache_optimizer.py
Import from there directly for new code; this shim exists for existing callers.
"""

from .infrastructure.cache_optimizer import (  # noqa: F401
    CacheConfig,
    CacheOptimizer,
    L1MemoryCache,
    L2DiskCache,
    MemoryCacheEntry,
    SmartCacheKeyGenerator,
    WarmPattern,
    get_cache_optimizer,
)

__all__ = [
    "CacheConfig",
    "CacheOptimizer",
    "L1MemoryCache",
    "L2DiskCache",
    "MemoryCacheEntry",
    "SmartCacheKeyGenerator",
    "WarmPattern",
    "get_cache_optimizer",
]
