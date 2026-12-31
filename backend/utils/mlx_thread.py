"""One thread for everything that touches MLX (Apple Silicon).

Since 0.31.2, MLX ties its GPU streams to the thread that created them, so a
model loaded on one ``asyncio.to_thread`` worker fails on the next with
"There is no Stream(gpu, 1) in current thread". Older versions can crash when
two threads use the GPU at once, which a live call does when the customer
speaks while the agent is still thinking. Sharing one thread avoids both.
"""

import asyncio
import contextvars
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


async def run_on_mlx_thread(func: Callable[..., Any], *args) -> Any:
    """Like ``asyncio.to_thread``, but always on the MLX thread."""
    context = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(_executor, context.run, func, *args)
