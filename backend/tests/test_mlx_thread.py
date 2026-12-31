"""MLX work must always run on one and the same thread (see utils/mlx_thread.py)."""

import asyncio
import contextvars
import threading

from backend.utils.mlx_thread import run_on_mlx_thread


def test_work_never_overlaps_or_changes_thread():
    running = 0
    threads = set()

    def work(value):
        nonlocal running
        running += 1
        assert running == 1
        threads.add(threading.get_ident())
        threading.Event().wait(0.01)
        running -= 1
        return value

    async def main():
        return await asyncio.gather(*(run_on_mlx_thread(work, i) for i in range(8)))

    assert asyncio.run(main()) == list(range(8))
    assert len(threads) == 1
    assert threading.get_ident() not in threads


def test_errors_and_context_reach_the_caller():
    request = contextvars.ContextVar("request")

    async def main():
        request.set("call-1")
        assert await run_on_mlx_thread(request.get) == "call-1"
        try:
            await run_on_mlx_thread(int, "not a number")
        except ValueError:
            return True

    assert asyncio.run(main())
