import asyncio

from emap.llm import measure, record


def test_record_outside_a_scope_is_a_noop() -> None:
    record(5, 5)  # must not raise


def test_measure_accumulates_and_resets() -> None:
    with measure() as meter:
        record(10, 4)
        record(1, 1)
    assert (meter.input_tokens, meter.output_tokens, meter.total) == (11, 5, 16)
    record(99, 99)
    assert meter.total == 16  # scope closed: later records do not leak in


async def test_concurrent_tasks_have_isolated_meters() -> None:
    async def work(n: int) -> int:
        with measure() as meter:
            await asyncio.sleep(0.01)
            record(n, 0)
            await asyncio.sleep(0.01)
        return meter.total

    assert list(await asyncio.gather(work(1), work(10), work(100))) == [1, 10, 100]


async def test_child_tasks_write_into_the_parents_meter() -> None:
    with measure() as meter:
        await asyncio.wait_for(asyncio.create_task(_record_in_child()), 1)
    assert meter.total == 7


async def _record_in_child() -> None:
    record(7, 0)
