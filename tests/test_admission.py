import asyncio

import pytest

from lmserv.server.admission import AdmissionController, AdmissionQueueFull, AdmissionTimeout


async def wait_queued(controller, count):
    async with asyncio.timeout(1):
        while controller.snapshot()["queued"] != count:
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_bounds_and_context_holds_capacity_until_exit():
    controller = AdmissionController(max_inflight=1, per_app_inflight=1, max_queue=1)
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def request():
        async with controller.acquire("second", "vision") as lease:
            assert lease.app_id == "second"
            assert lease.workload == "vision"
            entered.set()
            await finish.wait()

    async with controller.acquire("first"):
        task = asyncio.create_task(request())
        await wait_queued(controller, 1)
        assert not entered.is_set()
        with pytest.raises(AdmissionQueueFull):
            async with controller.acquire("third"):
                pytest.fail("full queue admitted request")
    await entered.wait()
    assert controller.snapshot()["inflight"] == 1
    assert controller.snapshot()["workloads"] == {"vision": 1}
    finish.set()
    await task
    assert controller.snapshot()["inflight"] == 0
    assert controller.snapshot()["totals"]["rejected"] == 1


@pytest.mark.asyncio
async def test_round_robin_does_not_let_busy_app_monopolize_queue():
    controller = AdmissionController(max_inflight=1, per_app_inflight=1)
    order = []

    async def request(app, number):
        async with controller.acquire(app):
            order.append((app, number))
            await asyncio.sleep(0)

    async with controller.acquire("holder"):
        tasks = [asyncio.create_task(request("a", n)) for n in range(3)]
        await wait_queued(controller, 3)
        tasks += [asyncio.create_task(request("b", n)) for n in range(2)]
        await wait_queued(controller, 5)
    await asyncio.gather(*tasks)
    assert order == [("a", 0), ("b", 0), ("a", 1), ("b", 1), ("a", 2)]
    assert controller.snapshot()["apps"] == {}


@pytest.mark.asyncio
async def test_per_app_limit_does_not_block_other_app():
    controller = AdmissionController(max_inflight=2, per_app_inflight=1)

    async def waiting():
        async with controller.acquire("a"):
            pass

    async with controller.acquire("a"):
        task = asyncio.create_task(waiting())
        await wait_queued(controller, 1)
        async with controller.acquire("b"):
            snapshot = controller.snapshot()
            assert snapshot["inflight"] == 2
            assert snapshot["queued"] == 1
            assert snapshot["apps"]["a"] == {"inflight": 1, "queued": 1}
    await task


@pytest.mark.asyncio
async def test_timeout_removes_waiter_and_recovers_capacity():
    controller = AdmissionController(max_inflight=1, queue_timeout=0.01)
    async with controller.acquire("a"):
        with pytest.raises(AdmissionTimeout):
            async with controller.acquire("b"):
                pytest.fail("must time out")
        assert controller.snapshot()["queued"] == 0
        assert "b" not in controller.snapshot()["apps"]
    async with controller.acquire("b"):
        assert controller.snapshot()["inflight"] == 1
    assert controller.snapshot()["totals"]["timed_out"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("grant_first", [False, True])
async def test_cancel_waiter_or_race_with_grant_never_leaks_capacity(grant_first):
    controller = AdmissionController(max_inflight=1, max_queue=1)
    holder = controller.acquire("holder")
    await holder.__aenter__()

    async def request():
        async with controller.acquire("cancelled"):
            await asyncio.Future()

    task = asyncio.create_task(request())
    await wait_queued(controller, 1)
    if grant_first:
        await holder.__aexit__(None, None, None)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    if not grant_first:
        await holder.__aexit__(None, None, None)
    assert controller.snapshot()["inflight"] == 0
    assert controller.snapshot()["queued"] == 0
    async with controller.acquire("healthy"):
        pass


@pytest.mark.asyncio
async def test_cancellation_and_backend_failure_release_active_lease():
    controller = AdmissionController(max_inflight=1)
    started = asyncio.Event()

    async def stream():
        async with controller.acquire("a"):
            started.set()
            await asyncio.Future()

    task = asyncio.create_task(stream())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(RuntimeError):
        async with controller.acquire("b"):
            raise RuntimeError("backend failed")
    assert controller.snapshot()["inflight"] == 0
    assert controller.snapshot()["totals"]["cancelled"] == 1


@pytest.mark.asyncio
async def test_no_waiting_queue_can_still_admit_immediate_request():
    controller = AdmissionController(max_inflight=1, max_queue=0)
    async with controller.acquire("a"):
        with pytest.raises(AdmissionQueueFull):
            async with controller.acquire("b"):
                pass
    assert controller.snapshot()["queued"] == 0


@pytest.mark.parametrize("kwargs", [
    {"max_inflight": 0}, {"max_queue": -1}, {"per_app_inflight": 0},
    {"queue_timeout": 0}, {"queue_timeout": float("nan")},
    {"queue_timeout": float("inf")}, {"max_inflight": 1.5},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        AdmissionController(**kwargs)


@pytest.mark.asyncio
async def test_adaptive_lends_every_idle_slot_then_serves_new_app_without_preemption():
    controller = AdmissionController(max_inflight=3, per_app_inflight=1, policy="adaptive")
    held = [controller.acquire("busy") for _ in range(3)]
    for stream in held:
        await stream.__aenter__()
    assert controller.snapshot()["inflight"] == 3

    busy = controller.acquire("busy")
    busy_task = asyncio.create_task(busy.__aenter__())
    await wait_queued(controller, 1)
    peer = controller.acquire("peer")
    peer_task = asyncio.create_task(peer.__aenter__())
    await wait_queued(controller, 2)
    await held.pop().__aexit__(None, None, None)
    await asyncio.wait_for(peer_task, 1)
    assert not busy_task.done()
    assert controller.snapshot()["apps"]["busy"]["inflight"] == 2
    await peer.__aexit__(None, None, None)
    await asyncio.wait_for(busy_task, 1)
    for stream in [busy, *held]:
        await stream.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_adaptive_cost_order_and_bounded_bypass_for_long_app():
    controller = AdmissionController(max_inflight=1, policy="adaptive")
    order = []

    async def request(app, tokens):
        async with controller.acquire(app, estimated_prompt_tokens=tokens):
            order.append(app)

    async with controller.acquire("holder"):
        tasks = [asyncio.create_task(request("long", 10000))]
        await wait_queued(controller, 1)
        tasks.extend(asyncio.create_task(request("short", 5)) for _ in range(5))
        await wait_queued(controller, 6)
    await asyncio.gather(*tasks)
    assert order == ["short", "short", "long", "short", "short", "short"]


@pytest.mark.asyncio
async def test_adaptive_learns_expected_output_separately_from_upper_bound():
    controller = AdmissionController(policy="adaptive")
    controller.observe_output("short", 20)
    controller.observe_output("short", 100)
    async with controller.acquire("short", estimated_prompt_tokens=10, requested_output_tokens=4000):
        assert controller.snapshot()["estimated_active_tokens"] == 50
    async with controller.acquire("short", estimated_prompt_tokens=10, requested_output_tokens=1):
        assert controller.snapshot()["estimated_active_tokens"] == 11
    assert controller.snapshot()["estimated_active_tokens"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("grant_first", [False, True])
async def test_adaptive_token_pool_cancellation_returns_exact_reservations(grant_first):
    from lmserv.server.chat_budget import ChatTokenBudget
    controller = AdmissionController(
        max_inflight=4, policy="adaptive", token_budget=ChatTokenBudget(1000, 100, 200),
    )
    holder = controller.acquire("a", estimated_prompt_tokens=800, requested_output_tokens=200)
    assert (await holder.__aenter__()).output_tokens == 200
    assert controller.snapshot()["reserved_tokens"] == 1000
    gate = asyncio.Event()

    async def wait():
        async with controller.acquire("b", estimated_prompt_tokens=100, requested_output_tokens=10):
            await gate.wait()

    task = asyncio.create_task(wait())
    await wait_queued(controller, 1)
    if grant_first:
        await holder.__aexit__(None, None, None)
        assert controller.snapshot()["reserved_tokens"] == 110
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    if not grant_first:
        assert controller.snapshot()["reserved_tokens"] == 1000
        await holder.__aexit__(None, None, None)
    assert controller.snapshot()["reserved_tokens"] == 0


@pytest.mark.asyncio
async def test_single_producer_cannot_fill_every_waiting_place():
    controller = AdmissionController(max_inflight=1, max_queue=2, policy="adaptive")
    async def wait(app):
        async with controller.acquire(app):
            pass
    async with controller.acquire("a"):
        first = asyncio.create_task(wait("a"))
        await wait_queued(controller, 1)
        with pytest.raises(AdmissionQueueFull):
            await wait("a")
        peer = asyncio.create_task(wait("b"))
        await wait_queued(controller, 2)
        with pytest.raises(AdmissionQueueFull):
            await wait("c")
    await asyncio.gather(first, peer)


@pytest.mark.asyncio
async def test_age_drains_fragmented_pool_for_long_prompt():
    from lmserv.server.chat_budget import ChatTokenBudget
    controller = AdmissionController(
        max_inflight=2, policy="adaptive", token_budget=ChatTokenBudget(1000, 50, 100),
    )
    async with controller.acquire("holder", estimated_prompt_tokens=200):
        long_job = controller.acquire("long", estimated_prompt_tokens=900)
        long_task = asyncio.create_task(long_job.__aenter__())
        await wait_queued(controller, 1)
        for _ in range(4):
            async with controller.acquire("short", estimated_prompt_tokens=5):
                pass
        short_job = controller.acquire("short", estimated_prompt_tokens=5)
        short_task = asyncio.create_task(short_job.__aenter__())
        await wait_queued(controller, 2)
        assert not short_task.done() and not long_task.done()
    await asyncio.wait_for(long_task, 1)
    assert controller.snapshot()["apps"]["long"]["inflight"] == 1
    await long_job.__aexit__(None, None, None)
    await asyncio.wait_for(short_task, 1)
    await short_job.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_pool_pressure_enforces_queue_bound_and_timeout_with_free_slots():
    from lmserv.server.chat_budget import ChatTokenBudget
    controller = AdmissionController(
        max_inflight=4, max_queue=1, queue_timeout=0.025, policy="adaptive",
        token_budget=ChatTokenBudget(1000, 50, 100),
    )
    async def wait():
        async with controller.acquire("b", estimated_prompt_tokens=5000):
            pytest.fail("oversized prompt must run alone")
    async with controller.acquire("a", estimated_prompt_tokens=20):
        contender = asyncio.create_task(wait())
        await wait_queued(controller, 1)
        with pytest.raises(AdmissionQueueFull):
            async with controller.acquire("c", estimated_prompt_tokens=5000):
                pass
        with pytest.raises(AdmissionTimeout):
            await contender
        assert controller.snapshot()["queued"] == 0
        assert controller.snapshot()["reserved_tokens"] == 70
    async with controller.acquire("b", estimated_prompt_tokens=5000) as lease:
        assert lease.output_tokens == 50 and controller.snapshot()["reserved_tokens"] == 1000
    assert controller.snapshot()["reserved_tokens"] == 0
