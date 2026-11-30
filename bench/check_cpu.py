"""Run the weight-free CPU regressions from a contributor checkout."""
import asyncio
from types import SimpleNamespace
import weakref

from aiohttp.test_utils import TestServer

from bench.check_admission import Model, main as check_admission
from bench.check_mix import check_policy
from bench.check_prefix import check_blocks
from bench.check_protected import check as check_protected
from bench.check_shared import check_lifetime
from yzllm.serve import Job, Service, make_app


async def check_idle_job_release():
    engine = SimpleNamespace(model=Model(), stop_ids=set())
    service = Service(engine, "bench", 64, 1, 8)
    async with TestServer(make_app(service)), asyncio.timeout(10):
        job = Job([1, 2, 3], 1, False)
        observed = weakref.ref(job)
        service.pending.append(job)
        service.wake.set()
        event = await job.output.get()
        assert event.finished and not service.jobs and not service.scheduler
        del job
        assert observed() is None, "idle worker retained the completed HTTP job"



if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the checks with Python assertions enabled")
    check_admission()
    check_blocks()
    check_lifetime()
    check_protected()
    check_policy()
    asyncio.run(check_idle_job_release())
    print("CPU checks passed for admission, prefix eviction, shared pages and mixed scheduling.")
