"""Run independent model fits in parallel worker processes (issues #103, #6)."""

import os
import shutil
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context


def _start_worker(compiledir):
    """Start a one-process pool with its own compile cache and one BLAS thread.

    PyTensor reads PYTENSOR_FLAGS on import, and workers sharing a cache corrupt
    it, so the environment is set for the spawn and then restored.
    """
    env = dict(
        PYTENSOR_FLAGS=",".join(filter(None, [
            os.environ.get("PYTENSOR_FLAGS"), f"base_compiledir={compiledir}"])),
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    old = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"))
        pool.submit(int)  # the process is spawned on first submit
    finally:
        for key, value in old.items():
            if value is None:
                del os.environ[key]
            else:
                os.environ[key] = value
    return pool


def fit_parallel(func, jobs, n_jobs=None):
    """Call func(job) for every job, yielding results as they finish.

    Args:
        func (callable): Module-level function, so workers can import it
        jobs (iterable): Picklable arguments, one per call
        n_jobs (int): Worker processes. Defaults to all cores but two.

    Yields:
        tuple: (job, result, error). error is None on success, else the
            exception; one failed or crashed job does not stop the others.

    Scripts calling this need an ``if __name__ == "__main__":`` guard.
    """
    jobs = list(jobs)
    n_jobs = min(n_jobs or max((os.cpu_count() or 1) - 2, 1), len(jobs))
    pending = iter(jobs)
    cache = tempfile.mkdtemp(prefix="pytau_compile_")
    running = {}  # future -> (job, slot)
    pools = []

    def submit(slot):
        for job in pending:
            running[pools[slot].submit(func, job)] = (job, slot)
            return

    try:
        for slot in range(n_jobs):
            pools.append(_start_worker(os.path.join(cache, str(slot))))
            submit(slot)
        while running:
            for future in wait(running, return_when=FIRST_COMPLETED)[0]:
                job, slot = running.pop(future)
                error = future.exception()
                if isinstance(error, BrokenProcessPool):  # e.g. out of memory
                    pools[slot].shutdown()
                    pools[slot] = _start_worker(os.path.join(cache, str(slot)))
                yield job, None if error else future.result(), error
                submit(slot)
    finally:
        for pool in pools:
            pool.shutdown(cancel_futures=True)
        shutil.rmtree(cache, ignore_errors=True)
