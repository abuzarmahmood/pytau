import os

from pytau.utils.parallel import fit_parallel


def _job(x):
    if x == 2:
        raise ValueError("bad job")
    if x == 3:
        os._exit(1)  # worker crash
    import pytensor
    return os.getpid(), pytensor.config.compiledir


def test_fit_parallel():
    before = os.environ.get("PYTENSOR_FLAGS")
    out = {job: (result, error)
           for job, result, error in fit_parallel(_job, range(8), n_jobs=2)}
    assert sorted(out) == list(range(8))
    assert isinstance(out[2][1], ValueError) and out[3][1] is not None
    good = [result for result, error in out.values() if error is None]
    assert len(good) == 6
    # One compile cache per worker process, never shared
    assert len({d for _, d in good}) == len({p for p, _ in good})
    assert os.environ.get("PYTENSOR_FLAGS") == before
