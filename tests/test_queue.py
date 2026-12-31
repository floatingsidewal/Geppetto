"""Queue positions, cancelling and stage reporting. No GPU and no model:
the engine is driven with a stand-in for the pipeline and for `_run`."""

from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("pydantic")


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setenv("TRELLIS2_OUTPUT_DIR", str(tmp_path))
    import importlib

    import worker as module

    module = importlib.reload(module)
    yield module


def _wait(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_positions_follow_the_queue_and_cancel_is_refused_while_running(worker):
    from schemas import GenerateParams, JobStatus

    engine = worker.Engine()
    release = threading.Event()
    ran = []

    def fake_run(job):
        job.status = JobStatus.running
        engine._set_stage(job, "structure")
        ran.append(job.id)
        release.wait(10)

    engine._run = fake_run
    engine.loaded.set()
    for name in ("a", "b", "c", "d"):
        engine.submit(name, GenerateParams(), f"{name}.png")
    assert [engine.get(n).queue_position for n in "abcd"] == [1, 2, 3, 4]

    threading.Thread(target=engine._worker_loop, daemon=True).start()
    try:
        _wait(lambda: ran == ["a"])
        assert engine.get("a").queue_position is None
        assert engine.get("a").stage == "structure"
        assert [engine.get(n).queue_position for n in "bcd"] == [1, 2, 3]
        assert engine.stats()["queue_depth"] == 3

        with pytest.raises(worker.JobRunning):
            engine.forget("a")
        assert engine.forget("c") is True
        assert [engine.get(n).queue_position for n in "bd"] == [1, 2]
        assert engine.stats()["queue_depth"] == 2

        release.set()
        _wait(lambda: engine.get("d").status == JobStatus.completed)
        assert ran == ["a", "b", "d"]
        done = engine.get("a")
        assert done.stage is None and done.stage_started_at is None
        assert list(done.stage_timings) == ["structure"]
    finally:
        release.set()
        engine.shutdown()


def test_pipeline_steps_are_reported_and_the_pipeline_is_left_as_it_was(worker):
    from schemas import GenerateParams, Job, JobStatus

    class Pipeline:
        def preprocess_image(self, image):
            return image

        def get_cond(self, image):
            return image

        def sample_sparse_structure(self):
            seen.append(job.stage)
            return coords

        def decode_latent(self):
            return seen.append(job.stage)

        def run(self, image):
            self.get_cond(self.preprocess_image(image))
            self.get_cond(image)
            self.sample_sparse_structure()
            self.decode_latent()

    seen: list[str] = []
    coords = [(0, 1, 2, 3)]
    engine = worker.Engine()
    engine.pipeline = Pipeline()
    job = Job(id="j", status=JobStatus.running, params=GenerateParams(), created_at="now")

    restore = engine._report_pipeline_stages(job)
    engine.pipeline.run("image")
    restore()
    engine._set_stage(job, None)

    assert seen == ["structure", "decode"]
    assert list(job.stage_timings) == ["prepare", "condition", "structure", "decode"]
    assert set(job.stage_timings) <= set(worker.STAGES)
    assert vars(engine.pipeline) == {}

    # A picture the model sees nothing in fails there, in plain words.
    coords.clear()
    restore = engine._report_pipeline_stages(job)
    with pytest.raises(worker.NoShapeFound, match="no object"):
        engine.pipeline.run("image")
    restore()
