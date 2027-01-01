"""Regression tests for Task/Job lifecycle, blocking timeout, and trigger threading."""

import importlib.util
from pathlib import Path
import sys
import threading
import types


def _load_tasks_module():
    try:
        from chimerax.core import tasks

        return tasks
    except ImportError:
        core_src = Path(__file__).parents[1] / "src"
        pkg_name = "_chimerax_core_tasks_test_pkg"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(core_src)]
        sys.modules[pkg_name] = pkg

        state_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.state", core_src / "state.py"
        )
        state_mod = importlib.util.module_from_spec(state_spec)
        sys.modules[f"{pkg_name}.state"] = state_mod
        state_spec.loader.exec_module(state_mod)

        tasks_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.tasks", core_src / "tasks.py"
        )
        tasks_mod = importlib.util.module_from_spec(tasks_spec)
        sys.modules[f"{pkg_name}.tasks"] = tasks_mod
        tasks_spec.loader.exec_module(tasks_mod)
        return tasks_mod


class _FakeTriggers:
    def __init__(self):
        self.events = []

    def activate_trigger(self, name, data):
        self.events.append((name, data, threading.current_thread() is threading.main_thread()))


class _FakeUI:
    def __init__(self):
        self.thread_safe_calls = []

    def thread_safe(self, func, *args, **kw):
        self.thread_safe_calls.append((func, args, kw))
        func(*args, **kw)


class _FakeSession:
    def __init__(self):
        self.tasks = set()
        self.triggers = _FakeTriggers()
        self.ui = _FakeUI()


def test_start_initializes_state_before_thread_starts():
    tasks = _load_tasks_module()
    session = _FakeSession()
    observed = {}

    class InstantTask(tasks.Task):
        def run(self):
            observed["state"] = self.state
            observed["start_time"] = self.start_time
            observed["has_terminate"] = self._terminate is not None

    task = InstantTask(session)
    task.start(blocking=True)

    assert observed["state"] == tasks.TaskState.RUNNING
    assert observed["start_time"] is not None
    assert observed["has_terminate"] is True
    assert task.state == tasks.TaskState.FINISHED


def test_blocking_true_does_not_treat_bool_as_one_second_timeout():
    tasks = _load_tasks_module()
    session = _FakeSession()
    recorded_timeouts = []
    release = threading.Event()

    class DummyTask(tasks.Task):
        def run(self):
            release.wait(timeout=5)

    task = DummyTask(session)
    orig_thread = threading.Thread

    class RecordingThread(orig_thread):
        def join(self, timeout=None):
            recorded_timeouts.append(timeout)
            release.set()
            super().join(timeout=timeout)

    orig = tasks.threading.Thread
    tasks.threading.Thread = RecordingThread
    try:
        task.start(blocking=True)
    finally:
        tasks.threading.Thread = orig

    assert recorded_timeouts == [None]


def test_launched_successfully_method_is_called():
    tasks = _load_tasks_module()
    session = _FakeSession()
    finished = []

    class FailedLaunchTask(tasks.Task):
        def launched_successfully(self) -> bool:
            return False

        def on_finish(self):
            finished.append(True)

        def run(self):
            pass

    task = FailedLaunchTask(session)
    task.start(blocking=True)
    assert finished == []


def test_launched_successfully_property_blocking_and_nonblocking():
    tasks = _load_tasks_module()
    assert isinstance(tasks.Task.launched_successfully, property)

    for blocking in (True, 30, False):
        session = _FakeSession()
        finished = []
        done = threading.Event()

        class PropertyLaunchTask(tasks.Task):
            def __init__(self, sess, ok):
                super().__init__(sess)
                self._ok = ok

            @property
            def launched_successfully(self) -> bool:
                return self._ok

            def on_finish(self):
                finished.append(self._ok)
                done.set()

            def run(self):
                pass

        ok_task = PropertyLaunchTask(session, True)
        assert ok_task.launched_successfully is True
        ok_task.start(blocking=blocking)
        if not blocking:
            assert done.wait(timeout=5)
        assert finished == [True]

        finished.clear()
        fail_threads = []
        fail_done = threading.Event()

        class FailingPropertyLaunchTask(PropertyLaunchTask):
            def run(self):
                fail_threads.append(threading.current_thread())
                fail_done.set()

        fail_task = FailingPropertyLaunchTask(session, False)
        assert fail_task.launched_successfully is False
        fail_task.start(blocking=blocking)
        if not blocking:
            assert fail_done.wait(timeout=5)
            fail_threads[0].join(timeout=5)
        assert finished == []


def test_worker_thread_state_change_marshals_trigger_through_ui():
    tasks = _load_tasks_module()
    session = _FakeSession()
    done = threading.Event()

    class BgTask(tasks.Task):
        def run(self):
            pass

        def on_finish(self):
            done.set()

    task = BgTask(session)
    task.start(blocking=False)
    assert done.wait(timeout=5)

    marshaled_funcs = [call[0] for call in session.ui.thread_safe_calls]
    assert session.triggers.activate_trigger in marshaled_funcs


def test_job_next_check_advances_intervals():
    tasks = _load_tasks_module()
    session = _FakeSession()

    class DummyJob(tasks.Job):
        def running(self):
            return False

    job = DummyJob(session)
    first_five = [job.next_check() for _ in range(5)]
    assert first_five == tasks.Job.local_timing_intervals[:5]
    # Exhaust intervals and verify fallback to 300s
    for _ in range(len(tasks.Job.local_timing_intervals)):
        val = job.next_check()
    assert val == 300
