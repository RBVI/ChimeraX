"""Tests that concurrent tool calls launch ChimeraX once, not once each.

An agent issued `open model.pdb` and `open map.mrc` in parallel with no
ChimeraX running. Both calls found nothing, both went to start one, and both
forked a ChimeraX on port 8080 before either was up: one bound the port, the
other was left as an orphan GUI window that failed with "Address already in
use". Both calls then saw 8080 answer and reported success.

These are pure unit tests: the "launch" starts a small HTTP stub that passes
the bridge's ChimeraX fingerprint, after a short delay so the launches overlap,
and never needs a ChimeraX session.
"""

import asyncio
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

pytest.importorskip("httpx")
pytest.importorskip("mcp")

from chimerax.mcpserver import chimerax_mcp_bridge as bridge  # noqa: E402 - imported after the importorskip guards above


CMDLINE_HTML = b"""<html lang="en"><!--
=== UCSF ChimeraX Copyright ===
--><head><meta charset="utf-8">
<title>Chimera Web Command Line</title>
</head><body></body></html>
"""

CHIMERAX_ENVELOPE = {
    "json values": [None],
    "python values": ["opened 1 model"],
    "log messages": {"info": ["1 model opened"]},
    "error": None,
}

# How long a fake ChimeraX takes to start answering after its launch.
STARTUP_DELAY = 0.3

# The wait-for-ready loop sleeps 1 s between 30 probes; each sleep is capped at
# this, so the loop gives a launch about 30 * POLL seconds to come up. The cap
# patches asyncio.sleep itself, so the tests' own pauses use _real_sleep.
POLL = 0.1

_real_sleep = asyncio.sleep


class _Imposter(BaseHTTPRequestHandler):
    """Some other program's server: answers `{}` to everything."""
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/run"):
            envelope = CHIMERAX_ENVELOPE
            command = parse_qs(urlparse(self.path).query).get("command", [""])[0]
            if command == "remotecontrol rest port":
                # As rest_server's `remotecontrol rest port` reports itself.
                envelope = dict(envelope, **{
                    "python values": [None],
                    "log messages": {"info": [
                        "REST server is listening on host localhost port %d"
                        % self.server.server_address[1]]}})
            body, ctype = json.dumps(envelope).encode(), "application/json"
        else:
            body, ctype = CMDLINE_HTML, "text/html"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_launcher(monkeypatch):
    """Replace the fork with a stub ChimeraX that comes up after a delay.

    Records every launch. A launch on a port that is already bound fails the
    way the orphaned ChimeraX did, and is recorded as such.
    """
    launches = []   # ports asked for, in order
    orphans = []    # launches whose bind failed
    servers = []

    def bring_up(port):
        time.sleep(STARTUP_DELAY)
        try:
            httpd = HTTPServer(("localhost", port), _Handler)
        except OSError:
            orphans.append(port)
            return
        servers.append(httpd)
        httpd.serve_forever()

    def fake_daemon(port):
        launches.append(port)
        threading.Thread(target=bring_up, args=(port,), daemon=True).start()
        return True

    async def fast_sleep(delay, *args, **kwargs):
        return await _real_sleep(min(delay, POLL), *args, **kwargs)

    monkeypatch.setattr(bridge, "start_chimerax_daemon", fake_daemon)
    monkeypatch.setattr(bridge, "find_chimerax_executable", lambda: "/bin/true")
    monkeypatch.setattr(bridge.asyncio, "sleep", fast_sleep)
    # Keep discovery off the developer's real ChimeraX instances, if any.
    monkeypatch.setattr(bridge, "_FALLBACK_PORTS", ())
    monkeypatch.setattr(bridge, "_default_port", _free_port())

    yield launches, orphans

    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture(autouse=True)
def clean_bridge_state():
    """Keep the bridge's module-level instance registry out of other tests."""
    saved = dict(bridge._instances)
    bridge._instances.clear()
    yield
    bridge._instances.clear()
    bridge._instances.update(saved)


@pytest.fixture(autouse=True)
def close_bridge_session():
    yield
    session = bridge._session
    if session is not None and not session.is_closed:
        asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
            session.aclose())
    bridge._session = None


def run(coro):
    return asyncio.run(coro)


async def _gather(*coros):
    return await asyncio.gather(*coros)


def test_concurrent_starts_launch_once(fake_launcher):
    launches, orphans = fake_launcher
    port = bridge._default_port

    results = run(_gather(*(bridge.start_chimerax() for _ in range(3))))

    assert launches == [port], "every caller after the first should reuse it"
    assert orphans == []
    assert results == [(True, port)] * 3


def test_concurrent_commands_launch_once(fake_launcher):
    """The reported scenario: parallel run_command calls with nothing up."""
    launches, orphans = fake_launcher
    port = bridge._default_port

    results = run(_gather(
        bridge.run_chimerax_command("open model.pdb"),
        bridge.run_chimerax_command("open map.mrc"),
    ))

    assert launches == [port]
    assert orphans == []
    assert [r["return_values"] for r in results] == [["opened 1 model"]] * 2


def test_concurrent_new_sessions_get_distinct_ports(fake_launcher):
    """force_new must still start a new instance each, never share a port."""
    launches, orphans = fake_launcher

    replies = run(_gather(
        bridge.start_new_chimerax_session("first"),
        bridge.start_new_chimerax_session("second"),
    ))

    assert len(launches) == 2
    assert len(set(launches)) == 2, f"both launched on one port: {launches}"
    assert orphans == []
    assert all(r.startswith("Started new ChimeraX session") for r in replies), replies


def test_lock_survives_a_new_event_loop(fake_launcher):
    """Each asyncio.run() is a fresh loop; the lock must not stay bound to the old one."""
    launches, _ = fake_launcher
    port = bridge._default_port

    async def two_starts():
        try:
            return await _gather(bridge.start_chimerax(), bridge.start_chimerax())
        finally:
            # The cached httpx client is bound to this loop too; that is a
            # separate matter, so drop it rather than let it fail the probes.
            await bridge._session.aclose()
            bridge._session = None

    assert run(two_starts()) == [(True, port)] * 2
    assert run(two_starts()) == [(True, port)] * 2
    assert launches == [port]


def test_find_available_port_skips_a_port_still_starting(monkeypatch):
    port = _free_port()
    bridge._instances[port] = {"status": "starting", "started_by": "bridge",
                               "launched_at": time.monotonic()}
    assert bridge.find_available_port(port) != port


def test_find_available_port_ignores_a_stale_starting_entry():
    port = _free_port()
    bridge._instances[port] = {"status": "starting", "started_by": "bridge",
                               "launched_at": time.monotonic() - 3600}
    assert bridge.find_available_port(port) == port


async def _close_session():
    if bridge._session is not None:
        await bridge._session.aclose()
        bridge._session = None


def test_cancelled_launch_is_waited_on_not_repeated(fake_launcher):
    """A caller cancelled mid-wait leaves its ChimeraX coming up; don't fork another."""
    launches, orphans = fake_launcher
    port = bridge._default_port

    async def main():
        first = asyncio.ensure_future(bridge.start_chimerax())
        second = asyncio.ensure_future(bridge.start_chimerax())
        await _real_sleep(0.1)   # first has forked and is waiting
        first.cancel()
        try:
            return await second
        finally:
            await _close_session()

    assert run(main()) == (True, port)
    assert launches == [port]
    assert orphans == []


def test_timed_out_launch_is_waited_on_not_repeated(fake_launcher, monkeypatch):
    """A slow first start that outlasts the wait must not get a twin."""
    launches, orphans = fake_launcher
    port = bridge._default_port
    # Window of ~0.9 s per wait; the fake takes 1.4 s. Both concurrent callers
    # wait on the one launch and time out together; a caller arriving after
    # that waits on the same launch again and sees it come up.
    monkeypatch.setattr(sys.modules[__name__], "POLL", 0.03)
    monkeypatch.setattr(sys.modules[__name__], "STARTUP_DELAY", 1.4)

    async def main():
        try:
            first = await _gather(bridge.start_chimerax(), bridge.start_chimerax())
            return first, await bridge.start_chimerax()
        finally:
            await _close_session()

    first, later = run(main())

    assert first == [(False, port), (False, port)]
    assert later == (True, port)
    assert launches == [port]
    assert orphans == []


def test_squatted_default_port_concurrent_commands_launch_once(fake_launcher):
    """With the default port held by another program, reuse the moved instance."""
    launches, orphans = fake_launcher
    port = bridge._default_port
    squatter = HTTPServer(("localhost", port), _Imposter)
    threading.Thread(target=squatter.serve_forever, daemon=True).start()
    try:
        results = run(_gather(
            bridge.run_chimerax_command("open model.pdb"),
            bridge.run_chimerax_command("open map.mrc"),
        ))
    finally:
        squatter.shutdown()
        squatter.server_close()

    assert len(launches) == 1 and launches[0] != port, launches
    assert orphans == []
    assert [r["return_values"] for r in results] == [["opened 1 model"]] * 2


def test_new_session_during_an_auto_start_gets_its_own_port(fake_launcher,
                                                            monkeypatch):
    """A deliberate new instance never waits on, or reuses, an in-flight auto-start."""
    launches, orphans = fake_launcher
    port = bridge._default_port
    monkeypatch.setattr(sys.modules[__name__], "STARTUP_DELAY", 1.0)

    forked_at = []
    fork = bridge.start_chimerax_daemon

    def timed_fork(port):
        forked_at.append(time.monotonic())
        return fork(port)

    monkeypatch.setattr(bridge, "start_chimerax_daemon", timed_fork)

    async def main():
        auto = [asyncio.ensure_future(bridge.start_chimerax()) for _ in range(2)]
        await _real_sleep(0.2)   # the auto-start has forked and is waiting
        t0 = time.monotonic()
        reply = await bridge.start_new_chimerax_session("deliberate")
        try:
            return await asyncio.gather(*auto), reply, t0
        finally:
            await _close_session()

    auto_results, reply, t0 = run(main())

    # The new session forks as soon as the auto-start's probes and fork are
    # done -- not after the auto-start's ~0.8 s remaining startup wait.
    time_to_fork = forked_at[1] - t0
    assert time_to_fork < 0.5, f"new session forked after {time_to_fork:.2f}s"
    assert auto_results == [(True, port)] * 2
    assert len(launches) == 2 and launches[0] == port and launches[1] != port, launches
    assert reply == f"Started new ChimeraX session: deliberate on port {launches[1]}"
    assert orphans == []


def test_failed_recent_launch_does_not_hold_up_a_new_session(fake_launcher):
    """force_new only steers clear of an in-flight port; it launches at once."""
    launches, orphans = fake_launcher
    port = bridge._default_port
    bridge._instances[port] = {"status": "failed", "started_by": "bridge",
                               "launched_at": time.monotonic()}

    reply = run(bridge.start_new_chimerax_session("deliberate"))

    assert len(launches) == 1 and launches[0] != port, launches
    assert reply.startswith("Started new ChimeraX session: deliberate"), reply


def test_lock_covers_the_fork_but_not_the_wait(fake_launcher, monkeypatch):
    """The invariant: check -> fork -> register is locked; waiting is not.

    There is no await between the in-flight check and the registration today,
    so a missing lock would not show up as a double launch; check the lock
    itself, so that one added later (an async executable lookup, say) cannot
    quietly reopen the race.
    """
    launches, orphans = fake_launcher
    held_at_fork = []
    fork = bridge.start_chimerax_daemon

    def recording_fork(port):
        held_at_fork.append(bridge._get_launch_lock().locked())
        return fork(port)

    monkeypatch.setattr(bridge, "start_chimerax_daemon", recording_fork)

    async def main():
        task = asyncio.ensure_future(bridge.start_chimerax())
        await _real_sleep(0.15)   # forked, waiting for it to answer
        held_while_waiting = bridge._get_launch_lock().locked()
        try:
            return await task, held_while_waiting
        finally:
            await _close_session()

    result, held_while_waiting = run(main())

    assert result == (True, bridge._default_port)
    assert held_at_fork == [True]
    assert held_while_waiting is False


def test_crashed_launch_waiters_time_out_together(fake_launcher, monkeypatch):
    """A ChimeraX that never answers costs each concurrent caller one wait, not N."""
    launches, orphans = fake_launcher
    monkeypatch.setattr(bridge, "start_chimerax_daemon",
                        lambda port: launches.append(port) or True)
    monkeypatch.setattr(sys.modules[__name__], "POLL", 0.02)   # ~0.6 s per wait

    async def timed():
        t0 = time.monotonic()
        result = await bridge.start_chimerax()
        return result, time.monotonic() - t0

    async def main():
        try:
            return await _gather(*(timed() for _ in range(4)))
        finally:
            await _close_session()

    results = run(main())

    port = bridge._default_port
    assert [r for r, _ in results] == [(False, port)] * 4
    assert launches == [port]
    slowest = max(t for _, t in results)
    assert slowest < 1.2, f"waits were serial: slowest caller took {slowest:.2f}s"


def test_launch_lost_to_another_program_is_not_waited_on(fake_launcher,
                                                         monkeypatch):
    """Something foreign grabs the port after we fork: move on, don't wait 120 s."""
    launches, orphans = fake_launcher
    port = bridge._default_port
    squatters = []
    fork = bridge.start_chimerax_daemon

    def fork_then_lose_the_port(p):
        if not launches:
            # Our ChimeraX would now fail with "Address already in use".
            launches.append(p)
            squatter = HTTPServer(("localhost", p), _Imposter)
            squatters.append(squatter)
            threading.Thread(target=squatter.serve_forever, daemon=True).start()
            return True
        return fork(p)

    monkeypatch.setattr(bridge, "start_chimerax_daemon", fork_then_lose_the_port)
    monkeypatch.setattr(sys.modules[__name__], "POLL", 0.02)   # ~0.6 s per wait

    async def main():
        try:
            return await bridge.start_chimerax(), await bridge.start_chimerax()
        finally:
            await _close_session()

    try:
        first, second = run(main())
    finally:
        for squatter in squatters:
            squatter.shutdown()
            squatter.server_close()

    assert first == (False, port)
    assert second[0] is True and second[1] != port, second
    assert launches == [port, second[1]]
    assert orphans == []


def test_new_session_on_a_port_whose_auto_start_just_answered(fake_launcher,
                                                              monkeypatch):
    """The auto-start's ChimeraX answers after the new session checked the port."""
    launches, orphans = fake_launcher
    port = bridge._default_port

    async def main():
        auto = asyncio.ensure_future(bridge.start_chimerax())
        await _real_sleep(0.1)   # auto-start has forked; ChimeraX not up yet
        # Hold the launch lock so the new session queues after its own
        # "is the port already running?" check, which therefore sees nothing.
        lock = bridge._get_launch_lock()
        await lock.acquire()
        new = asyncio.ensure_future(
            bridge.start_new_chimerax_session("deliberate", port=port))
        await _real_sleep(STARTUP_DELAY + 0.3)   # the auto-start now answers
        lock.release()
        try:
            return await auto, await new
        finally:
            await _close_session()

    auto_result, reply = run(main())

    assert auto_result == (True, port)
    assert len(launches) == 2 and launches[1] != port, (reply, launches)
    assert reply == f"Started new ChimeraX session: deliberate on port {launches[1]}"
    assert orphans == []
