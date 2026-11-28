from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vlcsubsync import daemon as D
from vlcsubsync import protocol as P
from vlcsubsync.sidecars import Autodetect


def wait_for(cond, timeout=10.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = cond()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("timeout waiting for condition")


class FakeRunner:
    """Writes a fake SRT; optionally blocks until released."""

    def __init__(self, fail_for=(), block=False, applied=True):
        self.calls: list[D.JobSpec] = []
        self.fail_for = set(fail_for)
        self.block = block
        self.applied = applied
        self.release = threading.Event()
        self.started = threading.Event()

    def __call__(self, spec, progress):
        self.calls.append(spec)
        self.started.set()
        progress(0.1, "Decoding audio")
        if self.block:
            while not self.release.wait(0.02):
                progress(0.2, "Transcribing 1/10")
        if spec.media in self.fail_for:
            raise RuntimeError("boom: engine failure")
        progress(0.9, "Fitting")
        Path(spec.output_path).write_text("1\n00:00:01,000 --> 00:00:02,000\nhi\n")
        return SimpleNamespace(
            output_path=spec.output_path,
            method="whisper",
            offset=2.35,
            scale=1.0417,
            segments=1,
            confidence=0.93,
            anchors=40,
            applied=self.applied,
            message="offset +2.35s, drift +4.17%",
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("VLC_SUBSYNC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("VLC_SUBSYNC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("VLC_SUBSYNC_LOG_DIR", str(tmp_path / "log"))
    queue = tmp_path / "vlc" / "subsync"
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    return SimpleNamespace(tmp=tmp_path, queue=queue, media_dir=media_dir)


def make_media(env, name="movie.mkv", content=b"fake media"):
    p = env.media_dir / name
    p.write_bytes(content)
    return str(p)


def external_resolver(req):
    return (
        D.ResolvedSource("external", path=req.media + ".srt")
        if req.sub_path
        else (D.ResolvedSource("embedded", index=req.sub_index or 0))
    )


class Harness:
    def __init__(self, env, runner, resolver=external_resolver, **kw):
        config_loader = kw.pop(
            "config_loader", lambda: SimpleNamespace(model_en="base.en", model_multi="base")
        )
        self.daemon = D.Daemon(
            [env.queue],
            use_default_queues=False,
            runner=runner,
            resolver=resolver,
            config_loader=config_loader,
            cache_dir=env.tmp / "cache" / "results",
            lock_path=env.tmp / "state" / "daemon.lock",
            poll_interval=0.02,
            heartbeat_interval=0.1,
            status_interval=0.0,
            **kw,
        )
        self.queue = env.queue
        self.thread = threading.Thread(target=self.daemon.run)
        self.rc = None

    def __enter__(self):
        self.thread.start()
        wait_for(lambda: (self.queue / "requests").is_dir())
        return self

    def __exit__(self, *exc):
        self.daemon.request_stop()
        self.thread.join(15)
        assert not self.thread.is_alive()

    def submit(self, req_id, media, **kw):
        P.write_request(self.queue, P.Request(id=req_id, media=media, **kw))

    def status(self, req_id):
        return P.read_status(self.queue, req_id)

    def wait_state(self, req_id, *states, timeout=10):
        return wait_for(
            lambda: (s := self.status(req_id)) is not None and s.state in states and s,
            timeout,
        )


def test_end_to_end_done(env):
    media = make_media(env)
    runner = FakeRunner()
    seen_states = []
    with Harness(env, runner) as h:
        h.submit("1_1", media, audio_index=1, sub_index=0)

        def watch():
            s = h.status("1_1")
            if s and (not seen_states or seen_states[-1] != s.state):
                seen_states.append(s.state)
            return s is not None and s.state == "done"

        wait_for(watch)
        st = h.status("1_1")
        assert st.applied is True and st.method == "whisper"
        assert st.offset == pytest.approx(2.35)
        assert st.confidence == pytest.approx(0.93)
        assert st.progress == 1.0
        assert Path(st.output) == env.queue / "out" / "1_1.srt"
        assert Path(st.output).is_file()
        assert not (env.queue / "requests" / "1_1.req").exists()
        hb = P.read_heartbeat(env.queue)
        assert hb.pid == os.getpid() and hb.age() < 5
        assert runner.calls[0].audio_index == 1
        assert runner.calls[0].source == D.ResolvedSource("embedded", index=0)
    assert seen_states[-1] == "done"
    # heartbeat removed on graceful shutdown
    assert P.read_heartbeat(env.queue) is None


def test_running_status_with_progress(env):
    media = make_media(env)
    runner = FakeRunner(block=True)
    with Harness(env, runner) as h:
        h.submit("r_1", media, sub_index=0)
        st = h.wait_state("r_1", "running")
        wait_for(lambda: h.status("r_1").progress >= 0.1)
        st = h.status("r_1")
        assert st.state == "running"
        assert st.message.startswith(("Transcribing", "Decoding"))
        runner.release.set()
        h.wait_state("r_1", "done")


def test_error_does_not_kill_daemon(env):
    bad = make_media(env, "bad.mkv")
    good = make_media(env, "good.mkv")
    runner = FakeRunner(fail_for={bad})
    with Harness(env, runner) as h:
        h.submit("e_1", bad, sub_index=0)
        st = h.wait_state("e_1", "error")
        assert "boom" in st.message
        h.submit("e_2", good, sub_index=0)
        assert h.wait_state("e_2", "done").applied


def test_resolver_error_and_missing_media(env):
    media = make_media(env)

    def resolver(req):
        raise D.JobError("No subtitle track selected")

    with Harness(env, FakeRunner(), resolver=resolver) as h:
        h.submit("n_1", media)
        assert h.wait_state("n_1", "error").message == "No subtitle track selected"
        h.submit("n_2", str(env.media_dir / "missing.mkv"), sub_index=0)
        assert "not found" in h.wait_state("n_2", "error").message


def test_bad_request_file(env):
    with Harness(env, FakeRunner()) as h:
        (env.queue / "requests" / "bad_1.req").write_text("id=bad_1\n")  # no media
        st = h.wait_state("bad_1", "error")
        assert "Bad request" in st.message
        wait_for(lambda: not (env.queue / "requests" / "bad_1.req").exists())


def test_expired_request(env):
    media = make_media(env)
    runner = FakeRunner()
    env.queue.joinpath("requests").mkdir(parents=True)
    path = P.write_request(env.queue, P.Request(id="old_1", media=media, sub_index=0))
    old = time.time() - 2 * D.REQUEST_EXPIRY_SECONDS
    os.utime(path, (old, old))
    with Harness(env, runner) as h:
        assert h.wait_state("old_1", "error").message == "Request expired"
    assert runner.calls == []


def test_supersede_queued_and_cancel_running(env):
    m1 = make_media(env, "a.mkv")
    m2 = make_media(env, "b.mkv")
    runner = FakeRunner(block=True)
    with Harness(env, runner) as h:
        h.submit("s_1", m1, sub_index=0)
        runner.started.wait(5)
        h.wait_state("s_1", "running")
        # two queued requests for the same media: the newer supersedes the older
        h.submit("s_2", m2, sub_index=0)
        h.wait_state("s_2", "queued")
        h.submit("s_3", m2, sub_index=1)
        st = h.wait_state("s_2", "error")
        assert "Superseded" in st.message
        # a newer request for the running media with different tracks cancels it
        h.submit("s_4", m1, sub_index=1)
        st = h.wait_state("s_1", "error")
        assert "Superseded" in st.message
        runner.release.set()
        h.wait_state("s_4", "done")
        h.wait_state("s_3", "done")
    run_ids = [c.id for c in runner.calls]
    assert "s_2" not in run_ids
    assert run_ids[0] == "s_1"


def test_same_params_does_not_cancel_running(env):
    m1 = make_media(env)
    runner = FakeRunner(block=True)
    with Harness(env, runner) as h:
        h.submit("p_1", m1, sub_index=0)
        h.wait_state("p_1", "running")
        h.submit("p_2", m1, sub_index=0)
        h.wait_state("p_2", "queued")
        time.sleep(0.2)
        assert h.status("p_1").state == "running"
        runner.release.set()
        h.wait_state("p_1", "done")
        st = h.wait_state("p_2", "done")
        assert Path(st.output).name == "p_2.srt"
    assert [c.id for c in runner.calls] == ["p_1"]  # p_2 came from the cache


@pytest.mark.parametrize(
    "first,second,cancels",
    [
        ({}, {"mode": "exhaustive"}, True),  # "Sync now (exhaustive)" during a fast run
        ({"mode": "exhaustive"}, {"force": True}, True),  # forced plain "Sync now"
        ({"mode": "exhaustive"}, {}, False),  # an automatic request waits
        ({"mode": "exhaustive"}, {"mode": "exhaustive"}, False),
    ],
)
def test_mode_switch_cancels_running(env, first, second, cancels):
    m1 = make_media(env)
    runner = FakeRunner(block=True)
    with Harness(env, runner) as h:
        h.submit("m_1", m1, sub_index=0, **first)
        h.wait_state("m_1", "running")
        h.submit("m_2", m1, sub_index=0, **second)
        h.wait_state("m_2", "queued", "running", "done")
        if cancels:
            assert "Superseded" in h.wait_state("m_1", "error").message
        else:
            time.sleep(0.2)
            assert h.status("m_1").state == "running"
        runner.release.set()
        h.wait_state("m_2", "done")


@pytest.mark.parametrize(
    "first,second,cancels",
    [
        ({}, {"mode": "exhaustive"}, False),  # already exhaustive via the config
        ({"mode": "exhaustive"}, {"force": True}, False),  # forced, same effective mode
        ({}, {"mode": "fast"}, True),
        ({"mode": "fast"}, {"force": True}, True),
    ],
)
def test_mode_switch_compares_effective_modes(env, first, second, cancels):
    m1 = make_media(env)
    runner = FakeRunner(block=True)
    config = SimpleNamespace(model_en="base.en", model_multi="base", mode="exhaustive")
    with Harness(env, runner, config_loader=lambda: config) as h:
        h.submit("e_1", m1, sub_index=0, **first)
        h.wait_state("e_1", "running")
        h.submit("e_2", m1, sub_index=0, **second)
        h.wait_state("e_2", "queued", "running", "done")
        if cancels:
            assert "Superseded" in h.wait_state("e_1", "error").message
        else:
            time.sleep(0.2)
            assert h.status("e_1").state == "running"
        runner.release.set()
        h.wait_state("e_2", "done")


def test_cache_hit_and_force(env):
    media = make_media(env)
    runner = FakeRunner()
    with Harness(env, runner) as h:
        h.submit("c_1", media, sub_index=0)
        h.wait_state("c_1", "done")
        h.submit("c_2", media, sub_index=0)
        st = h.wait_state("c_2", "done")
        assert len(runner.calls) == 1
        assert st.applied and st.offset == pytest.approx(2.35)
        assert Path(st.output) == env.queue / "out" / "c_2.srt"
        assert Path(st.output).read_text().startswith("1\n")
        # different audio track -> different key
        h.submit("c_3", media, sub_index=0, audio_index=1)
        h.wait_state("c_3", "done")
        assert len(runner.calls) == 2
        # force bypasses the cache
        h.submit("c_4", media, sub_index=0, force=True)
        h.wait_state("c_4", "done")
        assert len(runner.calls) == 3
        # modified media -> cache miss
        Path(media).write_bytes(b"different content!")
        h.submit("c_5", media, sub_index=0)
        h.wait_state("c_5", "done")
        assert len(runner.calls) == 4


def test_cache_off_neither_reuses_nor_stores(env):
    from vlcsubsync.config import Config

    media = make_media(env)
    cfg = {"c": Config()}
    runner = FakeRunner()
    cache = env.tmp / "cache" / "results"
    with Harness(env, runner, config_loader=lambda: cfg["c"]) as h:
        h.submit("n_1", media, sub_index=0)
        h.wait_state("n_1", "done")
        wait_for(lambda: len(list(cache.glob("*.meta"))) == 1)
        stored = {f: f.stat().st_mtime_ns for f in cache.iterdir()}
        cfg["c"] = Config(cache=False)  # the user edited config.ini
        h.submit("n_2", media, sub_index=0)
        h.wait_state("n_2", "done")
        assert len(runner.calls) == 2  # the stored result was not reused...
        h.submit("n_3", media, sub_index=0, mode="exhaustive")
        h.wait_state("n_3", "done")
        assert len(runner.calls) == 3
        assert len(list(cache.glob("*.meta"))) == 1  # ...and nothing new was stored
        # a forced sync with the cache off leaves the stored results alone too
        h.submit("n_4", media, sub_index=0, mode="thorough", force=True)
        h.wait_state("n_4", "done")
        assert {f: f.stat().st_mtime_ns for f in cache.iterdir()} == stored  # untouched


def test_control_cache_toggle_overrides_config(env):
    from vlcsubsync.config import Config

    media = make_media(env)
    cfg = {"c": Config()}
    runner = FakeRunner()
    cache = env.tmp / "cache" / "results"
    with Harness(env, runner, config_loader=lambda: cfg["c"]) as h:
        P.write_kv(env.queue / P.CONTROL_FILE, {"auto": 1, "sync_now": 0, "cache": "off"})
        h.submit("t_1", media, sub_index=0)
        h.wait_state("t_1", "done")
        h.submit("t_2", media, sub_index=0)
        h.wait_state("t_2", "done")
        assert len(runner.calls) == 2 and not list(cache.glob("*.meta"))
        # the VLC toggle turned back on wins over cache=off in config.ini
        cfg["c"] = Config(cache=False)
        P.write_kv(env.queue / P.CONTROL_FILE, {"auto": 1, "sync_now": 0, "cache": "on"})
        h.submit("t_3", media, sub_index=0)
        h.wait_state("t_3", "done")
        h.submit("t_4", media, sub_index=0)
        h.wait_state("t_4", "done")
        assert len(runner.calls) == 3  # t_4 came from the cache


def test_heartbeat_reports_config_cache(env):
    from vlcsubsync.config import Config

    cfg = {"c": Config()}
    with Harness(env, FakeRunner(), config_loader=lambda: cfg["c"]):
        wait_for(lambda: (hb := P.read_heartbeat(env.queue)) and hb.cache is True)
        cfg["c"] = Config(cache=False)
        wait_for(lambda: (hb := P.read_heartbeat(env.queue)) and hb.cache is False)
    assert P.Heartbeat.from_dict({"time": "1", "pid": "2", "version": "x"}).cache is None


def test_clear_cache_command_from_vlc(env):
    media = make_media(env)
    runner = FakeRunner()
    cache = env.tmp / "cache" / "results"
    with Harness(env, runner) as h:
        h.submit("x_1", media, sub_index=0)
        h.wait_state("x_1", "done")
        wait_for(lambda: len(list(cache.glob("*.meta"))) == 1)
        P.write_kv(env.queue / P.CLEAR_CACHE_FILE, {"time": 1})
        wait_for(lambda: not (env.queue / P.CLEAR_CACHE_FILE).exists())
        wait_for(lambda: not cache.exists())
        h.submit("x_2", media, sub_index=0)
        h.wait_state("x_2", "done")
        assert len(runner.calls) == 2  # synced again


def test_control_cache_invalid_value_falls_back_to_config(env, tmp_path):
    from vlcsubsync.config import Config

    q = tmp_path / "q"
    q.mkdir()
    P.write_kv(q / P.CONTROL_FILE, {"cache": "maybe"})
    assert D.Daemon.cache_enabled(q, Config(cache=False)) is False
    assert D.Daemon.cache_enabled(q, Config()) is True
    P.write_kv(q / P.CONTROL_FILE, {"cache": "0"})
    assert D.Daemon.cache_enabled(q, Config()) is False
    assert D.Daemon.cache_enabled(tmp_path / "none", SimpleNamespace()) is True


def test_heartbeat_cache_when_config_fails(env):
    def broken():
        raise RuntimeError("bad config")

    with Harness(env, FakeRunner(), config_loader=broken):
        wait_for(lambda: (hb := P.read_heartbeat(env.queue)) and hb.cache is True)
    assert "cache" not in P.Heartbeat(time=1, pid=2, version="x").to_dict()


def test_poll_commands_clears_once_and_retries_locked_file(env, monkeypatch):
    q1, q2 = env.tmp / "q1", env.tmp / "q2"
    d = D.Daemon(
        [q1, q2],
        use_default_queues=False,
        runner=FakeRunner(),
        cache_dir=env.tmp / "c",
        lock_path=env.tmp / "l",
    )
    d.scan_queue_dirs()
    (env.tmp / "c").mkdir()
    (env.tmp / "c" / "k.meta").write_text("file=k.srt\n")
    calls = []
    monkeypatch.setattr(D, "clear_results_cache", lambda c: calls.append(c) or (1, 0))
    for q in (q1, q2):
        P.write_kv(q / P.CLEAR_CACHE_FILE, {"time": 1})
    assert d.poll_commands() == 1 and len(calls) == 1  # both asked: one clear
    assert d.poll_commands() == 0 and len(calls) == 1
    # a locked file (Windows) is taken on a later poll
    P.write_kv(q1 / P.CLEAR_CACHE_FILE, {"time": 1})
    real_unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, *a: (_ for _ in ()).throw(PermissionError()))
    assert d.poll_commands() == 0 and (q1 / P.CLEAR_CACHE_FILE).exists()
    monkeypatch.setattr(Path, "unlink", real_unlink)
    assert d.poll_commands() == 1 and len(calls) == 2


def test_clear_cache_file_present_at_start_is_handled(env):
    cache = env.tmp / "cache" / "results"
    cache.mkdir(parents=True)
    (cache / "k.meta").write_text("file=k.srt\n")
    (env.queue).mkdir(parents=True)
    P.write_kv(env.queue / P.CLEAR_CACHE_FILE, {"time": 1})
    with Harness(env, FakeRunner()):
        wait_for(lambda: not cache.exists())
    assert not (env.queue / P.CLEAR_CACHE_FILE).exists()


def test_cache_entry_deleted_before_copy_resyncs(env, monkeypatch):
    """`clear-cache` between the lookup and the copy: the job syncs again."""
    media = make_media(env)
    runner = FakeRunner()
    gone = env.tmp / "gone.srt"
    monkeypatch.setattr(
        D.Daemon, "_cached_result", lambda self, *a: (gone, {"applied": "1", "file": "x"})
    )
    with Harness(env, runner) as h:
        h.submit("g_1", media, sub_index=0)
        st = h.wait_state("g_1", "done", "error")
        assert st.state == "done" and len(runner.calls) == 1


def test_clear_results_cache(env):
    d = env.tmp / "cache" / "results"
    assert D.clear_results_cache(d) == (0, 0)  # no cache yet
    d.mkdir(parents=True)
    for k in ("a", "b"):
        (d / f"{k}.meta").write_text("file=x.srt\n")
        (d / f"{k}.srt").write_text("1\n")
    assert D.clear_results_cache(d) == (2, 0)
    assert not d.exists()


def test_cache_key_includes_mode(env):
    from vlcsubsync.config import Config

    media = make_media(env)
    d = D.Daemon(
        [env.queue], use_default_queues=False, runner=FakeRunner(),
        resolver=external_resolver, cache_dir=env.tmp / "c",
        lock_path=env.tmp / "state" / "daemon.lock",
    )  # fmt: skip
    src = D.ResolvedSource("embedded", index=0)

    def key(cfg_mode="fast", req_mode=""):
        job = D._Job(P.Request(id="k", media=media, sub_index=0, mode=req_mode), env.queue)
        return d.cache_key(job, src, Config(mode=cfg_mode))

    keys = {m: key(m) for m in ("fast", "thorough", "exhaustive")}
    assert len(set(keys.values())) == 3
    # the request's mode wins over the config's; an unknown config mode means fast
    assert key("fast", "exhaustive") == keys["exhaustive"]
    assert key("bogus") == keys["fast"]
    # lookup order: most thorough first, never a less thorough result
    job = D._Job(P.Request(id="k", media=media, sub_index=0, mode="thorough"), env.queue)
    assert d.cache_lookup_keys(job, src, Config()) == [
        ("exhaustive", keys["exhaustive"]),
        ("thorough", keys["thorough"]),
    ]


def test_request_mode_reaches_runner_and_cache(env):
    from vlcsubsync.config import Config

    media = make_media(env)
    runner = FakeRunner()
    with Harness(env, runner) as h:
        h.daemon.config_loader = lambda: Config(mode="fast")
        h.submit("m_1", media, sub_index=0)
        h.wait_state("m_1", "done")
        assert runner.calls[-1].config.mode == "fast"
        # an exhaustive request does not reuse the fast result
        h.submit("m_2", media, sub_index=0, mode="exhaustive")
        h.wait_state("m_2", "done")
        assert len(runner.calls) == 2
        assert runner.calls[-1].config.mode == "exhaustive"
        # ... but a later fast or thorough request reuses the exhaustive one
        h.submit("m_3", media, sub_index=0, mode="thorough")
        h.wait_state("m_3", "done")
        h.submit("m_4", media, sub_index=0)
        h.wait_state("m_4", "done")
        assert len(runner.calls) == 2
        # a thorough result does not satisfy an exhaustive request
        h.submit("m_5", media, sub_index=1, mode="thorough")
        h.wait_state("m_5", "done")
        h.submit("m_6", media, sub_index=1, mode="exhaustive")
        h.wait_state("m_6", "done")
        assert [c.config.mode for c in runner.calls[2:]] == ["thorough", "exhaustive"]


def test_unapplied_result_not_served_across_modes(env):
    """An unapplied exhaustive result (e.g. Whisper windows lost to CUDA OOM, then the
    VAD fallback) must not block a fast sync, but still answers exhaustive requests."""
    from vlcsubsync.config import Config

    media = make_media(env)
    runner = FakeRunner(applied=False)
    with Harness(env, runner) as h:
        h.daemon.config_loader = lambda: Config(mode="fast")
        h.submit("u_1", media, sub_index=0, mode="exhaustive")
        assert h.wait_state("u_1", "done").applied is False
        # same mode: the cached unapplied result is reused (hopeless work not redone)
        h.submit("u_2", media, sub_index=0, mode="exhaustive")
        assert h.wait_state("u_2", "done").applied is False
        assert len(runner.calls) == 1
        # fast and thorough: not answered by the unapplied exhaustive result
        runner.applied = True
        h.submit("u_3", media, sub_index=0)
        assert h.wait_state("u_3", "done").applied is True
        assert [c.config.mode for c in runner.calls] == ["exhaustive", "fast"]
        h.submit("u_4", media, sub_index=0, mode="thorough")
        h.wait_state("u_4", "done")
        assert [c.config.mode for c in runner.calls][-1] == "thorough"
        assert len(runner.calls) == 3
        # an applied exhaustive result does answer the cheaper modes
        h.submit("u_5", media, sub_index=1, mode="exhaustive")
        h.wait_state("u_5", "done")
        h.submit("u_6", media, sub_index=1)
        assert h.wait_state("u_6", "done").applied is True
        assert len(runner.calls) == 4


def test_cache_only_request_answers_hits_and_misses_without_syncing(env):
    """The intf's probe while it waits after a file opens: an applied cached result
    is answered at once, anything else is a "miss"; nothing is ever synced or stored."""
    media = make_media(env)
    runner = FakeRunner(block=True)
    with Harness(env, runner) as h:
        # miss: never queued, so it is answered even while the worker is busy
        other = make_media(env, "other.mkv")
        h.submit("p_busy", other, sub_index=0)
        assert runner.started.wait(5)
        h.submit("p_1", media, sub_index=0, cache_only=True)
        st = h.wait_state("p_1", "miss")
        assert st.output is None
        runner.release.set()
        h.wait_state("p_busy", "done")
        assert len(runner.calls) == 1
        # an applied result: the probe gets it, like a cache hit
        h.submit("p_2", media, sub_index=0)
        h.wait_state("p_2", "done")
        h.submit("p_3", media, sub_index=0, cache_only=True)
        st = h.wait_state("p_3", "done")
        assert st.applied
        assert Path(st.output) == env.queue / "out" / "p_3.srt"
        assert len(runner.calls) == 2
        # an unapplied result is a miss (the normal request then reuses it)
        runner.applied = False
        h.submit("p_4", media, sub_index=1)
        assert h.wait_state("p_4", "done").applied is False
        h.submit("p_5", media, sub_index=1, cache_only=True)
        h.wait_state("p_5", "miss")
        # cache off, or a file that is gone: a miss as well
        h.daemon.config_loader = lambda: SimpleNamespace(
            model_en="base.en", model_multi="base", cache=False
        )
        h.submit("p_6", media, sub_index=0, cache_only=True)
        h.wait_state("p_6", "miss")
        h.submit("p_7", str(env.media_dir / "gone.mkv"), sub_index=0, cache_only=True)
        h.wait_state("p_7", "miss")
        assert len(runner.calls) == 3


def test_forced_resync_wins_over_other_modes(env):
    """A forced fast re-sync replaces an older exhaustive result for later opens."""
    from vlcsubsync.config import Config

    media = make_media(env)
    runner = FakeRunner()
    cache = env.tmp / "cache" / "results"
    with Harness(env, runner) as h:
        h.daemon.config_loader = lambda: Config(mode="fast")
        h.submit("f_1", media, sub_index=0, mode="exhaustive")
        h.wait_state("f_1", "done")
        wait_for(lambda: len(list(cache.glob("*.meta"))) == 1)  # stored after "done"
        # user clicks "Sync now" (force=1) in fast mode with a different result
        runner.applied = False
        h.submit("f_2", media, sub_index=0, force=True)
        assert h.wait_state("f_2", "done").applied is False
        assert len(runner.calls) == 2

        # only the forced fast result is left; the next (fast) open gets it
        # (the cache is updated right after "done" is written)
        def only_forced_entry_left():
            metas = [P.read_kv(m) for m in cache.glob("*.meta")]
            return len(metas) == 1 and metas[0].get("applied") == "0"

        wait_for(only_forced_entry_left)
        assert len(list(cache.glob("*.srt"))) == 1
        h.submit("f_3", media, sub_index=0)
        assert h.wait_state("f_3", "done").applied is False
        assert len(runner.calls) == 2
        # an exhaustive request now runs again (its old entry is gone)
        h.submit("f_4", media, sub_index=0, mode="exhaustive")
        h.wait_state("f_4", "done")
        assert len(runner.calls) == 3
        # a non-forced run does not drop other modes' entries
        wait_for(lambda: len(list(cache.glob("*.meta"))) == 2)  # stored after "done"


def test_stale_lock_is_taken_over(env):
    lock = env.tmp / "state" / "daemon.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("999999\n")  # dead pid, nobody holds the OS lock
    assert D.daemon_running_pid(lock) is None
    il = D.InstanceLock(lock)
    assert il.acquire()
    assert D.InstanceLock.read_pid(lock) == os.getpid()
    il.release()


def test_live_lock_blocks_second_instance(env):
    lock = env.tmp / "state" / "daemon.lock"
    first = D.InstanceLock(lock)
    assert first.acquire()
    try:
        assert D.daemon_running_pid(lock) == os.getpid()
        d = D.Daemon([env.queue], use_default_queues=False, runner=FakeRunner(), lock_path=lock)
        assert d.run() == D.ALREADY_RUNNING
    finally:
        first.release()
    second = D.InstanceLock(lock)
    assert second.acquire()
    second.release()


def test_housekeeping_removes_old_files(env):
    d = D.Daemon(
        [env.queue],
        use_default_queues=False,
        runner=FakeRunner(),
        cache_dir=env.tmp / "cache",
    )
    d.scan_queue_dirs()
    old = time.time() - 8 * 86400
    files = {
        "old_status": env.queue / "jobs" / "a.status",
        "old_out": env.queue / "out" / "a.srt",
        "new_out": env.queue / "out" / "b.srt",
        "old_cache": env.tmp / "cache" / "k.meta",
        "old_tmp": env.queue / "jobs" / ".x.status.abc.tmp",
    }
    (env.tmp / "cache").mkdir()
    for p in files.values():
        p.write_text("x")
    for key in ("old_status", "old_out", "old_cache"):
        os.utime(files[key], (old, old))
    t = time.time() - 7200
    os.utime(files["old_tmp"], (t, t))
    assert d.housekeeping() == 4
    assert files["new_out"].exists()
    assert not files["old_out"].exists()


def test_scan_queue_dirs_creates_layout(tmp_path, monkeypatch):
    vlc_data = tmp_path / "vlcdata"
    vlc_data.mkdir()
    absent = tmp_path / "novlc" / "subsync"
    monkeypatch.setenv(
        "VLC_SUBSYNC_QUEUE_DIRS", os.pathsep.join([str(vlc_data / "subsync"), str(absent)])
    )
    d = D.Daemon(runner=FakeRunner())
    found = d.scan_queue_dirs()
    assert found == [vlc_data / "subsync"]
    for sub in ("requests", "jobs", "out"):
        assert (vlc_data / "subsync" / sub).is_dir()
    assert not absent.exists()


def test_default_queue_dirs_per_platform(tmp_path):
    home = tmp_path
    linux = D.default_queue_dirs("linux", home, env={})
    assert linux == [
        home / ".local/share/vlc/subsync",
        home / "snap/vlc/current/.local/share/vlc/subsync",
        home / ".var/app/org.videolan.VLC/data/vlc/subsync",
    ]
    assert D.default_queue_dirs("darwin", home, env={}) == [
        home / "Library/Application Support/org.videolan.vlc/subsync"
    ]
    assert D.default_queue_dirs("win32", home, env={"APPDATA": str(tmp_path / "AD")}) == [
        tmp_path / "AD" / "vlc" / "subsync"
    ]
    assert D.default_queue_dirs("linux", home, env={"XDG_DATA_HOME": "/x"})[0] == Path(
        "/x/vlc/subsync"
    )


# ------------------------------------------------------------------ source resolution


def test_resolve_explicit_sub_path_wins(tmp_path):
    sub = tmp_path / "x.srt"
    sub.write_text("")
    src = D.resolve_source(
        "/m.mkv", 0, str(sub), count_embedded=lambda m: 3, find_sidecars=lambda m: []
    )
    assert src == D.ResolvedSource("external", path=str(sub))
    with pytest.raises(D.JobError):
        D.resolve_source("/m.mkv", 0, str(tmp_path / "nope.srt"))


def test_resolve_embedded_then_sidecars():
    kw = dict(
        count_embedded=lambda m: 2,
        find_sidecars=lambda m: ["/a.srt", "/a.en.srt"],
        subtitles_near=lambda m: [],
        open_in_vlc=lambda m, c: None,
    )
    assert D.resolve_source("/m", 0, **kw) == D.ResolvedSource("embedded", index=0)
    assert D.resolve_source("/m", 1, **kw) == D.ResolvedSource("embedded", index=1)
    assert D.resolve_source("/m", 2, **kw) == D.ResolvedSource("external", path="/a.srt")
    assert D.resolve_source("/m", 3, **kw) == D.ResolvedSource("external", path="/a.en.srt")
    with pytest.raises(D.JobError, match="Can't find the file of subtitle track 5"):
        D.resolve_source("/m", 4, **kw)
    with pytest.raises(D.JobError, match="No subtitle"):
        D.resolve_source("/m", None, **kw)


def report_layout(tmp_path: Path, *names: str) -> str:
    """The bug report's release-pack layout: Movie.mp4 and differently named files."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    media = tmp_path / "Movie.mp4"
    media.write_bytes(b"")
    for name in names:
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("1\n00:00:01,000 --> 00:00:02,000\nx\n", encoding="utf-8")
    return str(media)


def resolve(media, sub_index, *, opened=None, sidecars=(), n_embedded=0, **kw):
    """resolve_source with the media probe faked and VLC's open files given."""
    calls = []

    def open_in_vlc(m, candidates):
        calls.append(list(candidates))
        return opened

    src = D.resolve_source(
        media,
        sub_index,
        count_embedded=lambda m: n_embedded,
        find_sidecars=lambda m: list(sidecars),
        open_in_vlc=open_in_vlc,
        exclude_dirs=kw.pop("exclude_dirs", ()),
        **kw,
    )
    return src, calls


def test_resolve_hand_added_file_is_the_one_vlc_has_open(tmp_path):
    # bug report: Movie.mp4 without embedded subs, Subs/3_English.srt added by hand
    media = report_layout(
        tmp_path, "Subs/2_English.srt", "Subs/3_English.srt", "Subs/8_Spanish.srt"
    )
    added = str(tmp_path / "Subs" / "3_English.srt")
    src, calls = resolve(media, 0, sub_count=1, opened=[added])
    assert src == D.ResolvedSource("external", path=added)
    # VLC's process is checked for every subtitle file near the video (Windows needs that)
    assert sorted(os.path.basename(c) for c in calls[0]) == [
        "2_English.srt",
        "3_English.srt",
        "8_Spanish.srt",
    ]
    # an intf that doesn't send sub_count gets the same answer
    assert resolve(media, 0, opened=[added])[0].path == added


def test_resolve_hand_added_file_anywhere(tmp_path):
    # Linux/macOS list all of VLC's files, so a file from another folder is found too
    media = report_layout(tmp_path / "v", "Subs/2_English.srt")
    elsewhere = report_layout(tmp_path / "dl", "English.srt")
    other = str(Path(elsewhere).with_name("English.srt"))
    assert resolve(media, 0, sub_count=1, opened=[other])[0].path == other


def test_resolve_without_vlc_info_takes_only_an_unambiguous_file(tmp_path):
    media = report_layout(
        tmp_path, "Subs/2_English.srt", "Subs/3_English.srt", "Subs/8_Spanish.srt"
    )
    with pytest.raises(D.JobError) as e:
        resolve(media, 0, sub_count=1, opened=None)
    msg = str(e.value)
    assert "Can't tell which file subtitle track 1 is" in msg
    assert "2_English.srt, 3_English.srt, 8_Spanish.srt" in msg
    assert 'Name it "Movie.srt", keep it next to the video and reopen the video' in msg

    single = report_layout(tmp_path / "one", "English.srt")
    one = str(Path(single).with_name("English.srt"))
    # the CLI numbers the one file that isn't a sidecar after them
    assert resolve(single, 0, opened=None, assume_sidecars_first=True)[0].path == one
    # an older intf (no counts): VLC's order and files are unknown
    with pytest.raises(D.JobError, match=r"track 1 is\. .*Possible files: English"):
        resolve(single, 0, opened=None)
    # VLC is playing but the OS can't say which files it has open: the only file near
    # the video may not be the one the user added from elsewhere
    with pytest.raises(D.JobError, match=r"track 1 is\. .*Possible files: English"):
        resolve(single, 0, sub_count=1, opened=None)
    # the CLI: one file beyond the sidecars
    en = str(Path(single).with_name("Movie.en.srt"))
    assert resolve(single, 1, sidecars=[en], opened=None, assume_sidecars_first=True)[0].path == one
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 2 is"):
        resolve(single, 1, sidecars=[en], opened=None)
    assert resolve(single, 0, sidecars=[en], sub_count=2, opened=None)[0].path == en
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 2 is"):
        resolve(single, 1, sidecars=[en], sub_count=2, opened=None)

    empty = report_layout(tmp_path / "none")
    with pytest.raises(D.JobError, match="Can't find the file of subtitle track 1"):
        resolve(empty, 0, sub_count=1, opened=None)


def test_resolve_sidecars_then_hand_added_file(tmp_path):
    # the report's related case: sidecars exist and the user adds another file while
    # the video plays; VLC lists it after them
    media = report_layout(tmp_path, "Movie.en.srt", "Subs/2_English.srt", "Subs/3_English.srt")
    en = str(tmp_path / "Movie.en.srt")
    added = str(tmp_path / "Subs" / "2_English.srt")
    kw = dict(sub_count=2, sub_added=1, sidecars=[en], opened=[added, en])
    assert resolve(media, 0, **kw)[0].path == en
    assert resolve(media, 1, **kw)[0].path == added
    # with embedded tracks before them
    kw = dict(kw, sub_count=3, n_embedded=1)
    assert resolve(media, 0, **kw)[0] == D.ResolvedSource("embedded", index=0)
    assert resolve(media, 1, **kw)[0].path == en
    assert resolve(media, 2, **kw)[0].path == added
    # unknown when it was added (the extension, an older intf): only the sidecar is sure
    kw = dict(sub_count=2, sidecars=[en], opened=[added, en])
    assert resolve(media, 0, **kw)[0].path == en
    with pytest.raises(D.JobError, match=r"track 2 is\..*files: 2_English.srt, Movie.en.srt$"):
        resolve(media, 1, **kw)


def test_resolve_file_given_at_startup_comes_before_the_sidecars(tmp_path):
    # --sub-file, the Open dialog's subtitle file, or a file added during an earlier play
    # of the same playlist item: VLC lists it first (and selects it)
    media = report_layout(tmp_path, "Movie.srt", "Added.srt", "Later.srt")
    side, added = str(tmp_path / "Movie.srt"), str(tmp_path / "Added.srt")
    kw = dict(sub_count=2, sub_added=0, sidecars=[side], opened=[side, added])
    assert resolve(media, 0, **kw)[0].path == added
    assert resolve(media, 1, **kw)[0].path == side
    # ... and another file added during this play: which of the two is which is unknown
    later = str(tmp_path / "Later.srt")
    kw = dict(sub_count=3, sub_added=1, sidecars=[side], opened=[added, side, later])
    assert resolve(media, 1, **kw)[0].path == side
    for sub in (0, 2):
        with pytest.raises(D.JobError, match="Can't tell which file"):
            resolve(media, sub, **kw)


def test_resolve_tracks_without_a_file_we_see(tmp_path):
    media = report_layout(tmp_path, "Movie.srt", "Added.srt")
    side, added = str(tmp_path / "Movie.srt"), str(tmp_path / "Added.srt")
    out = tmp_path / "q" / "out"
    out.mkdir(parents=True)
    synced = str(out / "1_1.srt")
    # the video plays again after a sync: VLC reloads our synced copy first, and the
    # intf can't tell it is ours. Track 1 (the copy) is synced from the sidecar as before.
    kw = dict(sub_count=2, sub_added=0, sidecars=[side], opened=[synced, side], exclude_dirs=[out])
    assert resolve(media, 0, **kw)[0].path == side
    with pytest.raises(D.JobError, match="Can't find the file of subtitle track 2"):
        resolve(media, 1, **kw)
    # closed captions show up after the video opened, without a file
    kw = dict(sub_count=2, sub_added=1, sidecars=[side], opened=[side])
    assert resolve(media, 0, **kw)[0].path == side
    with pytest.raises(D.JobError, match="Can't find the file of subtitle track 2"):
        resolve(media, 1, **kw)
    # ... and a file given at startup: the captions are not that file
    kw = dict(sub_count=3, sub_added=1, sidecars=[side], opened=[added, side])
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 3"):
        resolve(media, 2, **kw)


def test_resolve_files_vlc_loads_that_find_sidecars_does_not(tmp_path):
    # VLC sorts "Movie.smi" or "Movie - Spanish.srt" among its sidecars: don't place them
    media = report_layout(tmp_path, "Movie.smi", "Movie.srt", "Movie - Spanish.srt")
    smi, srt = str(tmp_path / "Movie.smi"), str(tmp_path / "Movie.srt")
    kw = dict(sub_count=2, sub_added=0, sidecars=[srt], opened=[smi, srt])
    assert resolve(media, 0, **kw)[0].path == srt  # what SubSync did before
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 2"):
        resolve(media, 1, **kw)
    spanish = str(tmp_path / "Movie - Spanish.srt")
    with pytest.raises(D.JobError, match="Can't tell"):
        resolve(media, 1, sub_count=2, sub_added=1, sidecars=[srt], opened=[srt, spanish])
    # alone it is the only file
    assert resolve(media, 0, sub_count=1, sub_added=0, opened=[spanish])[0].path == spanish


def test_resolve_vobsub_sidecar_is_one_track(tmp_path):
    # find_sidecars returns Movie.sub; VLC loads Movie.idx and has both open
    media = report_layout(tmp_path, "Movie.idx", "Movie.sub", "Other.srt")
    idx, sub = str(tmp_path / "Movie.idx"), str(tmp_path / "Movie.sub")
    other = str(tmp_path / "Other.srt")
    kw = dict(sub_count=2, sub_added=1, sidecars=[sub], opened=[idx, sub, other])
    assert resolve(media, 0, **kw)[0].path == sub
    assert resolve(media, 1, **kw)[0].path == other


def test_resolve_sidecar_vlc_did_not_load_is_skipped(tmp_path):
    # find_sidecars also looks in Sub/, which VLC doesn't: without the check, track 1
    # (Movie.en.srt) would be synced from Sub/Movie.srt
    media = report_layout(tmp_path, "Sub/Movie.srt", "Movie.en.srt")
    wrong = str(tmp_path / "Sub" / "Movie.srt")
    en = str(tmp_path / "Movie.en.srt")
    src, _ = resolve(media, 0, sub_count=1, sidecars=[wrong, en], opened=[en])
    assert src.path == en


def test_resolve_fast_path_does_not_ask_the_os(tmp_path):
    media = report_layout(tmp_path, "Movie.srt", "Other.srt")
    side = str(tmp_path / "Movie.srt")
    for count, added in ((None, None), (1, None), (1, 0)):
        src, calls = resolve(media, 0, sub_count=count, sub_added=added, sidecars=[side], opened=[])
        assert src.path == side and calls == []
    # with two sidecars their order matters: the helper checks them against VLC's files
    media = report_layout(tmp_path / "two", "Movie.srt", "Movie.en.srt")
    sidecars = [str(tmp_path / "two" / n) for n in ("Movie.srt", "Movie.en.srt")]
    src, calls = resolve(media, 1, sub_count=2, sub_added=0, sidecars=sidecars, opened=sidecars)
    assert src.path == sidecars[1] and calls


def test_resolve_added_track_is_not_a_sidecar_vlc_skipped(tmp_path):
    # as many tracks as sidecars, but one was added by hand: VLC didn't load Sub/Movie.srt
    media = report_layout(tmp_path, "Sub/Movie.srt", "Other.srt")
    other = str(tmp_path / "Other.srt")
    src, calls = resolve(
        media, 0, sub_count=1, sub_added=1, sidecars=[str(tmp_path / "Sub" / "Movie.srt")],
        opened=[other],
    )  # fmt: skip
    assert src.path == other and calls


def test_resolve_two_hand_added_files_are_ambiguous(tmp_path):
    media = report_layout(tmp_path, "Subs/2_English.srt", "Subs/3_English.srt")
    a, b = (str(tmp_path / "Subs" / n) for n in ("2_English.srt", "3_English.srt"))
    for sub in (0, 1):
        with pytest.raises(D.JobError, match=r"Possible files: 2_English.srt, 3_English.srt$"):
            resolve(media, sub, sub_count=2, opened=[a, b])


def test_resolve_cant_tell_keeps_its_advice_when_shortened(tmp_path):
    # release-style names: the status keeps only the start of a long message
    stem = "The.Show.S01E02.1080p.WEB-DL.DDP5.1.H.264-GROUP"
    media = tmp_path / f"{stem}.mkv"
    media.write_bytes(b"")
    side = tmp_path / f"{stem}.en.srt"
    added = [tmp_path / f"The Show - S01E02 - English ({n}).srt" for n in ("forced", "SDH")]
    for f in (side, *added):
        f.write_text("", encoding="utf-8")
    opened = [str(side), *map(str, added)]
    with pytest.raises(D.JobError) as e:
        resolve(str(media), 1, sub_count=3, sub_added=2, sidecars=[str(side)], opened=opened)
    msg = str(e.value)
    assert len(msg) > 240 and "Possible files: The Show - S01E02 - English (forced).srt" in msg
    assert D._short(msg).startswith(
        f'Can\'t tell which file subtitle track 2 is. Name it "{stem}.srt", keep it next to '
        "the video and reopen the video. Possible files: "
    )


def test_resolve_cli_numbers_past_every_file_and_cli_advice(tmp_path):
    # the command line has no video to reopen, and a number past every file is out of range
    media = report_layout(tmp_path, "Movie.srt", "Movie.en.srt")
    sidecars = [str(tmp_path / "Movie.en.srt"), str(tmp_path / "Movie.srt")]

    def cli(sub):
        return resolve(media, sub, sidecars=sidecars, opened=None, assume_sidecars_first=True)

    assert cli(1)[0].path == sidecars[1]
    with pytest.raises(D.JobError, match=r"^Subtitle track 3 not found \(0 embedded, 2 external"):
        cli(2)
    for n in ("other.srt", "other2.srt"):
        (tmp_path / n).write_text("", encoding="utf-8")
    for sub in (2, 3):
        with pytest.raises(D.JobError) as e:
            cli(sub)
        msg = str(e.value)
        assert msg.startswith(f"Can't tell which file subtitle track {sub + 1} is. Use --sub-file")
        assert "reopen" not in msg
    with pytest.raises(D.JobError, match=r"^Subtitle track 5 not found \(0 embedded, 4 external"):
        cli(4)


def test_resolve_ignores_our_synced_copies_and_vobsub_halves(tmp_path):
    media = report_layout(tmp_path, "Subs/2_English.srt", "Subs/Film.idx", "Subs/Film.sub")
    out = tmp_path / "q" / "out"
    out.mkdir(parents=True)
    synced = out / "1728221234_1.srt"
    synced.write_text("", encoding="utf-8")
    added = str(tmp_path / "Subs" / "2_English.srt")
    src, calls = resolve(media, 0, sub_count=1, opened=[str(synced), added], exclude_dirs=[out])
    assert src.path == added
    idx, sub = str(tmp_path / "Subs" / "Film.idx"), str(tmp_path / "Subs" / "Film.sub")
    assert resolve(media, 0, sub_count=1, opened=[sub, idx])[0].path == idx


def test_resolve_counts_tracks_vlc_has_but_we_cannot_see(tmp_path):
    # VLC lists two extra tracks (one from a file the helper can't see): don't guess
    media = report_layout(tmp_path, "Subs/2_English.srt")
    added = str(tmp_path / "Subs" / "2_English.srt")
    with pytest.raises(D.JobError, match=r"track 1 is\. .*Possible files: 2_Eng"):
        resolve(media, 0, sub_count=2, opened=[added])
    with pytest.raises(D.JobError, match="Can't find the file"):
        resolve(media, 0, sub_count=1, opened=[])


def test_daemon_resolver_passes_sub_count_and_output_dirs(env, monkeypatch):
    got = {}

    def fake(media, sub_index, sub_path="", **kw):
        got.update(kw, media=media, sub_index=sub_index)
        return D.ResolvedSource("embedded", index=0)

    monkeypatch.setattr(D, "resolve_source", fake)
    d = D.Daemon([env.queue], use_default_queues=False, runner=FakeRunner())
    d.scan_queue_dirs()
    req = P.Request(
        id="r_1", media="/m.mkv", sub_index=1, sub_count=3, sub_added=1, sub_file="/v/a.srt"
    )
    assert d.resolver(req) == D.ResolvedSource("embedded", index=0)
    assert got["sub_count"] == 3 and got["sub_added"] == 1 and got["sub_index"] == 1
    assert got["sub_file"] == "/v/a.srt"
    assert Path(env.queue) / P.OUT_DIR in [Path(x) for x in got["exclude_dirs"]]


def test_resolve_probe_failure_is_job_error():
    def bad(m):
        raise OSError("cannot open")

    with pytest.raises(D.JobError, match="Cannot read media"):
        D.resolve_source("/m", 0, count_embedded=bad, find_sidecars=lambda m: [])


def test_count_embedded_uses_media_probe(monkeypatch):
    import vlcsubsync.media as media

    monkeypatch.setattr(media, "probe", lambda p: SimpleNamespace(subtitles=[1, 2, 3], audio=[1]))
    assert D.count_embedded_subtitles("/x.mkv") == 3


def test_external_output_keeps_format(env):
    media = make_media(env)
    sub = Path(media).with_suffix(".ass")
    sub.write_text("[Script Info]\n")
    runner = FakeRunner()
    with Harness(env, runner, resolver=lambda r: D.ResolvedSource("external", path=str(sub))) as h:
        h.submit("f_1", media, sub_index=0)
        st = h.wait_state("f_1", "done")
    assert st.output.endswith("f_1.ass")


def test_cache_key_includes_configured_mode(env):
    from vlcsubsync.config import Config

    media = make_media(env)
    d = D.Daemon(
        [env.queue], use_default_queues=False, runner=FakeRunner(),
        resolver=external_resolver, cache_dir=env.tmp / "c",
        lock_path=env.tmp / "state" / "daemon.lock",
    )  # fmt: skip
    src = D.ResolvedSource("embedded", index=0)
    job = D._Job(P.Request(id="k", media=media, sub_index=0), env.queue)
    keys = {m: d.cache_key(job, src, Config(mode=m)) for m in ("fast", "thorough", "exhaustive")}
    assert len(set(keys.values())) == 3
    assert d.cache_key(job, src, Config(mode="bogus")) == keys["fast"]


def test_unlink_retry_survives_a_transient_sharing_violation(tmp_path, monkeypatch):
    target = tmp_path / "x.meta"
    target.write_text("applied=1\n")
    real_unlink = Path.unlink
    calls = []

    def flaky_unlink(self, *a, **kw):
        calls.append(self)
        if len(calls) < 3:
            raise PermissionError(32, "being used by another process")
        return real_unlink(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    D._unlink_retry(target, delay=0)
    assert not target.exists() and len(calls) == 3


def test_resolve_without_counts_does_not_guess_vlcs_order(tmp_path):
    # an older intf sends no counts: a file given when the video opened (Open dialog's
    # subtitle file) is listed before the sidecar, so "the one other file after the
    # sidecars" would be wrong; only the CLI numbers them that way
    media = report_layout(tmp_path, "Movie.srt", "Added.srt")
    side, added = str(tmp_path / "Movie.srt"), str(tmp_path / "Added.srt")
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 2 is"):
        resolve(media, 1, sidecars=[side], opened=[added, side])
    assert resolve(media, 0, sidecars=[side], opened=[added, side])[0].path == side  # as before
    src, _ = resolve(media, 1, sidecars=[side], opened=[added, side], assume_sidecars_first=True)
    assert src.path == added
    # with counts the order is known: the startup file first
    assert (
        resolve(media, 0, sidecars=[side], opened=[added, side], sub_count=2, sub_added=0)[0].path
        == added
    )
    assert (
        resolve(media, 1, sidecars=[side], opened=[added, side], sub_count=2, sub_added=0)[0].path
        == side
    )


def test_resolve_sidecar_vlc_does_not_look_for_is_not_placed_as_one(tmp_path):
    # find_sidecars also looks in Sub/, VLC (by default) only in Subtitles/ and Subs/:
    # VLC has Sub/Movie.srt open because the user added it, after the startup file
    media = report_layout(tmp_path, "Sub/Movie.srt", "English.srt")
    side, startup = str(tmp_path / "Sub" / "Movie.srt"), str(tmp_path / "English.srt")
    for k in (0, 1):  # two files VLC loaded on request: which came first is not known
        with pytest.raises(D.JobError, match=f"Can't tell which file subtitle track {k + 1}"):
            resolve(media, k, sidecars=[side], opened=[startup, side], sub_count=2, sub_added=1)
    # the only file VLC has open
    assert (
        resolve(media, 0, sidecars=[side], opened=[side], sub_count=1, sub_added=1)[0].path == side
    )
    # the fast path doesn't take it for VLC's one track either
    assert (
        resolve(media, 0, sidecars=[side], opened=[startup], sub_count=1, sub_added=0)[0].path
        == startup
    )


def test_in_vlc_sub_folder(tmp_path):
    from vlcsubsync.subtitles import in_vlc_sub_folder

    media = str(tmp_path / "Movie.mp4")
    for name, want in (
        ("Movie.srt", True),
        ("Subs/Movie.srt", True),
        ("subtitles/Movie.srt", True),
        ("Sub/Movie.srt", False),
        ("Subtitle/Movie.srt", False),
        ("Subs/deep/Movie.srt", False),
    ):
        assert in_vlc_sub_folder(media, str(tmp_path / name)) is want, name
    # VLC looks for ./Subs and ./subs: on Linux a SUBS/ folder isn't either of them
    upper = in_vlc_sub_folder(media, str(tmp_path / "SUBS" / "Movie.srt"))
    assert upper is (sys.platform in ("win32", "darwin"))


# ---------------------------------------------------------------- VLC's own sidecar rules


def vlc_settings() -> Autodetect:
    from vlcsubsync import sidecars as S

    return Autodetect(True, 3, S.default_paths(sys.platform == "win32"), "C")


def resolve_vlc(media, sub_index, *, opened, n_embedded=0, **kw):
    """resolve_source with SubSync's copy of VLC's rules, as the daemon runs it."""
    calls = []

    def open_in_vlc(m, candidates):
        calls.append(list(candidates))
        return opened

    kw.setdefault("autodetect", vlc_settings())
    kw.setdefault("sub_file", "")  # the intf sends VLC's sub-file variable
    kw.setdefault("exclude_dirs", ())
    kw.setdefault("count_attached", lambda m: 0)
    if "sub_earlier" in kw:  # this intf leaves closed captions out of its counts
        kw.setdefault("sub_cc", 0)
    src = D.resolve_source(
        media,
        sub_index,
        count_embedded=lambda m: n_embedded,
        open_in_vlc=open_in_vlc,
        **kw,
    )
    return src, calls


def test_resolve_two_sidecars_in_vlcs_order_on_this_os(tmp_path):
    # VLC for Windows lists Movie.es.srt first (its qsort swaps equal items)
    root = tmp_path / "m"
    media = report_layout(root, "Movie.en.srt", "Movie.es.srt")
    en, es = str(root / "Movie.en.srt"), str(root / "Movie.es.srt")
    first, second = (es, en) if sys.platform == "win32" else (en, es)
    for k, want in ((0, first), (1, second)):
        src, calls = resolve_vlc(media, k, sub_count=2, sub_added=0, opened=[en, es])
        assert src.path == want and calls
    # the OS can't tell which files VLC has open: the same order
    src, _ = resolve_vlc(media, 0, sub_count=2, sub_added=0, opened=None)
    assert src.path == first
    # tracks added since the video opened are unknown (the extension's Sync now): one
    # of them may be a sidecar added by hand, which VLC lists last
    for k in (0, 1):
        with pytest.raises(D.JobError, match=f"Can't tell which file subtitle track {k + 1}"):
            resolve_vlc(media, k, sub_count=2, opened=[en, es])


def test_resolve_vlcs_order_puts_subs_first(tmp_path):
    # VLC lists Subs/ files before the video's folder (URI "…/./Subs/…" sorts first);
    # find_sidecars before PR 2 put them last
    root = tmp_path / "m"
    media = report_layout(root, "Movie.en.srt", "Subs/Movie.de.srt")
    en, de = str(root / "Movie.en.srt"), str(root / "Subs" / "Movie.de.srt")
    # macOS reads Subs/ twice (./Subs and ./subs on a case-insensitive disk): VLC lists
    # the file twice; Windows' qsort swaps the two (equal) sidecars back
    count = 3 if sys.platform == "darwin" else 2
    want = en if sys.platform == "win32" else de
    src, _ = resolve_vlc(media, 0, sub_count=count, sub_added=0, opened=[en, de])
    assert os.path.samefile(src.path, want)
    last, _ = resolve_vlc(media, count - 1, sub_count=count, sub_added=0, opened=[en, de])
    assert os.path.samefile(last.path, de if sys.platform == "win32" else en)


def test_resolve_refuses_a_file_vlcs_rules_load_that_subsync_did_not_find(tmp_path, monkeypatch):
    from vlcsubsync import sidecars as S

    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Movie.en.srt", "Weird.srt")
    side, en, weird = (str(root / n) for n in ("Movie.srt", "Movie.en.srt", "Weird.srt"))
    # SubSync's copy of the rules says VLC loads Weird.srt too, but its scan missed it
    monkeypatch.setattr(S.VlcSidecars, "autoloads", lambda self, p: p == weird)
    with pytest.raises(D.JobError, match=r"track 1 is\. .*Possible files: Weird"):
        resolve_vlc(media, 0, sub_count=3, sub_added=0, opened=[side, en, weird])
    # without VLC's settings it keeps the earlier rule: a file that isn't named like the
    # video was given when it opened, and VLC lists those first
    for k, want in ((0, weird), (1, side), (2, en)):
        src, _ = resolve_vlc(
            media, k, sub_count=3, sub_added=0, opened=[side, en, weird], autodetect=Autodetect()
        )
        assert src.path == want
    # ... unless VLC's sub-file is unknown too (an older intf): Movie.en.srt may be the
    # --sub-file, listed first, and Weird.srt a file added during an earlier play
    for k in (0, 1):
        with pytest.raises(D.JobError, match=r"restart VLC first if SubSync was updated"):
            resolve_vlc(
                media, k, sub_count=3, sub_added=0, opened=[side, en, weird],
                autodetect=Autodetect(), sub_file=None,
            )  # fmt: skip


def test_resolve_refuses_a_sidecar_that_appeared_after_the_video_opened(tmp_path):
    # Movie.en.srt was downloaded and added during the play: VLC lists it last
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Movie.en.srt")
    side, en = str(root / "Movie.srt"), str(root / "Movie.en.srt")
    for k in (0, 1):
        with pytest.raises(D.JobError, match="Can't tell which file subtitle track"):
            resolve_vlc(media, k, sub_count=2, sub_added=1, opened=[side, en])


def test_resolve_refuses_when_vlcs_order_is_not_sure(tmp_path, monkeypatch):
    from vlcsubsync import sidecars as S

    root = tmp_path / "m"
    media = report_layout(root, "Movie.en.srt", "Movie.es.srt")
    en, es = str(root / "Movie.en.srt"), str(root / "Movie.es.srt")
    # e.g. a --sub-file whose place among the sidecars changes the order of equal ones
    monkeypatch.setattr(
        S.VlcSidecars,
        "lists",
        lambda self, *a, **kw: S.Orders([(en, es), (es, en)], True, "it depends"),
    )
    with pytest.raises(D.JobError, match=r"Can't tell which file subtitle track 1 is"):
        resolve_vlc(media, 0, sub_count=2, sub_added=0, opened=[en, es])
    # a sort SubSync can't redo: not sure either
    monkeypatch.setattr(
        S.VlcSidecars, "lists", lambda self, *a, **kw: S.Orders([(en, es)], False, "no qsort")
    )
    with pytest.raises(D.JobError, match=r"Can't tell which file subtitle track 1 is"):
        resolve_vlc(media, 0, sub_count=2, sub_added=0, opened=[en, es])


def test_resolve_hand_added_file_with_vlcs_rules(tmp_path):
    # the bug report again, now with VLC's settings: the hand-added file is picked
    root = tmp_path / "m"
    media = report_layout(root, "Subs/2_English.srt", "Subs/3_English.srt")
    added = str(root / "Subs" / "3_English.srt")
    src, _ = resolve_vlc(media, 0, sub_count=1, sub_added=1, opened=[added])
    assert src.path == added


GLIBC_OR_MACOS = sys.platform == "darwin" or (
    sys.platform.startswith("linux") and __import__("platform").libc_ver()[0] == "glibc"
)


@pytest.mark.parametrize(
    "files, listing, late",
    [
        # a dropped .sub is equal to every file in VLC's first sort, so glibc's merge sort
        # depends on every file there (the order an ext4 runner listed them in)
        (
            ["Movie.idx", "Movie.sub", "Movie.ja.srt", "Movie.pt.srt", "Movie.ru.srt"],
            ["Movie.ru.srt", "Movie.sub", "Movie.ja.srt", "Movie.idx", "Movie.mp4", "Movie.pt.srt"],
            "Movie.en.srt",
        ),
        (
            ["Movie.idx", "Movie.sub", "Movie.fr.srt", "Movie.no.srt", "Movie.ru.srt"],
            ["Movie.idx", "Movie.no.srt", "Movie.sub", "Movie.da.srt", "Movie.fr.srt"],
            "Movie.da.srt",
        ),
        # Windows' qsort doesn't keep equal ones in order: one more changes it
        (["Movie.srt", "Movie.pt.srt", "Movie.nl.srt", "Movie.de.srt"], [], "Movie.es.srt"),
    ],
)
def test_resolve_a_file_saved_since_the_video_opened_changes_nothing(
    tmp_path, listed_in, files, listing, late
):
    from vlcsubsync.sidecars import VlcSidecars

    root = tmp_path / "m"
    media = report_layout(root, *files)
    listed_in(listing)
    vlc = VlcSidecars(media, vlc_settings()).paths  # VLC's list as the video opened
    opened = [str(root / n) for n in files]
    report_layout(root, late)  # saved next to the video since, not loaded
    if listing and sys.platform.startswith("linux") and GLIBC_OR_MACOS:
        # with glibc's merge sort it would change the order of the others
        now = VlcSidecars(media, vlc_settings()).paths
        assert [p for p in now if Path(p).name != late] != vlc
    picked = 0
    for k, want in enumerate(vlc):
        try:
            src, _ = resolve_vlc(media, k, sub_count=len(vlc), sub_added=0, opened=opened)
        except D.JobError as e:
            assert "Can't tell which file" in str(e)
            continue
        assert os.path.samefile(src.path, want), k
        picked += 1
    if not listing and sys.platform != "win32":
        assert picked == len(vlc)  # nothing to doubt there


@pytest.mark.skipif(not GLIBC_OR_MACOS, reason="where VLC's two sorts keep equal ones in order")
@pytest.mark.parametrize(
    "files, sub_file, vlc",
    [
        # the --sub-file sorts first: VLC deletes its copy among the sidecars and lists it
        # first (the Open dialog's "Use a subtitle file" sets it too)
        (["Movie.srt", "Movie.en.srt"], "Movie.en.srt", ["Movie.en.srt", "Movie.srt"]),
        # it doesn't: VLC deletes the --sub-file itself and keeps its copy
        (["Movie.en.srt", "Movie.fr.srt"], "Movie.fr.srt", ["Movie.en.srt", "Movie.fr.srt"]),
        (["Movie.en.srt", "Movie.es.srt"], "Zed.srt", ["Movie.en.srt", "Movie.es.srt"]),
        (
            ["Movie.en.srt", "Movie.es.srt"],
            "Extra.srt",
            ["Extra.srt", "Movie.en.srt", "Movie.es.srt"],
        ),
        (
            ["Movie.idx", "Movie.sub", "Movie.en.srt", "Movie.es.srt"],
            "Movie.en.srt",
            ["Movie.en.srt", "Movie.idx", "Movie.es.srt"],
        ),
    ],
)
def test_resolve_with_vlcs_sub_file(tmp_path, listed_in, files, sub_file, vlc):
    root = tmp_path / "m"
    media = report_layout(root, *files, sub_file)
    listed_in(files)
    opened = [str(root / n) for n in dict.fromkeys([*vlc, *files]) if n != "Zed.srt"]
    for k, want in enumerate(vlc):
        src, _ = resolve_vlc(
            media, k, sub_count=len(vlc), sub_added=0, opened=opened, sub_file=str(root / sub_file)
        )
        assert Path(src.path).name == want, k
    # an older intf doesn't send it: the sidecar may be the --sub-file, or not
    if files[:2] == ["Movie.srt", "Movie.en.srt"]:
        for k in (0, 1):
            with pytest.raises(D.JobError, match="Can't tell which file"):
                resolve_vlc(media, k, sub_count=2, sub_added=0, opened=opened, sub_file=None)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="VLC sorts with the locale on Linux"
)
def test_resolve_without_vlcs_locale_does_not_take_this_ones(tmp_path):
    # VLC in en_US.UTF-8 lists Movie.de.srt, Movie.EN.srt; the helper may run in C
    root = tmp_path / "m"
    media = report_layout(root, "Movie.EN.srt", "Movie.de.srt")
    opened = [str(root / "Movie.EN.srt"), str(root / "Movie.de.srt")]
    for k in (0, 1):
        with pytest.raises(D.JobError, match="restart VLC first"):
            resolve_vlc(media, k, sub_count=2, sub_added=0, opened=opened, autodetect=Autodetect())
    # where the names' priorities decide the order, the locale doesn't matter
    media = report_layout(root / "p", "Movie.srt", "Movie.EN.srt")
    opened = [str(root / "p" / "Movie.srt"), str(root / "p" / "Movie.EN.srt")]
    src, _ = resolve_vlc(media, 1, sub_count=2, sub_added=0, opened=opened, autodetect=Autodetect())
    assert Path(src.path).name == "Movie.EN.srt"


def test_resolve_without_vlcs_settings_asks_the_os_about_a_single_sidecar(tmp_path):
    # VLC with autodetection off (or fuzzy 4) and --sub-file=Extra.srt: VLC's default
    # rules would load "Movie - English.srt", but this VLC didn't
    root = tmp_path / "m"
    media = report_layout(root, "Movie - English.srt", "Extra.srt")
    extra = str(root / "Extra.srt")
    src, calls = resolve_vlc(
        media, 0, sub_count=1, sub_added=0, opened=[extra], autodetect=Autodetect()
    )
    assert src.path == extra and calls
    # with VLC's settings the copy of its rules is exact: no need to ask
    src, calls = resolve_vlc(media, 0, sub_count=1, sub_added=0, opened=[extra])
    assert Path(src.path).name == "Movie - English.srt" and not calls


def test_resolve_without_vlcs_files_refuses_a_sidecar_vlc_did_not_list(tmp_path):
    # the OS can't tell which files VLC has open, and VLC listed fewer sidecars when the
    # video opened than there are now: Subs/Movie.de.srt was saved (and maybe added) since
    root = tmp_path / "m"
    media = report_layout(root, "Movie.en.srt", "Subs/Movie.de.srt")
    for count, added in ((1, 0), (2, 1)):
        for k in range(count):
            with pytest.raises(D.JobError, match="Can't tell which file"):
                resolve_vlc(media, k, sub_count=count, sub_added=added, opened=None)


IDX_2 = "# VobSub index file, v7\nsize: 720x480\nid: en, index: 0\nid: fr, index: 1\n"


def test_resolve_tracks_without_a_file_come_after_the_sidecars(tmp_path):
    # an MKV's attached subtitles: VLC lists them after the files it loaded, so they
    # don't move the sidecars
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Movie.en.srt")
    side, en = str(root / "Movie.srt"), str(root / "Movie.en.srt")
    intf = {"sub_earlier": 0, "sub_earlier_min": 0, "sub_cc": 0, "count_attached": lambda m: 2}
    for lists_all in (True, False):
        for k, want in ((0, side), (1, en)):
            src, _ = resolve_vlc(
                media, k, sub_count=4, sub_added=0, opened=[side, en], open_lists_all=lists_all,
                **intf,
            )  # fmt: skip
            assert src.path == want
        for k in (2, 3):
            with pytest.raises(D.JobError, match=f"subtitle track {k + 1}"):
                resolve_vlc(
                    media, k, sub_count=4, sub_added=0, opened=[side, en],
                    open_lists_all=lists_all, **intf,
                )  # fmt: skip
    # closed captions: the intf leaves them out of its counts
    for k, want in ((0, side), (1, en)):
        src, _ = resolve_vlc(
            media, k, sub_count=2, sub_added=0, opened=[side, en], **{**intf, "sub_cc": 2}
        )
        assert src.path == want
    # an older intf counts them, and doesn't say what earlier plays added: the extra
    # tracks may as well be files given at startup (an earlier play's Subs/ file VLC
    # loads again as a sidecar too), listed first
    for lists_all in (True, False):
        with pytest.raises(D.JobError, match="Can't tell which file subtitle track 1"):
            resolve_vlc(
                media, 0, sub_count=4, sub_added=0, opened=[side, en], open_lists_all=lists_all
            )


def test_resolve_a_replay_lists_the_earlier_plays_files_first(tmp_path):
    # the playlist item plays again after a sync: VLC loads our synced file first
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt")
    side = str(root / "Movie.srt")
    out = tmp_path / "q" / "out"
    out.mkdir(parents=True)
    synced = out / "123_1.srt"
    synced.write_text("1\n00:00:01,000 --> 00:00:02,000\nx\n", encoding="utf-8")
    for lists_all in (True, False):
        opened = [str(synced), side] if lists_all else [side]  # Windows: candidates only
        src, _ = resolve_vlc(
            media, 1, sub_count=2, sub_added=0, opened=opened, exclude_dirs=[out],
            sub_earlier=1, sub_earlier_min=1, open_lists_all=lists_all,
        )  # fmt: skip
        assert src.path == side
        with pytest.raises(D.JobError, match="subtitle track 1"):  # our own copy
            resolve_vlc(
                media, 0, sub_count=2, sub_added=0, opened=opened, exclude_dirs=[out],
                sub_earlier=1, sub_earlier_min=1, open_lists_all=lists_all,
            )  # fmt: skip
    # where closed captions are counted, it may be one instead: can't tell
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 2"):
        resolve_vlc(
            media, 1, sub_count=2, sub_added=0, opened=[str(synced), side], exclude_dirs=[out],
            sub_earlier=1, sub_earlier_min=0, open_lists_all=True, sub_cc=None,
        )  # fmt: skip
    # the intf leaves them out, and the video has no attached subtitles: it is the copy
    src, _ = resolve_vlc(
        media, 1, sub_count=2, sub_added=0, opened=[str(synced), side], exclude_dirs=[out],
        sub_earlier=1, sub_earlier_min=0, open_lists_all=True,
    )  # fmt: skip
    assert src.path == side
    # a file added by hand during the earlier play: open in VLC, so given at startup
    other = tmp_path / "Downloads" / "Other.srt"
    report_layout(other.parent, other.name)
    for k, want in ((0, str(other)), (1, side)):
        src, _ = resolve_vlc(
            media, k, sub_count=2, sub_added=0, opened=[str(other), side],
            sub_earlier=1, sub_earlier_min=0, open_lists_all=True,
        )  # fmt: skip
        assert src.path == want


@pytest.mark.parametrize("name", ["Movie.srt", "Movie.en.srt", "Subs/Movie.srt"])
def test_resolve_a_sidecar_saved_and_added_while_the_video_plays(tmp_path, name):
    # VLSub's "Download and load", or a downloaded subtitle saved next to the video and
    # dragged into VLC: VLC didn't load it as the video opened, it lists it as added
    root = tmp_path / "m"
    media = report_layout(root, name)
    path = str(root / name)
    src, _ = resolve_vlc(
        media, 0, sub_count=1, sub_added=1, opened=[path], sub_earlier=0, sub_earlier_min=0
    )
    assert os.path.samefile(src.path, path)
    # with a sidecar VLC loaded as the video opened, either can be the added one
    report_layout(root, "Movie.fr.srt")
    fr = str(root / "Movie.fr.srt")
    if name.startswith("Subs/") and sys.platform == "darwin":
        # VLC for macOS finds a Subs/ file as subs/ too: there as the video opened it
        # would have been two tracks, so it is the one added
        for k, want in ((0, fr), (1, path)):
            src, _ = resolve_vlc(media, k, sub_count=2, sub_added=1, opened=[fr, path])
            assert os.path.samefile(src.path, want)
        return
    for k in (0, 1):
        with pytest.raises(D.JobError, match=f"Can't tell which file subtitle track {k + 1}"):
            resolve_vlc(media, k, sub_count=2, sub_added=1, opened=[fr, path])


@pytest.mark.skipif(sys.platform == "win32", reason="needs a symlink")
def test_resolve_a_subs_file_found_twice_saved_and_added(tmp_path):
    # VLC for macOS scans ./Subs and ./subs, the same folder on its file system, so a
    # Subs/ file is two of its sidecars. Saved and added during playback it is one
    # track; a subs -> Subs symlink gives the same two paths elsewhere
    root = tmp_path / "m"
    media = report_layout(root, "Subs/Movie.srt")
    if not (root / "subs").exists():
        (root / "subs").symlink_to("Subs", target_is_directory=True)
    path = str(root / "Subs" / "Movie.srt")
    src, _ = resolve_vlc(
        media, 0, sub_count=1, sub_added=1, opened=[path], sub_earlier=0, sub_earlier_min=0
    )
    assert os.path.samefile(src.path, path)
    # with Movie.fr.srt loaded as the video opened: there then, the Subs/ file would
    # have been two tracks, so it is the one added
    report_layout(root, "Movie.fr.srt")
    fr = str(root / "Movie.fr.srt")
    for k, want in ((0, fr), (1, path)):
        src, _ = resolve_vlc(media, k, sub_count=2, sub_added=1, opened=[fr, path])
        assert os.path.samefile(src.path, want)


def test_resolve_a_sidecar_saved_and_added_on_a_replay_is_not_guessed(tmp_path):
    # an earlier play's synced file first, then Movie.srt; Movie.en.srt saved and added
    # during this play: VLC lists [synced, Movie.srt, Movie.en.srt], and Movie.en.srt
    # could as well have been there as the video opened, with Movie.srt added
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Movie.en.srt")
    side, en = str(root / "Movie.srt"), str(root / "Movie.en.srt")
    out = tmp_path / "q" / "out"
    out.mkdir(parents=True)
    synced = out / "123_1.srt"
    synced.write_text("1\n00:00:01,000 --> 00:00:02,000\nx\n", encoding="utf-8")
    for k in (1, 2):
        with pytest.raises(D.JobError, match=f"Can't tell which file subtitle track {k + 1}"):
            resolve_vlc(
                media, k, sub_count=3, sub_added=1, opened=[str(synced), side, en],
                exclude_dirs=[out], sub_earlier=1, sub_earlier_min=1,
            )  # fmt: skip


def test_resolve_a_hand_added_file_with_a_sidecar_still_works(tmp_path):
    # the bug report with a sidecar as well, on the first play
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Subs/2_English.srt")
    side, hand = str(root / "Movie.srt"), str(root / "Subs" / "2_English.srt")
    for k, want in ((0, side), (1, hand)):
        src, _ = resolve_vlc(
            media, k, sub_count=2, sub_added=1, opened=[side, hand],
            sub_earlier=0, sub_earlier_min=0,
        )  # fmt: skip
        assert src.path == want
    # Windows, a file from elsewhere: the OS doesn't list it, the sidecar is still sure
    src, _ = resolve_vlc(
        media, 0, sub_count=2, sub_added=1, opened=[side], open_lists_all=False,
        sub_earlier=0, sub_earlier_min=0,
    )  # fmt: skip
    assert src.path == side


def test_resolve_a_vobsub_with_two_languages_is_two_tracks(tmp_path):
    from vlcsubsync.sidecars import VlcSidecars

    root = tmp_path / "m"
    media = report_layout(root, "Movie.en.srt", "Movie.es.srt", "Movie.vob.sub")
    (root / "Movie.vob.idx").write_text(IDX_2, encoding="utf-8")
    files = [str(root / n) for n in ("Movie.en.srt", "Movie.es.srt", "Movie.vob.idx")]
    got = VlcSidecars(media, vlc_settings()).lists()
    assert got.exact and len(got.orders) == 1
    order = got.orders[0]  # VLC's order on this OS, the .idx once per language
    assert len(order) == 4 and order.count(os.path.normpath(files[2])) == 2
    opened = [*files, str(root / "Movie.vob.sub")]
    for k, want in enumerate(order):
        src, _ = resolve_vlc(media, k, sub_count=4, sub_added=0, opened=opened)
        assert os.path.samefile(src.path, want), k


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a case-sensitive file system")
def test_resolve_a_vobsub_vlc_cannot_read_is_not_counted_on(tmp_path):
    # VLC looks for "Movie.sub": with Movie.SUB it doesn't read the .IDX as VobSub
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Movie.en.srt", "Movie.SUB")
    (root / "Movie.IDX").write_text(IDX_2.replace("id: fr, index: 1\n", ""), encoding="utf-8")
    opened = [str(root / n) for n in ("Movie.srt", "Movie.en.srt", "Movie.IDX", "Movie.SUB")]
    for k in (0, 1):
        with pytest.raises(D.JobError, match=f"Can't tell which file subtitle track {k + 1}"):
            resolve_vlc(media, k, sub_count=4, sub_added=0, opened=opened)


def test_resolve_without_vlcs_files_doubts_a_list_that_lost_a_sidecar(tmp_path, monkeypatch):
    # Windows' qsort can put a --sub-file that is a sidecar after its copy: VLC deletes
    # both, and a subtitle saved since could take their place in SubSync's lists
    from vlcsubsync import sidecars as S

    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Movie.en.srt", "Movie.fr.srt", "Movie.ar.srt")
    side, fr, ar = (str(root / n) for n in ("Movie.srt", "Movie.fr.srt", "Movie.ar.srt"))
    monkeypatch.setattr(
        S.VlcSidecars, "lists", lambda self, *a, **kw: S.Orders([(side, fr, ar)], True)
    )
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 3"):
        resolve_vlc(
            media, 2, sub_count=3, sub_added=0, opened=None, sub_file=str(root / "Movie.en.srt")
        )


def _synced_copy(tmp_path):
    out = tmp_path / "q" / "out"
    out.mkdir(parents=True, exist_ok=True)
    synced = out / "123_1.srt"
    synced.write_text("1\n00:00:01,000 --> 00:00:02,000\nx\n", encoding="utf-8")
    return out, str(synced)


def test_resolve_a_replay_after_a_synced_hand_added_file(tmp_path):
    # play 1: a downloaded subtitle dragged in and synced (its copy loaded too). Play 2:
    # VLC lists [Downloads/English.srt, the copy, Movie.srt], and the user picks Movie.srt
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt")
    side = str(root / "Movie.srt")
    hand = tmp_path / "Downloads" / "English.srt"
    report_layout(hand.parent, hand.name)
    out, synced = _synced_copy(tmp_path)
    replay = {"sub_count": 3, "sub_added": 0, "sub_earlier": 2, "sub_earlier_min": 1}
    src, _ = resolve_vlc(
        media, 2, opened=[str(hand), synced, side], exclude_dirs=[out], open_lists_all=True,
        **replay,
    )  # fmt: skip
    assert src.path == side
    # Windows: the OS sees only the files near the video
    src, _ = resolve_vlc(
        media, 2, opened=[side], exclude_dirs=[out], open_lists_all=False, **replay
    )
    assert src.path == side


def test_resolve_a_replay_after_adding_a_subs_file_by_hand(tmp_path):
    # VLC loads Subs/Movie.en.srt, added by hand in play 1, twice in play 2: first as a
    # file given at startup (URI .../Subs/...), then as a sidecar (.../Subs/./...).
    # VLC for Windows only looks in ./subs. VLC for macOS also finds it in ./subs, the
    # same folder on its file system, as a subs -> Subs symlink does elsewhere
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Subs/Movie.en.srt")
    side, en = str(root / "Movie.srt"), str(root / "Subs" / "Movie.en.srt")

    def tracks(n):
        replay = {"sub_count": n, "sub_added": 0, "sub_earlier": 1, "sub_earlier_min": 0}
        got = []
        for k in range(n):
            try:
                src = resolve_vlc(media, k, opened=[en, side], open_lists_all=True, **replay)[0]
                got.append(src.path)
            except D.JobError:
                got.append(None)
        return got

    if sys.platform != "darwin":  # [Subs/Movie.en.srt, Movie.srt, Subs/Movie.en.srt]
        got = tracks(3)
        assert got[:2] == [None, side] and got[2] and os.path.samefile(got[2], en)
    if sys.platform != "win32":  # [Subs/Movie.en.srt, Movie.srt, Subs/..., subs/...]
        if not (root / "subs").exists():
            (root / "subs").symlink_to("Subs", target_is_directory=True)
        got = tracks(4)
        assert got[:2] == [None, side] and all(g and os.path.samefile(g, en) for g in got[2:])


def test_resolve_a_vobsub_given_at_startup_is_a_track_per_language(tmp_path):
    # play 1 added Downloads/Film.idx (2 languages); play 2 lists both, then the sidecars
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt")
    side = str(root / "Movie.srt")
    dl = tmp_path / "Downloads"
    report_layout(dl, "Film.sub")
    (dl / "Film.idx").write_text(IDX_2, encoding="utf-8")
    opened = [str(dl / "Film.idx"), str(dl / "Film.sub"), side]
    # the earlier play's two tracks, or the input-slave option's one file
    for most in (2, 1):
        replay = {"sub_count": 3, "sub_added": 0, "sub_earlier": most, "sub_earlier_min": 0}
        src, _ = resolve_vlc(media, 2, opened=opened, open_lists_all=True, **replay)
        assert src.path == side
        with pytest.raises(D.JobError, match="Can't tell which file subtitle track 2"):
            resolve_vlc(media, 1, opened=opened, open_lists_all=True, **replay)


def test_resolve_a_saved_and_added_sidecar_doesnt_take_an_attached_subtitles_place(tmp_path):
    # Movie.mkv has an attached SRT; Movie.srt is saved next to it and added while it
    # plays: VLC lists [the attachment, Movie.srt]
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt")
    side = str(root / "Movie.srt")
    intf = {"sub_earlier": 0, "sub_earlier_min": 0, "count_attached": lambda m: 1}
    for k in (0, 1):
        with pytest.raises(D.JobError, match=f"Can't tell which file subtitle track {k + 1}"):
            resolve_vlc(media, k, sub_count=2, sub_added=1, opened=[side], **intf)
    # tracks added since the video opened unknown (the extension's Sync now)
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 1"):
        resolve_vlc(media, 0, sub_count=2, opened=[side], sub_cc=0, count_attached=lambda m: 1)


def test_resolve_a_saved_and_added_sidecar_on_a_replay_after_a_hand_added_file(tmp_path):
    # play 1 added Downloads/foo.srt; in play 2 Movie.en.srt is saved and added (VLSub):
    # VLC lists [foo.srt, Movie.srt, Movie.en.srt], but [Movie.srt, Movie.en.srt, foo.srt]
    # (foo.srt added now) fits the counts as well
    root = tmp_path / "m"
    media = report_layout(root, "Movie.srt", "Movie.en.srt")
    side, en = str(root / "Movie.srt"), str(root / "Movie.en.srt")
    foo = tmp_path / "Downloads" / "foo.srt"
    report_layout(foo.parent, foo.name)
    replay = {"sub_count": 3, "sub_added": 1, "sub_earlier": 1, "sub_earlier_min": 0}
    for k in (0, 1, 2):
        with pytest.raises(D.JobError, match=f"Can't tell which file subtitle track {k + 1}"):
            resolve_vlc(media, k, opened=[str(foo), side, en], open_lists_all=True, **replay)


def test_resolve_without_vlcs_files_doubts_a_list_that_lost_the_sub_file(tmp_path):
    # --sub-file Extra.srt; Subs/Movie.en.srt saved after the video opened sorts before
    # it, so in the list where it was there VLC drops Extra.srt: as many tracks
    root = tmp_path / "m"
    media = report_layout(root, "Movie.it.srt", "Movie.ru.srt", "Extra.srt", "Subs/Movie.en.srt")
    with pytest.raises(D.JobError, match="Can't tell which file subtitle track 1"):
        resolve_vlc(
            media, 0, sub_count=3, sub_added=0, opened=None, sub_file=str(root / "Extra.srt"),
            sub_earlier=0, sub_earlier_min=0,
        )  # fmt: skip
