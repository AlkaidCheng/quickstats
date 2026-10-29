"""Tests for the process helpers in quickstats.utils.sys_utils."""
import io
import sys
import types

import pytest

from quickstats.utils import sys_utils
from quickstats.utils.sys_utils import StackLimitStatus, set_unlimited_stacksize

MiB = 1024 ** 2


@pytest.fixture(autouse=True)
def fresh_result():
    """The helper does its work once per process; each test starts afresh."""
    set_unlimited_stacksize.cache_clear()
    yield
    set_unlimited_stacksize.cache_clear()


@pytest.fixture(params=[-1, 2 ** 63 - 1], ids=['linux-infinity', 'macos-infinity'])
def infinity(request):
    """RLIM_INFINITY as the resource module of each platform reports it."""
    return request.param


def fake_resource(monkeypatch, soft, hard, infinity=2 ** 63 - 1, refuse=None):
    """Run as on Linux with a resource module reporting (soft, hard), and
    record setrlimit calls."""
    monkeypatch.setattr(sys, 'platform', 'linux')
    calls = []

    def setrlimit(kind, limits):
        if refuse is not None:
            raise refuse
        calls.append(limits)

    module = types.SimpleNamespace(
        RLIMIT_STACK=3,
        RLIM_INFINITY=infinity,
        getrlimit=lambda kind: (soft, hard),
        setrlimit=setrlimit,
    )
    monkeypatch.setitem(sys.modules, 'resource', module)
    return calls


def fake_linux_proc(monkeypatch, personality='00000000', randomize_va_space='2'):
    """Let /proc report the given settings, as on Linux; None leaves a file absent."""
    files = {
        '/proc/self/personality': personality,
        '/proc/sys/kernel/randomize_va_space': randomize_va_space,
    }

    def proc_open(path, *args, **kwargs):
        if files.get(path) is None:
            raise FileNotFoundError(path)
        return io.StringIO(files[path])

    monkeypatch.setattr(sys_utils, 'open', proc_open, raising=False)


class TestStackLimit:
    """The stack size limit is raised as far as the system allows, and the
    status names why the stack is not unlimited when it is not."""

    def test_an_unlimited_hard_limit_is_requested(self, monkeypatch, infinity):
        calls = fake_resource(monkeypatch, 8 * MiB, infinity, infinity)
        fake_linux_proc(monkeypatch)
        assert set_unlimited_stacksize() is StackLimitStatus.UNLIMITED
        assert calls == [(infinity, infinity)]

    def test_a_limit_already_unlimited_is_left_alone(self, monkeypatch, infinity):
        calls = fake_resource(monkeypatch, infinity, infinity, infinity)
        assert set_unlimited_stacksize() is StackLimitStatus.UNLIMITED
        assert calls == []

    def test_a_finite_hard_limit_is_requested(self, monkeypatch, infinity):
        calls = fake_resource(monkeypatch, 8 * MiB, 64 * MiB, infinity)
        assert set_unlimited_stacksize() is StackLimitStatus.HARD_LIMIT
        assert calls == [(64 * MiB, 64 * MiB)]

    def test_a_refused_limit_leaves_the_stack_unchanged(self, monkeypatch):
        fake_resource(monkeypatch, 8 * MiB, 64 * MiB,
                      refuse=ValueError('current limit exceeds maximum limit'))
        assert set_unlimited_stacksize() is StackLimitStatus.UNCHANGED

    def test_macos_leaves_the_stack_unchanged(self, monkeypatch):
        """The limit does not govern the main thread on macOS, so it is not
        touched, whatever it reads."""
        calls = fake_resource(monkeypatch, 64 * MiB, 64 * MiB)
        monkeypatch.setattr(sys, 'platform', 'darwin')
        assert set_unlimited_stacksize() is StackLimitStatus.UNCHANGED
        assert calls == []

    def test_a_platform_without_stack_limits_is_reported(self, monkeypatch):
        monkeypatch.setattr(sys, 'platform', 'win32')
        monkeypatch.setitem(sys.modules, 'resource', None)
        assert set_unlimited_stacksize() is StackLimitStatus.UNSUPPORTED

    @pytest.mark.parametrize('personality, randomize_va_space', [
        ('00040000', '2'),
        ('00000000', '0'),
    ], ids=['process', 'system'])
    def test_disabled_randomization_is_reported(
            self, monkeypatch, infinity, personality, randomize_va_space):
        calls = fake_resource(monkeypatch, 8 * MiB, infinity, infinity)
        fake_linux_proc(monkeypatch, personality, randomize_va_space)
        assert set_unlimited_stacksize() is StackLimitStatus.RANDOMIZATION_OFF
        assert calls == [(infinity, infinity)]

    def test_an_unreadable_proc_counts_as_unlimited(self, monkeypatch, infinity):
        fake_resource(monkeypatch, 8 * MiB, infinity, infinity)
        fake_linux_proc(monkeypatch, personality=None, randomize_va_space=None)
        assert set_unlimited_stacksize() is StackLimitStatus.UNLIMITED

    def test_the_work_is_done_once_per_process(self, monkeypatch):
        calls = fake_resource(monkeypatch, 8 * MiB, 64 * MiB)
        set_unlimited_stacksize()
        set_unlimited_stacksize()
        assert len(calls) == 1

    def test_the_call_on_this_platform_returns_a_status(self):
        assert isinstance(set_unlimited_stacksize(), StackLimitStatus)

    def test_the_randomization_remedy_is_described(self):
        description = StackLimitStatus.RANDOMIZATION_OFF.description
        assert '128 MiB unless the stack limit was higher then' in description
        assert "run 'ulimit -s unlimited' before starting Python" in description


class TestWorkspaceBuilderReport:
    """A workspace builder logs the description of the stack limit status it
    obtained."""

    @pytest.mark.parametrize('stack_limit_status', [
        StackLimitStatus.UNLIMITED, StackLimitStatus.UNCHANGED,
    ], ids=['unlimited', 'unchanged'])
    def test_the_builder_logs_the_status(self, monkeypatch, capsys, stack_limit_status):
        from quickstats.workspace import ws_base
        monkeypatch.setattr(ws_base, 'set_unlimited_stacksize', lambda: stack_limit_status)
        ws_base.WSBase(unlimited_stack=True, verbosity='INFO')
        captured = capsys.readouterr()
        assert f'[INFO] {stack_limit_status.description}' in captured.out + captured.err
