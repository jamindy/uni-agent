from packaging.version import Version

from uni_agent.online_rl.compat import sanitize_vendor_versions


def test_sanitize_vendor_vllm_version(monkeypatch):
    class _FakeVllm:
        __version__ = "0.20.2.AIBoostxLM+v3.20.2"

    import sys

    monkeypatch.setitem(sys.modules, "vllm", _FakeVllm)
    sanitize_vendor_versions()
    assert _FakeVllm.__version__ == "0.20.2"
    Version(_FakeVllm.__version__)


def test_sanitize_leaves_pep440_version(monkeypatch):
    class _FakeVllm:
        __version__ = "0.22.0"

    import sys

    monkeypatch.setitem(sys.modules, "vllm", _FakeVllm)
    sanitize_vendor_versions()
    assert _FakeVllm.__version__ == "0.22.0"
