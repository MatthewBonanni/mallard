"""tools/post/plot_channel.py: the reference data's download retries and never leaves a partial file."""
import importlib.util
import io
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location("plot_channel", os.path.join(HERE, "..", "..", "tools", "post", "plot_channel.py"))
plot_channel = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_channel)


def flaky(monkeypatch, failures):
    calls = []

    def urlopen(url, timeout):
        calls.append(timeout)
        if len(calls) <= failures:
            raise TimeoutError("[Errno 110] Connection timed out")
        return io.BytesIO(b"# y y+ U\n0 0 0\n")

    monkeypatch.setattr(plot_channel.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(plot_channel.time, "sleep", lambda s: None)
    return calls


def test_download_retries_with_a_timeout(tmp_path, monkeypatch):
    calls = flaky(monkeypatch, failures=2)
    plot_channel.download("https://example.invalid/chan180.means", str(tmp_path / "chan180.means"))
    assert len(calls) == 3 and all(t > 0 for t in calls)
    assert os.listdir(tmp_path) == ["chan180.means"]
    assert (tmp_path / "chan180.means").read_bytes() == b"# y y+ U\n0 0 0\n"


def test_failed_download_names_the_url_and_path_and_leaves_nothing(tmp_path, monkeypatch):
    flaky(monkeypatch, failures=3)
    path = str(tmp_path / "chan180.means")
    with pytest.raises(RuntimeError, match="example.invalid/chan180.means.*" + str(tmp_path)):
        plot_channel.download("https://example.invalid/chan180.means", path)
    assert os.listdir(tmp_path) == []
