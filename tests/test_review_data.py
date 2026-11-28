"""Regression tests for data-layer bugs found in review (all network calls mocked)."""

from __future__ import annotations

import http.client
import json
import pathlib
import urllib.error
from datetime import date

import pytest

from tw_pledge_sim import data


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("TW_PLEDGE_SIM_DATA", str(tmp_path))
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    monkeypatch.setattr(data, "START_YEAR", 2026)
    monkeypatch.setattr(data, "START_MONTH", 9)
    data.load_stock_inputs.cache_clear()


def price_reply(days: list[int], month: int):
    rows = [[f"115/{month:02d}/{d:02d}", "100.5"] for d in days]
    return {"stat": "OK", "data": rows}


# ---- URL / path hardening ---------------------------------------------------


def test_http_get_json_rejects_non_http_schemes(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("urlopen must not be reached")

    monkeypatch.setattr(data.urllib.request, "urlopen", boom)
    for url in ("file:///etc/hostname", "ftp://example.com/x", "/etc/hostname"):
        with pytest.raises(ValueError):
            data.http_get_json(url)


@pytest.mark.parametrize("bad", ["0050&date=20200101", "../x", "00 50", "", "a/b"])
def test_stock_no_is_validated(monkeypatch, bad):
    monkeypatch.setattr(data, "http_get_json", lambda url: pytest.fail("no request"))
    with pytest.raises(ValueError):
        data.fetch_prices_raw(bad, 2026, 9)
    with pytest.raises(ValueError):
        data.load_adjusted_price_series(bad)


def test_http_get_json_retries_connection_errors(monkeypatch):
    calls = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"stat": "OK"}'

    def fake_urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.RemoteDisconnected("closed")
        if len(calls) == 2:
            raise urllib.error.URLError("down")
        return Reply()

    monkeypatch.setattr(data.urllib.request, "urlopen", fake_urlopen)
    assert data.http_get_json("https://www.twse.com.tw/x") == {"stat": "OK"}
    assert len(calls) == 3


def test_http_get_json_gives_up_with_runtime_error(monkeypatch):
    def always(req, timeout):
        raise ConnectionResetError("reset")

    monkeypatch.setattr(data.urllib.request, "urlopen", always)
    with pytest.raises(RuntimeError):
        data.http_get_json("https://www.twse.com.tw/x", retries=2)


# ---- encoding -----------------------------------------------------------------


def test_cache_io_declares_utf8(monkeypatch):
    seen = []
    real_write, real_read = pathlib.Path.write_text, pathlib.Path.read_text

    def write_text(self, text, *a, **k):
        seen.append(k.get("encoding"))
        return real_write(self, text, *a, **k)

    def read_text(self, *a, **k):
        seen.append(k.get("encoding"))
        return real_read(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "write_text", write_text)
    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(data, "_today", lambda: date(2027, 3, 1))
    monkeypatch.setattr(data, "http_get_json", lambda url: price_reply([1], 9))
    data.fetch_prices_raw("0050", 2026, 9)
    data.fetch_prices_raw("0050", 2026, 9)  # second call reads the cache
    assert seen and set(seen) == {"utf-8"}


# ---- incomplete current month / year must be re-fetched ---------------------------


def test_current_month_is_refetched_and_never_locked(monkeypatch):
    replies = {"2026-10": price_reply([1, 2], 10)}

    def fake(url):
        ym = f"{url.split('date=')[1][:4]}-{url.split('date=')[1][4:6]}"
        return replies.get(ym, {"stat": "no data"})

    monkeypatch.setattr(data, "http_get_json", fake)
    monkeypatch.setattr(data, "_today", lambda: date(2026, 10, 2))
    first = data.fetch_prices_raw("0050", 2026, 10)
    assert len(first["series"]) == 2

    replies["2026-10"] = price_reply([1, 2, 5, 6, 30], 10)
    monkeypatch.setattr(data, "_today", lambda: date(2026, 10, 31))
    second = data.fetch_prices_raw("0050", 2026, 10)
    assert len(second["series"]) == 5

    monkeypatch.setattr(data, "_today", lambda: date(2026, 11, 5))
    replies["2026-10"] = price_reply([1, 2, 5, 6, 30, 31], 10)
    third = data.fetch_prices_raw("0050", 2026, 10)  # month ended: final refetch
    assert len(third["series"]) == 6
    assert "2026-10" not in third["no_data_months"]


def test_empty_current_month_is_not_recorded_as_no_data(monkeypatch):
    monkeypatch.setattr(data, "http_get_json", lambda url: {"stat": "no data"})
    monkeypatch.setattr(data, "_today", lambda: date(2026, 10, 1))
    cache = data.fetch_prices_raw("0050", 2026, 10)
    assert "2026-10" not in cache["no_data_months"]
    assert "2026-09" in cache["no_data_months"]  # a finished month may be locked


def test_current_year_dividends_are_refetched(monkeypatch):
    calls = []

    def fake(url):
        calls.append(url)
        return {"stat": "OK", "data": []}

    monkeypatch.setattr(data, "http_get_json", fake)
    monkeypatch.setattr(data, "_today", lambda: date(2026, 10, 2))
    data.fetch_dividends_year(2026, sleep_s=0)
    data.fetch_dividends_year(2026, sleep_s=0)
    assert len(calls) == 2
    monkeypatch.setattr(data, "_today", lambda: date(2027, 1, 5))
    data.fetch_dividends_year(2026, sleep_s=0)  # cached mid-year: refetch once more
    assert len(calls) == 3
    data.fetch_dividends_year(2026, sleep_s=0)  # now final: served from cache
    assert len(calls) == 3


# ---- lru_cache keyed on the data directory ---------------------------------------


def test_load_stock_inputs_cache_follows_data_dir(monkeypatch, tmp_path):
    for name, close in (("a", 10.0), ("b", 20.0)):
        folder = tmp_path / name
        folder.mkdir()
        payload = {"stock_no": "0050", "series": {"2026-09-01": close}}
        (folder / "prices_raw_0050.json").write_text(json.dumps(payload))
    monkeypatch.setenv("TW_PLEDGE_SIM_DATA", str(tmp_path / "a"))
    first = data.load_stock_inputs("0050", 2026)
    monkeypatch.setenv("TW_PLEDGE_SIM_DATA", str(tmp_path / "b"))
    second = data.load_stock_inputs("0050", 2026)
    assert first.prices["2026-09-01"] == 10.0
    assert second.prices["2026-09-01"] == 20.0
