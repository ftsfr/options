"""The download of the posted portfolios, with a small stand-in for the server."""

import types

import pytest

import pull_cjs
from validate_against_published import load_cjs

POSTED = (
    b"Leverage-adjusted returns\n"
    b"Type\tcall\tput\n"
    b"Days\t30\t90\n"
    b"Moneyness\t90\t102.5\n"
    b"199601\t1.02\t0.99\n"
)


def serve(monkeypatch, content, failed=None):
    asked = []

    def raise_for_status():
        if failed:
            raise pull_cjs.requests.HTTPError(failed)

    def get(url, **_):
        asked.append(url)
        return types.SimpleNamespace(content=content, raise_for_status=raise_for_status)

    monkeypatch.setattr(pull_cjs.requests, "get", get)
    return asked


def test_file_is_saved_as_posted_and_can_be_read(tmp_path, monkeypatch):
    asked = serve(monkeypatch, POSTED)
    pull_cjs.pull_cjs(tmp_path)
    assert asked == [pull_cjs.URL]
    path = tmp_path / pull_cjs.FILENAME
    assert path.read_bytes() == POSTED
    assert load_cjs(path).round(6).to_numpy().tolist() == [[0.02, -0.01]]


@pytest.mark.parametrize(
    "content,failed,error",
    [
        (POSTED, "404", pull_cjs.requests.HTTPError),
        (b"<!DOCTYPE html>\n<html>\t<p>This page has moved</p></html>", None, ValueError),
    ],
)
def test_an_error_page_is_not_saved(tmp_path, monkeypatch, content, failed, error):
    serve(monkeypatch, content, failed)
    with pytest.raises(error):
        pull_cjs.pull_cjs(tmp_path)
    assert not list(tmp_path.iterdir())
