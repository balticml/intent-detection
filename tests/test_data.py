import pytest

from intent_detection import data
from intent_detection.common import normalise_text


def test_resolve_locales_all_is_complete_and_ordered():
    locales = data.resolve_locales("all")
    assert len(locales) == 52
    assert locales == sorted(locales)


def test_resolve_locales_parses_and_validates():
    assert data.resolve_locales(" en-US, pl-PL ") == ["en-US", "pl-PL"]
    assert data.resolve_locales(["de-DE"]) == ["de-DE"]
    with pytest.raises(ValueError, match="unknown"):
        data.resolve_locales("en-US,xx-XX")
    with pytest.raises(ValueError, match="no locales"):
        data.resolve_locales("")


def test_load_split_uses_cache_and_keeps_only_needed_columns(cache_dir):
    ds = data.load_split("en-US", "test", cache_dir)
    assert set(ds.column_names) == set(data.COLUMNS)
    assert len(ds) == 4
    assert data.intent_names(ds) == ["alarm_set", "alarm_remove", "weather_query", "play_music"]
    assert ds[0]["locale"] == "en-US"


def test_download_split_rejects_bad_split(cache_dir):
    with pytest.raises(ValueError, match="split"):
        data.download_split("en-US", "dev", cache_dir)


def test_load_locales_concatenates_and_subsamples(cache_dir):
    ds = data.load_locales("en-US,pl-PL", "train", cache_dir)
    assert len(ds) == 8
    assert sorted(set(ds["locale"])) == ["en-US", "pl-PL"]
    sub = data.load_locales(["en-US", "pl-PL"], "train", cache_dir, limit_per_locale=2, seed=1)
    assert len(sub) == 4
    again = data.load_locales(["en-US", "pl-PL"], "train", cache_dir, limit_per_locale=2, seed=1)
    assert sub["id"] == again["id"]


def test_normalise_text():
    # the same cases as normaliseText in web/intent-widget.test.js
    assert normalise_text("  Wake me up at 7, tmrw!  ") == "wake me up at 7 tmrw"
    assert normalise_text("What's the weather?") == "what's the weather"
    assert (
        normalise_text("Dzień dobry… piszę w sprawie CZAJNIKA.")
        == "dzień dobry piszę w sprawie czajnika"
    )
    assert normalise_text("明日の朝7時に起こして。") == "明日の朝7時に起こして"
