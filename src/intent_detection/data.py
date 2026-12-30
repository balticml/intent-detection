"""MASSIVE 1.1 from the Hub's parquet branch (no loading script), cached per locale and split."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import Dataset, concatenate_datasets
from huggingface_hub import hf_hub_download

REPO_ID = "AmazonScience/massive"
REVISION = "refs/convert/parquet"
SPLITS = ("train", "validation", "test")
COLUMNS = ("id", "locale", "utt", "intent", "scenario")

# All 52 MASSIVE 1.1 locales (1.0 had 51; 1.1 added ca-ES). Fixed order: "all" is deterministic.
LOCALES: tuple[str, ...] = (
    "af-ZA", "am-ET", "ar-SA", "az-AZ", "bn-BD", "ca-ES", "cy-GB", "da-DK", "de-DE", "el-GR",
    "en-US", "es-ES", "fa-IR", "fi-FI", "fr-FR", "he-IL", "hi-IN", "hu-HU", "hy-AM", "id-ID",
    "is-IS", "it-IT", "ja-JP", "jv-ID", "ka-GE", "km-KH", "kn-IN", "ko-KR", "lv-LV", "ml-IN",
    "mn-MN", "ms-MY", "my-MM", "nb-NO", "nl-NL", "pl-PL", "pt-PT", "ro-RO", "ru-RU", "sl-SL",
    "sq-AL", "sv-SE", "sw-KE", "ta-IN", "te-IN", "th-TH", "tl-PH", "tr-TR", "ur-PK", "vi-VN",
    "zh-CN", "zh-TW",
)  # fmt: skip

DEFAULT_CACHE = Path("data/massive")


def resolve_locales(spec: str | list[str]) -> list[str]:
    """Expand a locale spec: "all", a comma-separated string, or a list. Validates names."""
    if isinstance(spec, str):
        items = list(LOCALES) if spec.strip() == "all" else spec.split(",")
    else:
        items = list(spec)
    locales = [x.strip() for x in items if x.strip()]
    unknown = sorted(set(locales) - set(LOCALES))
    if unknown:
        raise ValueError(f"unknown locale(s): {unknown}")
    if not locales:
        raise ValueError("no locales given")
    return locales


def cache_path(locale: str, split: str, cache_dir: Path = DEFAULT_CACHE) -> Path:
    return Path(cache_dir) / locale / f"{split}.parquet"


def download_split(locale: str, split: str, cache_dir: Path = DEFAULT_CACHE) -> Path:
    """Fetch one parquet file from the Hub into the local cache (no-op if present)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    dst = cache_path(locale, split, cache_dir)
    if dst.exists():
        return dst
    src = hf_hub_download(
        REPO_ID, f"{locale}/{split}/0000.parquet", repo_type="dataset", revision=REVISION
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(Path(src).read_bytes())  # a copy, not a symlink: works on Windows too
    return dst


def load_split(locale: str, split: str, cache_dir: Path = DEFAULT_CACHE) -> Dataset:
    """Load one locale/split as a `datasets.Dataset` with only the columns we use."""
    ds = Dataset.from_parquet(str(download_split(locale, split, cache_dir)))
    return ds.remove_columns([c for c in ds.column_names if c not in COLUMNS])


def load_locales(
    locales: str | list[str],
    split: str,
    cache_dir: Path = DEFAULT_CACHE,
    limit_per_locale: int | None = None,
    seed: int = 42,
) -> Dataset:
    """Concatenate several locales for one split. `limit_per_locale` takes a seeded subsample."""
    parts = []
    for loc in resolve_locales(locales):
        ds = load_split(loc, split, cache_dir)
        if limit_per_locale is not None and limit_per_locale < len(ds):
            ds = ds.shuffle(seed=seed).select(range(limit_per_locale))
        parts.append(ds)
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)


def intent_names(ds: Dataset) -> list[str]:
    return list(ds.features["intent"].names)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Download MASSIVE locales into the local cache.")
    p.add_argument("--locales", default="all", help='"all", or comma-separated, e.g. en-US,pl-PL')
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    a = p.parse_args(argv)
    locales = resolve_locales(a.locales)
    total, n_intents = 0, 0
    for loc in locales:
        sizes = {}
        for split in SPLITS:
            ds = load_split(loc, split, a.cache_dir)
            sizes[split] = len(ds)
            n_intents = len(intent_names(ds))
        total += sum(sizes.values())
        print(f"{loc}: " + " ".join(f"{k}={v}" for k, v in sizes.items()))
    print(f"{len(locales)} locale(s), {total} utterances, {n_intents} intents")


if __name__ == "__main__":
    main()
