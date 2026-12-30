"""Out-of-scope sentences for the 61st class: text that is not an assistant command.

    intent-oos                       # download FLORES-200 + Tatoeba, write data/oos/<locale>/

FLORES-200 (CC BY-SA 4.0): Wikipedia/news sentences, the same 2,009 for every language.
Tatoeba (CC BY 2.0 FR by default): short everyday sentences, up to `per_locale` per language.
Per locale: FLORES dev + 80% of Tatoeba -> train; FLORES devtest split 300/712 + 10%/10% of
Tatoeba -> validation/test. MASSIVE never sees these sentences, so the test split is a real
out-of-scope recall measurement.
"""

from __future__ import annotations

import argparse
import io
import random
import tarfile
from pathlib import Path

import httpx
from datasets import ClassLabel, Dataset, Features, concatenate_datasets

from intent_detection import data

OOS_LABEL = "out_of_scope"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
TATOEBA_URL = "https://downloads.tatoeba.org/exports/sentences.tar.bz2"
DEFAULT_CACHE = Path("data/oos")
DEFAULT_RAW = DEFAULT_CACHE / "raw"

# MASSIVE locale -> (FLORES-200 code, Tatoeba ISO 639-3 code or None)
SOURCES: dict[str, tuple[str, str | None]] = {
    "af-ZA": ("afr_Latn", "afr"), "am-ET": ("amh_Ethi", "amh"), "ar-SA": ("arb_Arab", "ara"),
    "az-AZ": ("azj_Latn", "aze"), "bn-BD": ("ben_Beng", "ben"), "ca-ES": ("cat_Latn", "cat"),
    "cy-GB": ("cym_Latn", "cym"), "da-DK": ("dan_Latn", "dan"), "de-DE": ("deu_Latn", "deu"),
    "el-GR": ("ell_Grek", "ell"), "en-US": ("eng_Latn", "eng"), "es-ES": ("spa_Latn", "spa"),
    "fa-IR": ("pes_Arab", "pes"), "fi-FI": ("fin_Latn", "fin"), "fr-FR": ("fra_Latn", "fra"),
    "he-IL": ("heb_Hebr", "heb"), "hi-IN": ("hin_Deva", "hin"), "hu-HU": ("hun_Latn", "hun"),
    "hy-AM": ("hye_Armn", "hye"), "id-ID": ("ind_Latn", "ind"), "is-IS": ("isl_Latn", "isl"),
    "it-IT": ("ita_Latn", "ita"), "ja-JP": ("jpn_Jpan", "jpn"), "jv-ID": ("jav_Latn", "jav"),
    "ka-GE": ("kat_Geor", "kat"), "km-KH": ("khm_Khmr", "khm"), "kn-IN": ("kan_Knda", "kan"),
    "ko-KR": ("kor_Hang", "kor"), "lv-LV": ("lvs_Latn", "lvs"), "ml-IN": ("mal_Mlym", "mal"),
    "mn-MN": ("khk_Cyrl", "mon"), "ms-MY": ("zsm_Latn", "zsm"), "my-MM": ("mya_Mymr", "mya"),
    "nb-NO": ("nob_Latn", "nob"), "nl-NL": ("nld_Latn", "nld"), "pl-PL": ("pol_Latn", "pol"),
    "pt-PT": ("por_Latn", "por"), "ro-RO": ("ron_Latn", "ron"), "ru-RU": ("rus_Cyrl", "rus"),
    "sl-SL": ("slv_Latn", "slv"), "sq-AL": ("als_Latn", "sqi"), "sv-SE": ("swe_Latn", "swe"),
    "sw-KE": ("swh_Latn", "swh"), "ta-IN": ("tam_Taml", "tam"), "te-IN": ("tel_Telu", "tel"),
    "th-TH": ("tha_Thai", "tha"), "tl-PH": ("tgl_Latn", "tgl"), "tr-TR": ("tur_Latn", "tur"),
    "ur-PK": ("urd_Arab", "urd"), "vi-VN": ("vie_Latn", "vie"), "zh-CN": ("zho_Hans", "cmn"),
    "zh-TW": ("zho_Hant", None),
}  # fmt: skip

FLORES_VALIDATION = 300  # first devtest sentences; the remaining 712 are test


def download(url: str, dst: Path) -> Path:
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r, dst.open("wb") as fh:
        r.raise_for_status()
        for chunk in r.iter_bytes(1 << 20):
            fh.write(chunk)
    return dst


def clean(lines: list[str]) -> list[str]:
    seen, out = set(), []
    for line in lines:
        s = " ".join(line.split())
        if 2 <= len(s) <= 200 and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def flores_sentences(tar_path: Path, code: str, split: str) -> list[str]:
    with tarfile.open(tar_path, "r:gz") as tar:
        member = tar.extractfile(f"./flores200_dataset/{split}/{code}.{split}")
        return clean(member.read().decode("utf-8").splitlines()) if member else []


def tatoeba_sentences(
    tar_path: Path, codes: set[str], per_code: int, seed: int
) -> dict[str, list[str]]:
    """One pass over the 12M-line export with a seeded reservoir sample per language."""
    rng = random.Random(seed)
    sample: dict[str, list[str]] = {c: [] for c in codes}
    seen: dict[str, int] = dict.fromkeys(codes, 0)
    with tarfile.open(tar_path, "r:bz2") as tar:
        member = tar.extractfile("sentences.csv")
        for line in io.TextIOWrapper(member, encoding="utf-8", errors="replace"):
            _, lang, text = line.rstrip("\n").split("\t", 2)
            if lang not in sample:
                continue
            seen[lang] += 1
            if len(sample[lang]) < per_code:
                sample[lang].append(text)
            else:
                j = rng.randrange(seen[lang])
                if j < per_code:
                    sample[lang][j] = text
    return {c: clean(s) for c, s in sample.items()}


def split3(items: list[str], seed: int) -> tuple[list[str], list[str], list[str]]:
    items = list(items)
    random.Random(seed).shuffle(items)
    n_val = n_test = len(items) // 10
    return items[n_val + n_test :], items[:n_val], items[n_val : n_val + n_test]


def build(
    cache_dir: Path = DEFAULT_CACHE,
    raw_dir: Path = DEFAULT_RAW,
    per_locale: int = 2000,
    seed: int = 42,
) -> None:
    flores = download(FLORES_URL, raw_dir / "flores200_dataset.tar.gz")
    tatoeba = download(TATOEBA_URL, raw_dir / "sentences.tar.bz2")
    codes = {t for _, t in SOURCES.values() if t}
    everyday = tatoeba_sentences(tatoeba, codes, per_locale, seed)
    for locale, (flores_code, tatoeba_code) in SOURCES.items():
        dev = flores_sentences(flores, flores_code, "dev")
        devtest = flores_sentences(flores, flores_code, "devtest")
        tt_train, tt_val, tt_test = split3(everyday.get(tatoeba_code, []), seed)
        splits = {
            "train": [(s, "flores") for s in dev] + [(s, "tatoeba") for s in tt_train],
            "validation": [(s, "flores") for s in devtest[:FLORES_VALIDATION]]
            + [(s, "tatoeba") for s in tt_val],
            "test": [(s, "flores") for s in devtest[FLORES_VALIDATION:]]
            + [(s, "tatoeba") for s in tt_test],
        }
        for split, rows in splits.items():
            ds = Dataset.from_dict(
                {
                    "id": [f"oos-{locale}-{split}-{i}" for i in range(len(rows))],
                    "locale": [locale] * len(rows),
                    "utt": [s for s, _ in rows],
                    "source": [src for _, src in rows],
                }
            )
            dst = cache_dir / locale / f"{split}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            ds.to_parquet(str(dst))
        print(
            f"{locale}: "
            + " ".join(f"{k}={len(v)}" for k, v in splits.items())
            + f" (tatoeba {len(everyday.get(tatoeba_code, []))})"
        )


def load_oos(
    locales: str | list[str],
    split: str,
    cache_dir: Path = DEFAULT_CACHE,
    limit_per_locale: int | None = None,
    seed: int = 42,
) -> Dataset:
    parts = []
    for loc in data.resolve_locales(locales):
        ds = Dataset.from_parquet(str(Path(cache_dir) / loc / f"{split}.parquet"))
        if limit_per_locale is not None and limit_per_locale < len(ds):
            ds = ds.shuffle(seed=seed).select(range(limit_per_locale))
        parts.append(ds)
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)


def add_oos(massive: Dataset, oos: Dataset) -> Dataset:
    """MASSIVE rows plus OOS rows labelled with a new last class; ClassLabel extended."""
    names = [*data.intent_names(massive), OOS_LABEL]
    oos_id = len(names) - 1
    features = massive.features.copy()
    features["intent"] = ClassLabel(names=names)
    keep = [c for c in massive.column_names if c in oos.column_names] + ["intent"]
    oos = oos.add_column("intent", [oos_id] * len(oos))
    oos = oos.remove_columns([c for c in oos.column_names if c not in keep])
    massive = massive.remove_columns([c for c in massive.column_names if c not in keep])
    features = Features({k: v for k, v in features.items() if k in keep})
    return concatenate_datasets([massive.cast(features), oos.cast(features)])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    p.add_argument("--per-locale", type=int, default=2000, help="Tatoeba sentences per language")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    build(a.cache_dir, a.raw_dir, a.per_locale, a.seed)


if __name__ == "__main__":
    main()
