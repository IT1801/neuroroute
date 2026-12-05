from __future__ import annotations

import pytest

from neuroroute.pipeline.ingest.config import IngestConfig, OcrConfig
from neuroroute.pipeline.ingest.modality.ocr import parse_tsv

HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
)


def _row(block: int, line: int, word: int, conf: float, text: str, w: int = 50, h: int = 20) -> str:
    return f"5\t1\t{block}\t1\t{line}\t{word}\t0\t0\t{w}\t{h}\t{conf}\t{text}"


def _ocr_cfg(cfg: IngestConfig, **kw: float) -> OcrConfig:
    return cfg.ocr.model_copy(update=kw)


def test_text_is_rebuilt_line_by_line(cfg: IngestConfig) -> None:
    tsv = "\n".join(
        [
            HEADER,
            "1\t1\t0\t0\t0\t0\t0\t0\t100\t100\t-1\t",
            _row(1, 1, 1, 95, "TOTAL"),
            _row(1, 1, 2, 91, "16.77"),
            _row(1, 2, 1, 88, "Thanks"),
            _row(2, 1, 1, 80, "Card"),
        ]
    )
    out = parse_tsv(tsv, 1000, 1000, cfg.ocr)
    assert out.text == "TOTAL 16.77\nThanks\n\nCard"
    assert out.word_count == 4
    assert out.mean_word_conf == pytest.approx((95 + 91 + 88 + 80) / 4 / 100)


def test_low_conf_words_do_not_count_toward_mostly_text(cfg: IngestConfig) -> None:
    c = _ocr_cfg(cfg, min_word_conf=60, mostly_text_min_words=2, mostly_text_min_coverage=0.0)
    tsv = "\n".join([HEADER, _row(1, 1, 1, 95, "ok"), _row(1, 1, 2, 30, "noise")])
    out = parse_tsv(tsv, 100, 100, c)
    assert (out.word_count, out.confident_word_count, out.mostly_text) == (2, 1, False)


def test_mostly_text_needs_both_words_and_coverage(cfg: IngestConfig) -> None:
    rows = [_row(1, 1, i, 90, f"w{i}", w=10, h=10) for i in range(20)]  # 20 * 100 px^2
    tsv = "\n".join([HEADER, *rows])
    c = _ocr_cfg(cfg, min_word_conf=60, mostly_text_min_words=12, mostly_text_min_coverage=0.1)
    assert parse_tsv(tsv, 100, 100, c).mostly_text  # coverage 0.2
    assert not parse_tsv(tsv, 1000, 1000, c).mostly_text  # coverage 0.002
    c_more = _ocr_cfg(cfg, mostly_text_min_words=21, mostly_text_min_coverage=0.0)
    assert not parse_tsv(tsv, 100, 100, c_more).mostly_text


def test_empty_ocr(cfg: IngestConfig) -> None:
    out = parse_tsv(HEADER + "\n", 640, 480, cfg.ocr)
    assert (out.text, out.word_count, out.mean_word_conf, out.mostly_text) == ("", 0, 0.0, False)
