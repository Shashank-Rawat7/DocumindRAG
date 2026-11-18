"""C10.2a: the pure citation-span integrity check (no database, no HTTP)."""

import hashlib

import pytest

from app.rag.citation_span import (
    CitationIntegrityError,
    SnapshotIntegrityError,
    SourceChangedError,
    verify_citation_span,
)


def sha(value):
    # independent of the code under test
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# code points that take 1, 4 and 3+ bytes in UTF-8, and a combining mark
TEXT = "Héllo 👩‍💻 café 日本語のテキスト 𝒳 end."


def snapshot(text, start, end, **overrides):
    values = {
        "start_offset": start,
        "end_offset": end,
        "span_sha256": sha(text[start:end]),
        "source_sha256": sha(text),
    }
    return values | overrides


def test_a_valid_span_is_returned_exactly():
    start = TEXT.index("cafe")
    end = TEXT.index(" end")
    assert verify_citation_span(TEXT, **snapshot(TEXT, start, end)) == TEXT[start:end]


@pytest.mark.parametrize("needle", ["👩‍💻", "café", "日本語のテキスト", "𝒳", "Héllo"])
def test_offsets_are_code_points_not_utf8_bytes(needle):
    start = TEXT.index(needle)
    end = start + len(needle)
    span = verify_citation_span(TEXT, **snapshot(TEXT, start, end))
    assert span == needle


def test_treating_the_offsets_as_byte_offsets_would_give_a_different_text():
    needle = "日本語のテキスト"
    start = TEXT.index(needle)
    end = start + len(needle)
    byte_start = len(TEXT[:start].encode("utf-8"))
    byte_end = len(TEXT[:end].encode("utf-8"))
    assert (byte_start, byte_end) != (start, end)
    by_bytes = TEXT.encode("utf-8")[byte_start:byte_end].decode("utf-8")
    assert by_bytes == needle  # the bytes are right...
    # ...but a snapshot that stored byte offsets does not verify as code points
    wrong = snapshot(TEXT, start, end, start_offset=byte_start, end_offset=byte_end)
    with pytest.raises(CitationIntegrityError):
        verify_citation_span(TEXT, **wrong)


def test_the_span_may_cover_the_whole_text():
    assert verify_citation_span(TEXT, **snapshot(TEXT, 0, len(TEXT))) == TEXT


def test_a_changed_source_is_a_409_class_error_even_if_the_span_is_untouched():
    start, end = 0, 5
    changed = TEXT + "!"
    with pytest.raises(SourceChangedError) as caught:
        verify_citation_span(changed, **snapshot(TEXT, start, end))
    assert caught.value.reason == "source_changed"


def test_a_changed_source_wins_over_offsets_beyond_the_new_text():
    shorter = TEXT[:10]
    with pytest.raises(SourceChangedError):
        verify_citation_span(shorter, **snapshot(TEXT, 5, len(TEXT)))


def test_a_span_hash_mismatch_is_a_snapshot_error():
    bad = snapshot(TEXT, 0, 5, span_sha256=sha("something else"))
    with pytest.raises(SnapshotIntegrityError) as caught:
        verify_citation_span(TEXT, **bad)
    assert caught.value.reason == "span_hash_mismatch"


def test_an_end_offset_beyond_the_text_is_a_snapshot_error():
    # source hash matches (same text), but the stored interval does not fit it
    values = snapshot(TEXT, 0, 5, end_offset=len(TEXT) + 1)
    with pytest.raises(SnapshotIntegrityError) as caught:
        verify_citation_span(TEXT, **values)
    assert caught.value.reason == "offsets_out_of_range"


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (-1, 5),
        (5, 5),
        (6, 5),
        (0, 0),
        (True, 5),
        (0, True),
        (0.0, 5),
        (0, 5.0),
        ("0", 5),
        (None, 5),
    ],
)
def test_negative_empty_reversed_or_non_integer_offsets_are_malformed(start, end):
    values = snapshot(TEXT, 0, 5, start_offset=start, end_offset=end)
    with pytest.raises(SnapshotIntegrityError) as caught:
        verify_citation_span(TEXT, **values)
    assert caught.value.reason == "malformed_snapshot"


@pytest.mark.parametrize(
    "bad_hash",
    ["", "abc", "A" * 64, "g" * 64, "a" * 63, "a" * 65, " " + "a" * 63, None, 7],
)
@pytest.mark.parametrize("field", ["span_sha256", "source_sha256"])
def test_a_malformed_hash_in_the_snapshot_is_rejected(field, bad_hash):
    values = snapshot(TEXT, 0, 5, **{field: bad_hash})
    with pytest.raises(SnapshotIntegrityError) as caught:
        verify_citation_span(TEXT, **values)
    assert caught.value.reason == "malformed_snapshot"


def test_a_non_string_text_is_malformed():
    with pytest.raises(SnapshotIntegrityError):
        verify_citation_span(None, **snapshot(TEXT, 0, 5))


def test_unencodable_text_gives_a_fixed_reason_that_quotes_nothing():
    broken = "abc\ud800def"  # a lone surrogate cannot be UTF-8 encoded
    with pytest.raises(SnapshotIntegrityError) as caught:
        verify_citation_span(broken, **snapshot("abcdef", 0, 3))
    error = caught.value
    assert error.reason == "unencodable_text"
    assert str(error) == "unencodable_text" and error.__cause__ is None
    assert "ud800" not in repr(error).lower() and "abc" not in repr(error)


@pytest.mark.parametrize(
    "case",
    [
        ("source", lambda: verify_citation_span(TEXT + "x", **snapshot(TEXT, 3, 9))),
        (
            "span",
            lambda: verify_citation_span(
                TEXT, **snapshot(TEXT, 3, 9, span_sha256="0" * 64)
            ),
        ),
        (
            "shape",
            lambda: verify_citation_span(TEXT, **snapshot(TEXT, 3, 9, start_offset=-1)),
        ),
    ],
)
def test_exceptions_contain_no_text_span_or_hash(case):
    _, call = case
    with pytest.raises(CitationIntegrityError) as caught:
        call()
    rendered = repr(caught.value) + str(caught.value) + repr(caught.value.args)
    for secret in (TEXT, TEXT[3:9], sha(TEXT), sha(TEXT[3:9]), "0" * 64):
        assert secret not in rendered


def test_the_two_error_kinds_are_distinct_subclasses_of_one_base():
    assert issubclass(SourceChangedError, CitationIntegrityError)
    assert issubclass(SnapshotIntegrityError, CitationIntegrityError)
    assert not issubclass(SourceChangedError, SnapshotIntegrityError)
