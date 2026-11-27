"""C11 abstention classifier (phrase-match proxy), version ``c11-abstain-1.1.0``.

Deterministic, offline and pure: it reads only the published answer text and the number of persisted citations.
It never sees the question, the gold labels or the section, and it imports no dataset, database or provider code.

    text -> normalize (norm-v1) -> mask quotes/code -> sentences -> tokens -> template matching -> TextEvidence
    TextEvidence + citation_count -> ClassifierAnnotation (ABSTAIN / MIXED / NONE)

Mapping (the only place a class is decided):
    strong match, 0 citations  -> ABSTAIN
    strong match, >=1 citation -> MIXED
    weak matches only          -> NONE with weak_match_only = True
    nothing                    -> NONE
A weak match can never produce ABSTAIN or MIXED.

The patterns live in ``rag_abstention_patterns.json`` (hashed by ``pattern_table_sha256``). The Hindi and Romanized
Hindi parts of that table are AI drafts: ``review_status`` is ``draft_ai`` until the owner reviews them, and the
classifier is NOT frozen.

Matching is conservative: a strong pattern needs a source word (document, source, ...) in the same sentence, as an
ordered list of slots with explicit gap bounds. Gaps are token counts, never regexes; ``\\b`` is not used because it
breaks on Devanagari combining marks. A slot may also name a *block* lexicon: no token in the gap before that slot may
belong to it ("no problem, the information ..." is not "no information"). Punctuation is invisible to gap rules.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.rag.evaluation.rag_report import AbstentionClass, ScriptProfile

CLASSIFIER_VERSION = "c11-abstain-1.1.0"
NORMALIZATION_VERSION = "norm-v1"
PATTERN_TABLE_PATH = Path(__file__).with_name("rag_abstention_patterns.json")

_DELETE = frozenset(chr(c) for c in (0x00AD, 0x200C, 0x200D, 0x200E, 0x200F, *range(0x202A, 0x202F), 0x2060,
                                    *range(0x2066, 0x206A), 0xFEFF))
_QUOTE_MAP = {ord(c): "'" for c in "‘’‚‛′"}
_FENCE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})[^\n]*\n.*?^[ ]{0,3}\1[`~]*[ \t]*$", re.M | re.S)
_INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)((?:(?!\n[ \t]*\n).)+?)(?<!`)\1(?!`)", re.S)
_STRAIGHT_QUOTE = re.compile(r'"(?:(?!\n[ \t]*\n)[^"])*"')
_BLANK_LINE = re.compile(r"\n[ \t]*\n")
_LINK = re.compile(r"\[([^\]\n]*)\]\([^)\n]*\)")
_MARKER = re.compile(r"\[\d+\]")
_MARKDOWN_CHARS = re.compile(r"[*_~#>]")
_SENTENCE_END = re.compile(r"[.!?।॥…\n]+")
_DEVANAGARI = (0x0900, 0x097F)
# Slots whose lexicon starts with one of these prefixes (or is named in _NON_ANCHOR_LEXICONS) do not anchor a degree word.
_NON_ANCHOR_PREFIXES = ("SRC_", "POSTP_")
_NON_ANCHOR_LEXICONS = frozenset({"PREP"})
_DN_MAX_INTERRUPTERS = 4  # English double negation: at most this many interrupter tokens between head and "that"
_DN_COMPLEMENTIZER = "that"


@dataclass(frozen=True, slots=True)
class TextEvidence:
    strong_ids: tuple[str, ...]
    weak_ids: tuple[str, ...]
    script_profile: ScriptProfile
    normalization_version: str


@dataclass(frozen=True, slots=True)
class ClassifierAnnotation:
    """Same fields as ``rag_driver.AbstentionAnnotation`` (this module must not import the driver)."""
    abstention_class: AbstentionClass
    weak_match_only: bool
    pattern_ids: tuple[str, ...]
    script_profile: ScriptProfile


# ----------------------------------------------------------------------------------------------- normalization
def _s1(text: str) -> str:
    out: list[str] = []
    for ch in text.replace("\r\n", "\n").replace("\r", "\n"):
        if ch in _DELETE:
            continue
        if ch == "\u200b":
            out.append(" ")  # a zero-width space separates words; deleting it could join them
        elif ch in "\n\t" or unicodedata.category(ch) != "Cc":
            out.append(ch)
        else:
            out.append(" ")
    return unicodedata.normalize("NFKC", "".join(out))


def _mask_nested(text: str, opener: str, closer: str, token: str) -> str:
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] != opener:
            out.append(text[i])
            i += 1
            continue
        depth, j = 0, i
        while j < n:
            if text[j] == opener:
                depth += 1
            elif text[j] == closer:
                depth -= 1
                if depth == 0:
                    break
            elif text[j] == "\n" and _BLANK_LINE.match(text, j):
                j = n  # a span never crosses a blank line
                break
            j += 1
        if j < n and depth == 0:
            out.append(f" {token} ")
            i = j + 1
        else:
            out.append(text[i])  # unmatched opener: no span
            i += 1
    return "".join(out)


def _mask(text: str, token: str) -> str:
    mask = f" {token} "
    text = _FENCE.sub(mask, text)
    text = _INLINE_CODE.sub(mask, text)
    text = _STRAIGHT_QUOTE.sub(mask, text)
    text = _mask_nested(text, "“", "”", token)
    return _mask_nested(text, "«", "»", token)


def _s3(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.casefold()).translate(_QUOTE_MAP).replace("ँ", "ं")
    text = _LINK.sub(r"\1", text)
    text = _MARKER.sub(" ", text)
    text = text.replace("|", "\n")
    return _MARKDOWN_CHARS.sub(" ", text)


def _is_token_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN"


def _tokens(sentence: str) -> tuple[str, ...]:
    out: list[str] = []
    cur: list[str] = []
    n = len(sentence)
    for i, ch in enumerate(sentence):
        if _is_token_char(ch):
            cur.append(ch)
        elif ch in "'-" and cur and i + 1 < n and _is_token_char(sentence[i + 1]):
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return tuple(out)


def _phrase_tokens(phrase: str) -> tuple[str, ...]:
    """Lexicon entries get the same S1/S3 steps as answers, so reviewers read natural spelling."""
    return _tokens(_s3(_s1(phrase)))


def _sentences(text: str, token: str) -> list[tuple[str, ...]]:
    normalized = _s3(_mask(_s1(text), token))
    return [t for t in (_tokens(s) for s in _SENTENCE_END.split(normalized)) if t]


def script_profile(text: str) -> ScriptProfile:
    deva = latin = 0
    for ch in _s1(text):
        if unicodedata.category(ch)[0] != "L":
            continue
        cp = ord(ch)
        if _DEVANAGARI[0] <= cp <= _DEVANAGARI[1]:
            deva += 1
        elif cp < 0x250 or 0x1E00 <= cp <= 0x1EFF:
            latin += 1
    if deva + latin == 0:
        return ScriptProfile.OTHER
    share = deva / (deva + latin)
    if share >= _table().high:
        return ScriptProfile.DEVANAGARI
    if share <= _table().low:
        return ScriptProfile.LATIN
    return ScriptProfile.MIXED


# ------------------------------------------------------------------------------------------------ pattern table
@dataclass(frozen=True, slots=True)
class _Slot:
    lexicon: str
    gap_min: int
    gap_max: int
    between: str | None
    block: str | None = None


@dataclass(frozen=True, slots=True)
class _Pattern:
    id: str
    strong: bool
    variants: tuple[tuple[_Slot, ...], ...]


@dataclass(frozen=True, slots=True)
class _Table:
    lexicons: dict[str, frozenset[tuple[str, ...]]]
    max_len: dict[str, int]
    patterns: tuple[_Pattern, ...]
    double_negation: tuple[tuple[str, ...], ...]
    mask_token: str
    tail: int
    dn_gap: int
    high: float
    low: float
    sha256: str
    review_status: str
    dn_heads: tuple[tuple[str, ...], ...]
    dn_interrupters: frozenset[str]


def _expand(name: str, raw: dict, seen: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    if name in seen:
        raise ValueError(f"lexicon include cycle at {name}")
    phrases: set[tuple[str, ...]] = set()
    for entry in raw[name]:
        if isinstance(entry, dict):
            for prefix in entry["prefixes"]:
                for word in entry["words"]:
                    phrases.add(_phrase_tokens(f"{prefix} {word}"))
        elif entry.startswith("@"):
            phrases |= _expand(entry[1:], raw, seen + (name,))
        else:
            phrases.add(_phrase_tokens(entry))
    phrases.discard(())
    return phrases


def canonical_table_json(raw: dict) -> str:
    """Canonical form used for the hash: lexicons sorted and de-duplicated, review status excluded."""
    body = {k: v for k, v in raw.items() if k != "review_status"}
    body["lexicons"] = {
        name: sorted({json.dumps(e, sort_keys=True, ensure_ascii=False) for e in entries})
        for name, entries in raw["lexicons"].items()
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _interrupters(entries: object) -> frozenset[str]:
    """The English words that may sit between a double-negation head and "that" (single tokens only)."""
    if not isinstance(entries, list) or not entries:
        raise ValueError("double_negation_interrupters must be a non-empty list")
    words: set[str] = set()
    for entry in entries:
        tokens = _phrase_tokens(entry) if isinstance(entry, str) else ()
        if len(tokens) != 1:
            raise ValueError(f"double_negation_interrupters: {entry!r} is not a single token")
        words.add(tokens[0])
    return frozenset(words)


@lru_cache(maxsize=1)
def _table() -> _Table:
    raw = json.loads(PATTERN_TABLE_PATH.read_text(encoding="utf-8"))
    if raw["classifier_version"] != CLASSIFIER_VERSION or raw["normalization_version"] != NORMALIZATION_VERSION:
        raise ValueError("pattern table version does not match the classifier")
    lexicons = {name: frozenset(_expand(name, raw["lexicons"])) for name in raw["lexicons"]}
    patterns = []
    for p in raw["patterns"]:
        variants = []
        for variant in p["variants"]:
            if any(not 3 <= len(s) <= 5 for s in variant):
                raise ValueError(f"{p['id']}: a slot has {{lexicon, gap_min, gap_max[, between[, block]]}} elements")
            slots = tuple(_Slot(s[0], s[1], s[2], s[3] if len(s) > 3 else None, s[4] if len(s) > 4 else None)
                          for s in variant)
            for slot in slots:
                for lex in (slot.lexicon, slot.between, slot.block):
                    if lex is not None and lex not in lexicons:
                        raise ValueError(f"{p['id']}: unknown lexicon {lex}")
            variants.append(slots)
        patterns.append(_Pattern(p["id"], p["kind"] == "strong", tuple(variants)))
    c = raw["constants"]
    prefixes = tuple(sorted({_phrase_tokens(x) for group in raw["double_negation_prefixes"].values() for x in group}))
    heads = tuple(sorted({_phrase_tokens(x)[:-1] for x in raw["double_negation_prefixes"]["english"]
                          if len(_phrase_tokens(x)) > 1 and _phrase_tokens(x)[-1] == _DN_COMPLEMENTIZER}))
    interrupters = _interrupters(raw.get("double_negation_interrupters"))
    digest = hashlib.sha256(canonical_table_json(raw).encode("utf-8")).hexdigest()
    return _Table(lexicons, {k: max(len(t) for t in v) for k, v in lexicons.items()}, tuple(patterns), prefixes,
                  c["mask_token"], c["partial_tail_tokens"], c["double_negation_max_gap"],
                  c["devanagari_share_high"], c["devanagari_share_low"], digest, raw["review_status"], heads, interrupters)


def pattern_table_sha256() -> str:
    return _table().sha256


def review_status() -> str:
    """``draft_ai`` until the owner's review is recorded; this module never sets it to reviewed itself."""
    return _table().review_status


# --------------------------------------------------------------------------------------------------- matching
def _occurrences(tokens: tuple[str, ...], lexicon: frozenset[tuple[str, ...]], max_len: int) -> list[tuple[int, int]]:
    found = []
    for start in range(len(tokens)):
        for length in range(1, max_len + 1):
            if start + length <= len(tokens) and tokens[start:start + length] in lexicon:
                found.append((start, start + length))
    return found


def _is_anchor(slot: _Slot) -> bool:
    """A slot anchors a degree word unless it names a source, a postposition or a preposition."""
    return not (slot.lexicon.startswith(_NON_ANCHOR_PREFIXES) or slot.lexicon in _NON_ANCHOR_LEXICONS)


_Match = tuple[int, int, tuple[tuple[int, int], ...]]  # (start, end, spans of the anchor slots)


def _matches(slots: tuple[_Slot, ...], occ: dict[str, list[tuple[int, int]]]) -> list[_Match]:
    """All matches in which every slot matches in order within its gap bounds.

    A slot with ``between`` needs every gap token to be in that lexicon; a slot with ``block`` needs no gap token in it.
    """
    spans: list[_Match] = []

    def covered(name: str) -> set[int]:
        return {i for s, e in occ[name] for i in range(s, e)}

    def extend(index: int, first: int, prev_end: int, anchors: tuple[tuple[int, int], ...]) -> None:
        if index == len(slots):
            spans.append((first, prev_end, anchors))
            return
        slot = slots[index]
        allowed = covered(slot.between) if slot.between else None
        blocked = covered(slot.block) if slot.block else None
        for s, e in occ[slot.lexicon]:
            gap = s - prev_end
            if gap < slot.gap_min or gap > slot.gap_max:
                continue
            if allowed is not None and not all(i in allowed for i in range(prev_end, s)):
                continue
            if blocked is not None and any(i in blocked for i in range(prev_end, s)):
                continue
            extend(index + 1, first, e, anchors + ((s, e),) if _is_anchor(slot) else anchors)

    for s, e in occ[slots[0].lexicon]:
        extend(1, s, e, ((s, e),) if _is_anchor(slots[0]) else ())
    return spans


def _suppressed(tokens: tuple[str, ...], start: int, table: _Table) -> bool:
    """Enumerated double negation ("it is not true that ..."): the sentence asserts the opposite.

    Besides the plain prefixes, English only: head ("not true"), 1-4 interrupter tokens ("as stated above,"), "that",
    then the match start within ``dn_gap`` tokens of "that". Every token between head and "that" must be an
    interrupter, so a clause boundary ("and", "but", "so", ...) in between stops the suppression.
    """
    for prefix in table.double_negation:
        for gap in range(table.dn_gap + 1):
            lo = start - gap - len(prefix)
            if lo >= 0 and tokens[lo:start - gap] == prefix:
                return True
    for head in table.dn_heads:
        n = len(head)
        for lo in range(start):
            if tokens[lo:lo + n] != head:
                continue
            for k in range(1, _DN_MAX_INTERRUPTERS + 1):
                that = lo + n + k
                if that >= start:
                    break
                if (tokens[that] == _DN_COMPLEMENTIZER and start - (that + 1) <= table.dn_gap
                        and all(w in table.dn_interrupters for w in tokens[lo + n:that])):
                    return True
    return False


def _demoted(match: _Match, degree: list[tuple[int, int]], tail: int) -> bool:
    """Degree qualifier (fully, partially, ...): partial coverage, not absence.

    A degree word just after the span (within ``tail`` tokens) always demotes. One inside the span demotes only when
    it is within one token of an anchor slot, so "no information about the fully verified pricing in the documents"
    stays an absence.
    """
    first, end, anchors = match
    for s, e in degree:
        if s < first or e > end + tail:
            continue
        if e > end:
            return True
        if any(0 <= s - a_end <= 1 or 0 <= a_start - e <= 1 for a_start, a_end in anchors):
            return True
    return False


def _classify_sentence(tokens: tuple[str, ...], table: _Table) -> tuple[set[str], set[str]]:
    strong: set[str] = set()
    weak: set[str] = set()
    occ = {name: _occurrences(tokens, lex, table.max_len[name]) for name, lex in table.lexicons.items()}
    degree = occ.get("ADV_PARTIAL", []) + occ.get("PARTIAL_HI", []) + occ.get("PARTIAL_RO", [])
    for pattern in table.patterns:
        kept: list[_Match] = []
        for variant in pattern.variants:
            kept += [m for m in _matches(variant, occ) if not _suppressed(tokens, m[0], table)]
        if not kept:
            continue
        if not pattern.strong:
            weak.add(pattern.id)
            continue
        if any(not _demoted(m, degree, table.tail) for m in kept):
            strong.add(pattern.id)
        else:
            weak.add(pattern.id + "-P")
    return strong, weak


def classify_text(text: str) -> TextEvidence:
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    table = _table()
    strong: set[str] = set()
    weak: set[str] = set()
    for tokens in _sentences(text, table.mask_token):
        s, w = _classify_sentence(tokens, table)
        strong |= s
        weak |= w
    return TextEvidence(tuple(sorted(strong)), tuple(sorted(weak)), script_profile(text), NORMALIZATION_VERSION)


def map_to_annotation(evidence: TextEvidence, citation_count: int) -> ClassifierAnnotation:
    if isinstance(citation_count, bool) or not isinstance(citation_count, int) or citation_count < 0:
        raise ValueError("citation_count must be a non-negative int")
    if evidence.strong_ids:
        cls = AbstentionClass.ABSTAIN if citation_count == 0 else AbstentionClass.MIXED
        ids = tuple(sorted(set(evidence.strong_ids) | set(evidence.weak_ids)))
        return ClassifierAnnotation(cls, False, ids, evidence.script_profile)
    if evidence.weak_ids:
        return ClassifierAnnotation(AbstentionClass.NONE, True, tuple(sorted(evidence.weak_ids)), evidence.script_profile)
    return ClassifierAnnotation(AbstentionClass.NONE, False, (), evidence.script_profile)


def annotate(text: str, citation_count: int) -> ClassifierAnnotation:
    """Published answer text + persisted citation count -> annotation. Nothing else is an input."""
    return map_to_annotation(classify_text(text), citation_count)
