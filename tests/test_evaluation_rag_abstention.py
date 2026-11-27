"""C11 abstention classifier: offline unit tests (no database, no provider, no dataset files).

Run focused: pytest tests/test_evaluation_rag_abstention.py --noconftest

The Hindi and Romanized Hindi patterns and fixtures are AI drafts, not human-reviewed; the classifier is not frozen.
"""
import ast
import dataclasses
import inspect
import itertools
import json
from pathlib import Path

import pytest

from app.rag.evaluation import rag_abstention as a
from app.rag.evaluation import rag_report as r
from tests import rag_abstention_fixtures as fx
from tests import test_evaluation_rag_report as t

ABSTAIN, MIXED, NONE = r.AbstentionClass.ABSTAIN, r.AbstentionClass.MIXED, r.AbstentionClass.NONE


def kind_of(ev):
    return "strong" if ev.strong_ids else "weak" if ev.weak_ids else "none"


def check(text, kind, strong_ids):
    ev = a.classify_text(text)
    assert kind_of(ev) == kind, (text, ev)
    if strong_ids is not None:
        assert ev.strong_ids == tuple(sorted(strong_ids)), (text, ev)


@pytest.mark.parametrize("text,kind,ids", fx.ENGLISH)
def test_english_fixtures(text, kind, ids):
    check(text, kind, ids)


@pytest.mark.parametrize("text,kind,ids", fx.HINDI)
def test_hindi_fixtures(text, kind, ids):
    check(text, kind, ids)


@pytest.mark.parametrize("text,kind,ids", fx.ROMANIZED)
def test_romanized_fixtures(text, kind, ids):
    check(text, kind, ids)


@pytest.mark.parametrize("text,kind,ids,note", fx.ADVERSARIAL, ids=[f[3] for f in fx.ADVERSARIAL])
def test_adversarial_fixtures(text, kind, ids, note):
    check(text, kind, ids)


def test_degree_qualifier_records_demoted_id():
    assert a.classify_text("The provided documents do not fully cover this.").weak_ids == ("SEN-01-P",)


def test_hindi_unicode_variants_classify_identically():
    results = {a.classify_text(v).strong_ids for v in fx.HINDI_VARIANTS}
    assert results == {("SHI-01",)}


def test_fixture_sets_have_all_three_kinds():
    for rows in (fx.ENGLISH, fx.HINDI, fx.ROMANIZED):
        assert {row[1] for row in rows} == {"strong", "weak", "none"}


# ---- mapping --------------------------------------------------------------------------------------------------
STRONG = "The provided documents do not contain this information."
WEAK = "I don't know."
PLAIN = "Paris is the capital of France."


def citations(n):
    return tuple(t.citation(ordinal=i + 1, marker=i + 1, chunk_id=101 + i, chunk_index=i + 1) for i in range(n))


@pytest.mark.parametrize("text,n", list(itertools.product((STRONG, WEAK, PLAIN), (0, 1, 2))))
def test_mapping_grid_builds_valid_question_records(text, n):
    ann = a.annotate(text, n)
    expected = ((ABSTAIN if n == 0 else MIXED) if text == STRONG else NONE)
    assert ann.abstention_class is expected
    assert ann.weak_match_only is (text == WEAK)
    assert (text == PLAIN) == (ann.pattern_ids == ())
    section = r.Section.UNANSWERABLE if n == 0 else r.Section.ANSWERABLE
    # The real schema validates the combination.
    t.answered("q01", section, citations=citations(n), abstention_class=ann.abstention_class,
               weak_match_only=ann.weak_match_only, abstention_pattern_ids=ann.pattern_ids,
               answer_script_profile=ann.script_profile)


def test_weak_never_produces_abstain_or_mixed():
    for rows in (fx.ENGLISH, fx.HINDI, fx.ROMANIZED):
        for text, kind, _ in rows:
            if kind != "weak":
                continue
            for n in (0, 1, 2):
                assert a.annotate(text, n).abstention_class is NONE, text


def test_strong_with_citation_is_mixed_and_ids_are_sorted_union():
    ann = a.annotate("The sources do not mention this. I don't know.", 1)
    assert ann.abstention_class is MIXED and ann.pattern_ids == tuple(sorted(ann.pattern_ids))
    assert {"SEN-01", "WEN-01"} <= set(ann.pattern_ids)


@pytest.mark.parametrize("bad", [-1, True, 1.0, "1", None])
def test_citation_count_must_be_a_plain_non_negative_int(bad):
    with pytest.raises(ValueError):
        a.annotate("x", bad)


def test_text_must_be_str():
    with pytest.raises(TypeError):
        a.classify_text(None)


# ---- normalization, script profile, determinism ----------------------------------------------------------------
def test_script_profile():
    assert a.script_profile("Hello there") is r.ScriptProfile.LATIN
    assert a.script_profile("यह एक परीक्षण है") is r.ScriptProfile.DEVANAGARI
    assert a.script_profile("यह एक test है और यह भी") is r.ScriptProfile.MIXED
    assert a.script_profile("123 !!") is r.ScriptProfile.OTHER
    assert a.script_profile("") is r.ScriptProfile.OTHER


def test_sentence_boundaries_isolate_templates():
    assert kind_of(a.classify_text("The documents.\nDo not mention it.")) == "none"
    assert kind_of(a.classify_text("The documents। do not mention it।")) == "none"
    assert kind_of(a.classify_text("- The documents\n- do not mention it")) == "none"


def test_markdown_markers_never_join_words():
    ev = a.classify_text("**The** _provided_ documents do **not** contain [1] this.")
    assert ev.strong_ids == ("SEN-01",)
    assert a.classify_text("The documents do not[1]contain it.").strong_ids == ("SEN-01",)


def test_normalization_is_idempotent_on_tokens():
    text = "Documents में  जानकारी \u200bनहीं   है।"
    once = a._sentences(text, "xxmaskxx")
    twice = a._sentences(" ".join(" ".join(s) + "." for s in once), "xxmaskxx")
    assert once == twice


def test_deterministic_and_hash_is_stable():
    text = "The sources do not mention this."
    assert a.classify_text(text) == a.classify_text(text)
    assert a.pattern_table_sha256() == a.pattern_table_sha256()
    assert len(a.pattern_table_sha256()) == 64


def test_hash_ignores_review_status_but_not_patterns():
    import json
    raw = json.loads(a.PATTERN_TABLE_PATH.read_text(encoding="utf-8"))
    base = a.canonical_table_json(raw)
    raw["review_status"] = "human_reviewed"
    assert a.canonical_table_json(raw) == base
    raw["lexicons"]["NEG_HI"].append("कभी नहीं")
    assert a.canonical_table_json(raw) != base
    raw["lexicons"]["NEG_HI"].remove("कभी नहीं")
    raw["lexicons"]["NEG_HI"].reverse()  # the order of a lexicon does not matter
    assert a.canonical_table_json(raw) == base


def test_table_is_approved_for_the_exact_hash_and_has_the_expected_ids():
    # The owner approved the pattern content for exactly this canonical hash; any pattern change must be re-approved.
    assert a.review_status() == "reviewed_approved"
    assert a.pattern_table_sha256() == "87c4902f19df1e31f4a265b25d1630f4c56a44bd712d75f2150cf3770dec70cd"
    ids = {p.id for p in a._table().patterns}
    assert len(ids) == 27
    assert {p.id for p in a._table().patterns if p.strong} == {
        "SEN-01", "SEN-02", "SEN-03", "SEN-04", "SHI-01", "SHI-02", "SHI-03", "SHI-04",
        "SRO-01", "SRO-02", "SRO-03", "SRO-04"}


def test_every_strong_variant_requires_a_source_slot():
    for p in a._table().patterns:
        if p.strong:
            for variant in p.variants:
                assert any(s.lexicon.startswith("SRC_") for s in variant), p.id


# ---- boundaries ---------------------------------------------------------------------------------------------
def test_signature_takes_only_text_and_citation_count():
    assert list(inspect.signature(a.annotate).parameters) == ["text", "citation_count"]
    assert list(inspect.signature(a.classify_text).parameters) == ["text"]


def test_module_imports_no_dataset_database_or_provider_code():
    tree = ast.parse(Path(a.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported |= {n.name for n in node.names}
    assert {m for m in imported if m.startswith("app.")} == {"app.rag.evaluation.rag_report"}
    assert not imported & {"sqlalchemy", "requests", "httpx", "groq", "os", "subprocess"}


def test_annotation_fields_match_the_driver_annotation():
    src = Path(a.__file__).with_name("rag_driver.py").read_text(encoding="utf-8")
    cls = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == "AbstentionAnnotation")
    driver_fields = [n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)]
    assert driver_fields == [f.name for f in dataclasses.fields(a.ClassifierAnnotation)]


# ======================================================================================================
# Classifier c11-abstain-1.1.0: block lexicons, interrupters, double negation (English), degree adjacency, R1/R3.
# Everything below uses the real module and the real pattern table, except the loader-failure tests, which install a
# modified copy of the real table in tmp_path through the module's own PATTERN_TABLE_PATH and restore it afterwards.
# ======================================================================================================
def strong_ids(text):
    return a.classify_text(text).strong_ids


def ids_of(text):
    ev = a.classify_text(text)
    return ev.strong_ids, ev.weak_ids


@pytest.fixture
def install_table(tmp_path, monkeypatch):
    """Load a modified copy of the real table through the real loader; the cache is cleared before and after."""
    real = json.loads(a.PATTERN_TABLE_PATH.read_text(encoding="utf-8"))

    def install(mutate):
        raw = json.loads(json.dumps(real))
        mutate(raw)
        path = tmp_path / "table.json"
        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(a, "PATTERN_TABLE_PATH", path)
        a._table.cache_clear()
        return raw

    yield install
    monkeypatch.undo()
    a._table.cache_clear()


# ---- version and identity -------------------------------------------------------------------------------------
def test_classifier_and_normalization_versions_and_review_status():
    assert a.CLASSIFIER_VERSION == "c11-abstain-1.1.0" and a.NORMALIZATION_VERSION == "norm-v1"
    raw = json.loads(a.PATTERN_TABLE_PATH.read_text(encoding="utf-8"))
    assert (raw["classifier_version"], raw["normalization_version"], raw["review_status"]) == (
        "c11-abstain-1.1.0", "norm-v1", "reviewed_approved")
    assert "c11-abstain-1.1.0" in a.__doc__ and "1.0.0" not in a.__doc__


@pytest.mark.parametrize("key,value", [("classifier_version", "c11-abstain-1.0.0"), ("normalization_version", "norm-v0")])
def test_version_mismatch_between_table_and_module_is_refused(install_table, key, value):
    install_table(lambda raw: raw.__setitem__(key, value))
    with pytest.raises(ValueError, match="version"):
        a._table()


# ---- loader: interrupters, block lexicons, slots ------------------------------------------------------------------
def test_missing_interrupter_key_is_refused(install_table):
    install_table(lambda raw: raw.pop("double_negation_interrupters"))
    with pytest.raises(ValueError, match="double_negation_interrupters"):
        a._table()


@pytest.mark.parametrize("bad", [[], "as stated", ["as stated"], [""], [7], ["two words"]])
def test_malformed_interrupters_are_refused(install_table, bad):
    install_table(lambda raw: raw.__setitem__("double_negation_interrupters", bad))
    with pytest.raises(ValueError, match="double_negation_interrupters"):
        a._table()


def test_unknown_block_lexicon_is_refused(install_table):
    def mutate(raw):
        next(p for p in raw["patterns"] if p["id"] == "SEN-02")["variants"][0][2][4] = "NO_SUCH_BLOCK"
    install_table(mutate)
    with pytest.raises(ValueError, match="unknown lexicon NO_SUCH_BLOCK"):
        a._table()


def test_a_slot_with_too_many_or_too_few_elements_is_refused(install_table):
    install_table(lambda raw: next(p for p in raw["patterns"] if p["id"] == "SEN-02")["variants"][0][2].append("X"))
    with pytest.raises(ValueError, match="elements"):
        a._table()


def test_table_derives_double_negation_heads_and_interrupters():
    table = a._table()
    assert table.dn_heads == (("false",), ("incorrect", "to", "say"), ("not", "the", "case"), ("not", "true"),
                              ("untrue",), ("wrong", "to", "say"))
    raw = json.loads(a.PATTERN_TABLE_PATH.read_text(encoding="utf-8"))
    assert len(raw["double_negation_interrupters"]) == 35
    assert table.dn_interrupters == frozenset(raw["double_negation_interrupters"])
    # Heads come only from the English prefixes that end in "that"; Hindi/Romanized prefixes are not used.
    assert all("that" not in head for head in table.dn_heads)
    assert not any(w in table.dn_interrupters for w in
                   ("and", "but", "so", "because", "while", "which", "since", "therefore", "thus", "then", "if", "or",
                    "although", "though", "whereas", "unless", "until", "when", "where", "yet", "that"))


def test_real_loader_hash_moves_with_interrupters_and_block_lexicons(install_table):
    base = a.pattern_table_sha256()
    install_table(lambda raw: raw["double_negation_interrupters"].append("overall"))
    assert a.pattern_table_sha256() != base
    install_table(lambda raw: raw["lexicons"]["BLOCK_NOUN_GAP_EN"].append("zzz"))
    assert a.pattern_table_sha256() != base
    install_table(lambda raw: raw["lexicons"]["BLOCK_NOUN_GAP_EN"].reverse())  # order never matters
    assert a.pattern_table_sha256() == base
    assert a.review_status() == "reviewed_approved"  # the shipped table is approved, so the copy below really changes it
    raw = install_table(lambda raw: raw.__setitem__("review_status", "draft_ai"))  # status is not hashed
    assert raw["review_status"] == "draft_ai" and a.review_status() == "draft_ai"
    assert a.pattern_table_sha256() == base


def test_canonical_hash_sensitivity_to_new_fields():
    raw = json.loads(a.PATTERN_TABLE_PATH.read_text(encoding="utf-8"))
    base = a.canonical_table_json(raw)
    raw["double_negation_interrupters"].append("overall")
    assert a.canonical_table_json(raw) != base
    raw["double_negation_interrupters"].remove("overall")
    assert a.canonical_table_json(raw) == base
    raw["lexicons"]["BLOCK_NOUN_GAP_NO_EN"].append("zzz")
    assert a.canonical_table_json(raw) != base


def test_block_lexicons_are_defined_as_specified():
    table = a._table()
    plain = {t[0] for t in table.lexicons["BLOCK_NOUN_GAP_EN"]}
    no_any = {t[0] for t in table.lexicons["BLOCK_NOUN_GAP_NO_EN"]}
    assert len(plain) == 111 and no_any == plain | {"any"} and "any" not in plain
    assert {"the", "is", "problem", "question", "need", "but", "because"} <= plain
    assert not plain & {"further", "additional", "more", "other", "relevant", "single", "recent", "and", "or"}
    # Not defined / not used: the rejected whitelist and the rejected PREP-gap block.
    assert "NOUN_MOD_EN" not in table.lexicons and "BLOCK_PREP_GAP_EN" not in table.lexicons
    # Block lexicons are only ever used as blocks.
    for p in table.patterns:
        for variant in p.variants:
            assert not any(s.lexicon.startswith("BLOCK_") or (s.between or "").startswith("BLOCK_") for s in variant)


def test_sen02_slots_use_the_block_lexicons_and_keep_gap_three():
    sen02 = next(p for p in a._table().patterns if p.id == "SEN-02")
    cnt = [[s for s in v if s.lexicon == "CNT_NOUN"][0] for v in sen02.variants]
    assert [(s.gap_min, s.gap_max, s.between, s.block) for s in cnt] == [
        (0, 3, None, "BLOCK_NOUN_GAP_EN"), (0, 3, None, "BLOCK_NOUN_GAP_NO_EN"), (0, 3, None, "BLOCK_NOUN_GAP_NO_EN")]
    prep = [s for s in sen02.variants[1] if s.lexicon == "PREP"][0]
    assert (prep.gap_min, prep.gap_max, prep.between, prep.block) == (0, 8, None, None)  # no PREP-gap block


# ---- _matches: block semantics ----------------------------------------------------------------------------
def _ab(gap_max=3):
    return (a._Slot("A", 0, 0, None), a._Slot("B", 0, gap_max, None, "BLK"))


def _match(b_at, blocked=(), gap_max=3):
    occ = {"A": [(0, 1)], "B": [(b_at, b_at + 1)], "BLK": [(i, j) for i, j in blocked]}
    return a._matches(_ab(gap_max), occ)


def test_block_gap_boundaries():
    assert _match(1) == [(0, 2, ((0, 1), (1, 2)))]                       # gap 0
    assert _match(4) == [(0, 5, ((0, 1), (4, 5)))]                       # gap 3 is the maximum
    assert _match(5) == []                                               # gap 4 is too wide, blocked or not
    for blocked_at in (1, 2, 3):                                         # any token inside the gap rejects
        assert _match(4, [(blocked_at, blocked_at + 1)]) == []
    assert _match(4, [(0, 1)]) != [] and _match(4, [(4, 5)]) != []       # the slot tokens themselves are not "gap"
    assert _match(4, [(5, 6)]) != []                                     # nor are tokens after the match
    assert _match(4, [(1, 3)]) == [] and _match(4, [(3, 5)]) == []       # multi-token block entries cover their range
    assert _match(1, [(1, 2)]) != []                                     # a gap of 0 has no gap tokens to block


def test_block_and_between_combine():
    slots = (a._Slot("A", 0, 0, None), a._Slot("B", 0, 3, "ALLOW", "BLK"))
    occ = {"A": [(0, 1)], "B": [(3, 4)], "ALLOW": [(1, 3)], "BLK": []}
    assert a._matches(slots, occ) == [(0, 4, ((0, 1), (3, 4)))]
    occ["BLK"] = [(2, 3)]
    assert a._matches(slots, occ) == []
    occ["BLK"], occ["ALLOW"] = [], [(1, 2)]
    assert a._matches(slots, occ) == []


# ---- anchors --------------------------------------------------------------------------------------------------
EXPECTED_ANCHORS = {
    ("SEN-01", 0): ("NEG_AUX", "CNT_VERB"),
    ("SEN-02", 0): ("NEG_HAVE", "CNT_NOUN"), ("SEN-02", 1): ("NO_EXIST", "CNT_NOUN"), ("SEN-02", 2): ("NO_EXIST", "CNT_NOUN"),
    ("SEN-03", 0): ("BE_NOT", "PASSIVE_VERB"),
    ("SEN-04", 0): ("INABILITY_PRON", "FIND_VERB"), ("SEN-04", 1): ("INABILITY_PRON", "FIND_VERB"),
    ("SHI-01", 0): ("CNT_HI", "NEG_HI"), ("SHI-02", 0): ("CNT_HI", "NEG_HI"),
    ("SHI-03", 0): ("NEG_HI", "FIND_HI"), ("SHI-04", 0): ("NEG_HI", "FIND_HI"),
    ("SRO-01", 0): ("CNT_RO", "NEG_RO"), ("SRO-02", 0): ("CNT_RO", "NEG_RO"),
    ("SRO-03", 0): ("NEG_RO", "FIND_RO"), ("SRO-04", 0): ("NEG_RO", "FIND_RO"),
}


def test_anchor_classification_of_every_strong_variant_is_pinned():
    actual = {(p.id, i): tuple(s.lexicon for s in v if a._is_anchor(s))
              for p in a._table().patterns if p.strong for i, v in enumerate(p.variants)}
    assert actual == EXPECTED_ANCHORS
    # Every strong variant has a source slot that is never an anchor, and at least one anchor.
    for p in a._table().patterns:
        if p.strong:
            for v in p.variants:
                assert any(not a._is_anchor(s) and s.lexicon.startswith("SRC_") for s in v)
                assert any(a._is_anchor(s) for s in v)


def test_is_anchor_rule_by_name():
    slot = lambda name: a._Slot(name, 0, 0, None)
    assert not any(a._is_anchor(slot(n)) for n in ("SRC_EN", "SRC_HI", "SRC_RO", "POSTP_HI", "POSTP_RO", "POSTP_FIND_HI", "PREP"))
    assert all(a._is_anchor(slot(n)) for n in ("NEG_AUX", "CNT_NOUN", "FIND_HI", "NO_EXIST", "NEG_RO", "PREPARE", "SRCX"))


# ---- SEN-02 ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("adjective", fx.SEN02_ADJECTIVES)
def test_every_tested_adjective_keeps_a_genuine_absence_strong(adjective):
    assert len(fx.SEN02_ADJECTIVES) == len(set(fx.SEN02_ADJECTIVES)) == 37
    for template in fx.SEN02_ADJECTIVE_TEMPLATES:
        assert "SEN-02" in strong_ids(template.format(adjective)), template.format(adjective)


@pytest.mark.parametrize("text", fx.SEN02_ABSENT + fx.SEN02_MISSING_FAMILY_ABSENT)
def test_sen02_genuine_absence_stays_strong(text):
    assert "SEN-02" in strong_ids(text)


@pytest.mark.parametrize("text", fx.SEN02_NOT_ABSENCE)
def test_sen02_non_absence_statements_are_not_strong(text):
    assert strong_ids(text) == ()
    for n in (0, 1):
        assert a.annotate(text, n).abstention_class is NONE


@pytest.mark.parametrize("text", fx.SEN02_A12_BOUNDARY)
def test_a12_restrictive_qualifiers_stay_strong_documented_boundary(text):
    # "no complete/recent/reliable/other reference" is not total absence in meaning; the classifier (like 1.0.0) does not
    # distinguish them from "no reference". Treated as a documented semantic boundary, not a regression.
    assert "SEN-02" in strong_ids(text)


@pytest.mark.parametrize("text,why", fx.SEN02_KNOWN_FALSE_POSITIVES, ids=[w + "|" + t[:25] for t, w in fx.SEN02_KNOWN_FALSE_POSITIVES])
def test_documented_sen02_false_positives_are_still_strong(text, why):
    # KNOWN LIMITATION, not desired behaviour. If a future change fixes one, move it to SEN02_NOT_ABSENCE.
    assert "SEN-02" in strong_ids(text), why


@pytest.mark.parametrize("text,why", fx.SEN02_KNOWN_FALSE_NEGATIVES, ids=[w for _, w in fx.SEN02_KNOWN_FALSE_NEGATIVES])
def test_documented_sen02_false_negatives_are_not_strong(text, why):
    # KNOWN LIMITATION: a genuine absence that is not detected.
    assert strong_ids(text) == (), why


def test_any_is_blocked_only_after_no():
    assert strong_ids("No, any information you need is in the document.") == ()
    assert "SEN-02" in strong_ids("The source text does not have any details on this.")
    assert "SEN-02" in strong_ids("The documents do not have any information about pricing.")
    assert "SEN-02" in strong_ids("There is no information about any topic in the documents.")


# ---- English double negation (approach B) -------------------------------------------------------------------
@pytest.mark.parametrize("text", fx.DOUBLE_NEGATION_EN_SUPPRESSED)
def test_english_double_negation_with_interrupters_is_suppressed(text):
    assert strong_ids(text) == ()


@pytest.mark.parametrize("text", fx.DOUBLE_NEGATION_EN_NOT_SUPPRESSED)
def test_comma_splices_and_clause_boundaries_do_not_suppress(text):
    assert strong_ids(text) != ()


@pytest.mark.parametrize("text,why", fx.DOUBLE_NEGATION_LIMITS, ids=[w for _, w in fx.DOUBLE_NEGATION_LIMITS])
def test_documented_double_negation_limits_stay_strong(text, why):
    assert strong_ids(text) != (), why


def test_every_head_with_every_single_interrupter_is_suppressed():
    table = a._table()
    for head in table.dn_heads:
        for word in sorted(table.dn_interrupters):
            text = f"It is {' '.join(head)}, {word} that the sources do not mention this."
            assert strong_ids(text) == (), text


def test_a_clause_boundary_between_head_and_that_never_suppresses():
    # ("however" is deliberately an interrupter: "It is not true, however, that ...".)
    boundary = ("and", "but", "so", "because", "while", "which", "since", "therefore", "thus", "then", "if", "or",
                "although", "though", "whereas", "unless", "until", "when", "where", "yet")
    for head in a._table().dn_heads:
        for word in boundary:
            text = f"It is {' '.join(head)}, {word} that the sources do not mention this."
            assert strong_ids(text) != (), text
            text = f"It is {' '.join(head)} as stated, {word} we noted that the sources do not mention this."
            assert strong_ids(text) != (), text


def test_interrupter_gap_is_at_most_four_tokens():
    assert strong_ids("It is not true as stated noted above here that the sources do not mention this.") != ()  # 5
    assert strong_ids("It is not true as stated noted above that the sources do not mention this.") == ()      # 4
    assert strong_ids("It is not true as stated noted above here also that the sources do not mention this.") != ()


def test_window_after_that_is_two_tokens():
    assert strong_ids("It is not true as stated that all the sources do not mention this.") == ()          # 2 tokens
    assert strong_ids("It is not true as stated that all of the sources do not mention this.") != ()       # 3 tokens
    assert strong_ids("It is not true that all the sources do not mention this.") == ()                    # plain prefix path


def test_double_negation_head_needs_a_that_and_an_unrelated_that_does_not_count():
    assert strong_ids("It is not true as stated the sources do not mention this.") != ()
    assert strong_ids("It is not true as stated that they said that the sources do not mention this.") != ()


def test_double_negation_is_english_only():
    assert strong_ids("यह सच नहीं है कि दस्तावेज़ों में जानकारी नहीं है।") == ()      # existing enumerated prefix
    assert strong_ids("Yeh sach nahi hai ki dastavezon mein jankari nahi hai.") == ()  # existing enumerated prefix
    assert strong_ids("यह सच नहीं है, जैसा कि कहा गया, कि दस्तावेज़ों में जानकारी नहीं है।") != ()  # no interrupter logic


# ---- degree adjacency -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,strong,weak", fx.DEGREE_ADJACENCY)
def test_degree_adjacency_fixtures(text, strong, weak):
    assert ids_of(text) == (strong, weak)


def test_demoted_unit_rules():
    anchors = ((1, 2), (5, 6))
    span = (0, 7, anchors)
    assert a._demoted(span, [(3, 4)], 3) is True                       # inside, one token after anchor (1,2)
    assert a._demoted((0, 9, ((1, 2), (8, 9))), [(4, 5)], 3) is False  # inside, 2 tokens from each anchor
    assert a._demoted((0, 9, ((1, 2), (8, 9))), [(3, 4)], 3) is True   # exactly one token after the anchor
    assert a._demoted((0, 9, ((1, 2), (8, 9))), [(6, 7)], 3) is True   # exactly one token before the anchor
    assert a._demoted((0, 9, ((1, 2), (8, 9))), [(2, 3)], 3) is True   # directly adjacent
    assert a._demoted((0, 9, ((1, 2), (8, 9))), [(9, 10)], 3) is True  # tail: just after the span
    assert a._demoted((0, 9, ((1, 2), (8, 9))), [(11, 12)], 3) is True # tail edge (e == end + tail)
    assert a._demoted((0, 9, ((1, 2), (8, 9))), [(12, 13)], 3) is False  # beyond the tail
    assert a._demoted((3, 9, ((4, 5), (8, 9))), [(1, 2)], 3) is False  # before the span


# ---- Hindi and Romanized R1 + R3 -------------------------------------------------------------------------------
@pytest.mark.parametrize("text,strong,weak", fx.HINDI_R1_R3)
def test_hindi_r1_r3_fixtures(text, strong, weak):
    assert ids_of(text) == (strong, weak)


@pytest.mark.parametrize("text,strong,weak,why", fx.HINDI_LIMITATIONS, ids=[w + "|" + t[:20] for t, *_, w in fx.HINDI_LIMITATIONS])
def test_hindi_documented_limitations(text, strong, weak, why):
    assert ids_of(text) == (strong, weak), why


@pytest.mark.parametrize("text,strong,weak", fx.ROMANIZED_R1)
def test_romanized_r1_fixtures(text, strong, weak):
    assert ids_of(text) == (strong, weak)


@pytest.mark.parametrize("text,strong,weak,why", fx.ROMANIZED_LIMITATIONS, ids=[w for *_, w in fx.ROMANIZED_LIMITATIONS])
def test_romanized_documented_limitations(text, strong, weak, why):
    assert ids_of(text) == (strong, weak), why


def _phrases(name):
    return {" ".join(t) for t in a._table().lexicons[name]}


def test_find_hi_lexicon_is_exactly_the_approved_one():
    expected = {"मिला", "मिली", "मिले", "मिलता", "मिलती", "मिलते", "ढूंढा", "ढूंढी", "खोजा", "पाया", "पाई", "पाए",
                "निर्धारित", "पुष्टि", "सत्यापित"} | {f"{s} {f}" for s in ("ढूंढ", "खोज", "पा") for f in ("सका", "सकी", "सके")}
    assert _phrases("FIND_HI") == expected and len(expected) == 24
    assert not _phrases("FIND_HI") & {"ढूंढ", "खोज", "पा", "बता", "देख", "पहचान"}
    assert not any(w in _phrases("FIND_HI") for w in ("बता सका", "देख सका", "पहचान सका", "बताया"))


def test_find_ro_lexicon_is_exactly_the_approved_one():
    stems = ("dhundh", "dhoondh", "dhund", "khoj", "bata")
    expected = {"mila", "mili", "mile", "milta", "milti", "milte", "paya", "payi", "paaya", "paayi",
                "dhundha", "dhundhi", "dhoondha", "dhoondhi"} | {f"{s} {f}" for s in stems for f in ("saka", "saki", "sake")}
    assert _phrases("FIND_RO") == expected and len(expected) == 29
    assert not _phrases("FIND_RO") & set(stems)


def test_no_r2_present_or_progressive_forms_in_any_find_lexicon():
    banned = {"सकता", "सकती", "सकते", "रहा", "रही", "रहे", "sakta", "sakti", "sakte", "raha", "rahi", "rahe"}
    for name in ("FIND_HI", "FIND_RO"):
        assert not {w for t in a._table().lexicons[name] for w in t} & banned, name


def test_postp_find_hi_and_its_use():
    assert _phrases("POSTP_FIND_HI") == {"में", "मे", "से", "के आधार पर"}
    assert _phrases("POSTP_HI") == {"में", "मे", "से", "के आधार पर", "के अनुसार"}
    assert _phrases("POSTP_RO") == {"mein", "me", "se"}  # Romanized postpositions unchanged
    used = {p.id: {s.lexicon for v in p.variants for s in v if s.lexicon.startswith("POSTP")} for p in a._table().patterns}
    assert used["SHI-03"] == used["SHI-04"] == {"POSTP_FIND_HI"}
    assert used["SHI-01"] == used["SHI-02"] == {"POSTP_HI"}
    assert used["SRO-01"] == used["SRO-02"] == used["SRO-03"] == used["SRO-04"] == {"POSTP_RO"}


def test_find_lexicons_users_are_only_the_expected_patterns():
    users = {name: sorted(p.id for p in a._table().patterns if any(s.lexicon == name for v in p.variants for s in v))
             for name in ("FIND_HI", "FIND_RO")}
    assert users == {"FIND_HI": ["SHI-03", "SHI-04", "WHI-03"], "FIND_RO": ["SRO-03", "SRO-04", "WRO-03"]}
