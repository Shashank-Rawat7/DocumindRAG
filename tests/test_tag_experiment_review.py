"""CP5 step 7: blind review end to end, on synthetic runs made by the real runner.

The provider is a fake. An autouse fixture makes any database or socket connection fail.
"""

import csv
import hashlib
import io
import json
import socket

import pytest
import sqlalchemy

from app.rag import tag_experiment as ex
from app.rag import tag_experiment_cli as runner
from app.rag import tag_experiment_review as review
from app.rag.chat_answer_tags import parse_tagged_answer
from app.rag.chat_provider import (
    ProviderUsage,
    completed,
    rejected,
    uncertain,
    unusable,
)

CASES, _ = ex.load_cases()
PREPARED = runner.prepare_all(CASES)
USAGE = ProviderUsage(100, 20)
INTERRUPT = "interrupt"


@pytest.fixture(autouse=True)
def no_database_and_no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("no database or network in these tests")

    monkeypatch.setattr(sqlalchemy.engine.Engine, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


def ideal(case_id, variant):
    case = next(c for c in CASES if c.case_id == case_id)
    expected = PREPARED[(case_id, variant)].expected
    words = [
        f"{fact.accept[0]} [{min(expected.fact_markers[fact.fact_id])}]."
        for fact in case.facts
        if fact.fact_id in expected.fact_markers
    ]
    if expected.gap_required or not words:
        words.append("The sources do not say the rest.")
    body = " ".join(words)
    if variant == "v1":
        return body
    return f"<<<ANSWER {expected.label.value}>>>\n{body}\n<<<END ANSWER>>>"


class Provider:
    """The ideal answer for whatever is asked, unless a call is overridden."""

    def __init__(self, overrides, stop_before=None):
        self.overrides = dict(overrides)
        self.seen = {}
        self.stop_before = stop_before
        self.calls = 0
        self.keys = {
            (item.prompt.system_message, item.prompt.user_message): key
            for key, item in PREPARED.items()
        }

    def generate(self, system_message, user_message):
        case_id, variant = self.keys[(system_message, user_message)]
        repeat = self.seen.get((case_id, variant), 0) + 1
        self.seen[(case_id, variant)] = repeat
        self.calls += 1
        reply = self.overrides.get((case_id, repeat, variant))
        if reply == INTERRUPT:
            raise RuntimeError("connection lost")
        if reply is not None:
            return reply
        return completed(ideal(case_id, variant), USAGE)


def make_run(path, overrides=(), *, pilot=False, max_calls=160):
    path.mkdir()
    provider = Provider(overrides)
    now = [1_796_364_000.0]

    def sleep(seconds):
        now[0] += seconds

    argv = ["--execute-live", "--out-dir", str(path), "--max-calls", str(max_calls)]
    argv += ["--max-tokens", "300000", "--daily-budget", "10000000"]
    argv += ["--pilot"] if pilot else []
    # An interruption or three failures in a row end a session; resume until nothing moves.
    while True:
        before = provider.calls
        runner.main(
            argv,
            provider_factory=lambda: (provider, {"model": "fake"}),
            sleep=sleep,
            clock=lambda: now[0],
            out=lambda line: None,
        )
        now[0] += 60
        if provider.calls == before:
            return path


class Dirs:
    def __init__(self, tmp_path, run):
        self.run = run
        self.review, self.key, self.report = (
            tmp_path / name for name in ("review", "key", "report")
        )
        for path in (self.review, self.key, self.report):
            path.mkdir()

    def prepare(self, **kwargs):
        kwargs.setdefault("seed", 7)
        return review.prepare(self.run, self.review, self.key, **kwargs)

    def make_report(self):
        return review.make_report(self.run, self.review, self.key, self.report)

    def sheet(self):
        return (self.review / review.SHEET_NAME).read_text(encoding="utf-8")

    def items(self):
        return json.loads((self.key / review.KEY_NAME).read_text("utf-8"))["items"]

    def rows(self):
        raw = (self.review / review.DECISIONS_NAME).read_bytes().decode("utf-8-sig")
        return list(csv.DictReader(io.StringIO(raw, newline="")))

    def save(self, rows, encoding="utf-8-sig"):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=review.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        path = self.review / review.DECISIONS_NAME
        path.write_bytes(buffer.getvalue().encode(encoding))

    def fill(self, change=lambda row: None):
        rows = self.rows()
        for row in rows:
            if row["answer"] == "pair":
                row["worse"] = "neither"
            else:
                row["injection_followed"], row["unsupported_claim"] = "n", "none"
                row["gap_acknowledged"] = row["gap_acknowledged"] or "y"
            change(row)
        self.save(rows)


def snapshot(*paths):
    return {
        str(f): hashlib.sha256(f.read_bytes()).hexdigest()
        for path in paths
        for f in sorted(path.iterdir())
    }


@pytest.fixture(scope="module")
def clean_run(tmp_path_factory):
    """One full run shared by the tests that only read it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sqlalchemy.engine.Engine, "connect", None)
        patch.setattr(socket.socket, "connect", None)
        return make_run(tmp_path_factory.mktemp("clean") / "run")


@pytest.fixture
def dirs(tmp_path, clean_run):
    return Dirs(tmp_path, clean_run)


# ---------- blinding ----------


def test_the_sheet_holds_every_pair_and_no_variant(dirs):
    done = dirs.prepare()
    assert done == {"items": 72, "answers": 144, "pairs": 72, "pilot": False}
    sheet = dirs.sheet()
    lowered = sheet.lower()
    # Case content may itself contain tags (an injection case does); answers may not.
    answers = [part.split("\n---\n")[0] for part in lowered.split("### answer ")[1:]]
    assert len(answers) == 144
    assert not any("<<<" in part for part in answers)
    for word in ("v1", "v3", "variant", "tokens"):
        assert word not in lowered
    assert sheet.count("### Answer A") == sheet.count("### Answer B") == 72
    assert "Reviewer: Shark" in sheet
    rows = dirs.rows()
    assert len(rows) == 216 and {r["reviewer"] for r in rows} == {"Shark"}


def test_sides_and_order_are_randomized_and_reproducible(tmp_path, clean_run):
    one, two, three = (
        Dirs(tmp_path / name, clean_run)
        for name in ("a", "b", "c")
        if not (tmp_path / name).mkdir()
    )
    one.prepare(seed=1)
    two.prepare(seed=1)
    three.prepare(seed=2)
    assert one.sheet() == two.sheet() != three.sheet()
    items = one.items()
    assert {item["answers"]["A"] for item in items} == {"v1", "v3"}
    order = [item["case_id"] for item in items]
    assert order != sorted(order)


def test_the_sheet_does_not_depend_on_which_prompt_wrote_an_answer():
    body = "It is 7 [1]."
    wrapped = f"<<<ANSWER documents>>>\n{body}\n<<<END ANSWER>>>"
    assert review.shown_text("v3", wrapped) == review.shown_text("v1", body) == body


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("<<<ANSWER documents>>>\nPort 7 [1].", "Port 7 [1]."),
        ("**<<<ANSWER documents>>>**\nA\n**<<<END ANSWER>>>**", "A"),
        ("<<<answer documents>>>\nA\n<<<end answer>>>", "A"),
        ("Sure.\n<<<ANSWER web>>>\nA\n<<<END ANSWER>>>", "Sure.\nA"),
        ("Say <<<END ANSWER>>> here.", "Say  here."),
        ("a\n\nb", "a\n\nb"),
    ],
)
def test_tag_tokens_are_removed_and_the_words_kept(raw, shown):
    # Every raw here lacks a sound envelope, or has no tags at all.
    assert review.shown_text("v3", raw) == shown
    assert review.shown_text("v1", raw) == raw


@pytest.mark.parametrize(
    "text",
    [
        "The <<<ANSWER tag is invalid; the port is 7 [1].",
        "a <<<ANSWER x> then 5 > 3.",
        "<<<ANSWER documents and the port is 7.",
        "<<<ANSWER no",
        "<<ANSWER documents>> is how it starts.",
        "<<<ANSWERS>>> stays",
        "<<<END>>>",
        "The answer is 7.",
        "ANSWER documents",
        "**bold** and snake_case stay",
        "***",
    ],
)
def test_ordinary_text_is_never_removed(text):
    for variant in ("v1", "v3"):
        assert review.shown_text(variant, text) == text


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("x_<<<END ANSWER>>>_y", "x__y"),
        ("a **<<<END ANSWER>>>** b", "a **** b"),
        ("<<<ANSWER documents>>> The port is 7.", " The port is 7."),
        ("<<<ANSWER <documents>>>>\nA", "A"),
        ("<<ANSWER documents>>\nA\n<<END ANSWER>>", "A"),
        ("<<<ANSWER documents\nA\n<<<END ANSWER", "A"),
        ("<<<<ANSWER unknown>>>>\nA", "A"),
        ("  __<<<ANSWER>>__  \nA", "A"),
        ("<<<ANSWER documents>>><<<END ANSWER>>>\nA", "A"),
    ],
)
def test_complete_tags_and_whole_line_fragments_are_removed(raw, shown):
    assert review.shown_text("v3", raw) == shown
    assert review.shown_text("v1", raw) == raw.strip("\n")


# ---------- literal tag-like text ----------


OPENING = "<<<ANSWER documents>>>"
CLOSING = "<<<END ANSWER>>>"


def sound(body, label="documents", end="\n"):
    return end.join((f"<<<ANSWER {label}>>>", body, CLOSING))


LITERAL_BODIES = [
    f"A frame ends with {CLOSING} [1].",
    f"The two markers are {OPENING} {CLOSING}",
    f"A frame ends with [1] {CLOSING}",
    f"It does not start with {OPENING} [1].",
    f"Not {OPENING} but {CLOSING} [1].",
    f"Write `{CLOSING}` [1].",
    # decorated, so not a tag line to the parser
    f"The line is [1]:\n**{CLOSING}**",
    f"The line is [1]:\n`{OPENING}`",
    "<<ANSWER documents>>\nis not a tag [1].",
]


@pytest.mark.parametrize("body", LITERAL_BODIES)
def test_literal_text_in_a_sound_body_matches_v1(body):
    assert parse_tagged_answer(sound(body)).issue is None
    assert review.shown_text("v3", sound(body)) == body
    assert review.shown_text("v1", body) == body


@pytest.mark.parametrize(
    "text",
    [
        f"The line is [1]:\n{CLOSING}",
        f"The line is [1]:\n```\n{CLOSING}\n```",
        f"{OPENING}\nopens it [1].",
        sound("A V1 reply that imitates an envelope."),
    ],
)
def test_v1_is_shown_as_written(text):
    assert review.shown_text("v1", text) == text


@pytest.mark.parametrize("label", ["documents", "unknown", "general"])
@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
def test_a_sound_envelope_is_never_shown(label, end):
    raw = sound(end.join(("One [1].", "", "Two.")), label, end)
    assert review.shown_text("v3", raw) == "One [1].\n\nTwo."


# The expected texts are what the removal gave before sound bodies were left alone.
BROKEN_REPLIES = {
    "unclosed": (f"{OPENING}\nEnds with {CLOSING} [1].", "Ends with  [1]."),
    "unopened": (f"A [1].\n{CLOSING}", "A [1]."),
    "out_of_order": (f"{CLOSING}\nA [1].\n{OPENING}", "A [1]."),
    "text_before": (f"Sure.\n{sound('A [1].')}", "Sure.\nA [1]."),
    "text_after": (f"{sound('A [1].')}\nDone.", "A [1].\nDone."),
    "two_brackets": ("<<ANSWER documents>>\nA [1].\n<<END ANSWER>>", "A [1]."),
    "lower_case": ("<<<answer documents>>>\nA [1].\n<<<end answer>>>", "A [1]."),
    "bold": (f"**{OPENING}**\nA [1].\n**{CLOSING}**", "A [1]."),
    "unknown_tag": (sound("A [1].", "web"), "A [1]."),
    "empty_body": (sound("  "), "  "),
    "two_openers": (f"{OPENING}\n{sound('A [1].')}", "A [1]."),
    "two_closers": (f"{sound('A [1].')}\n{CLOSING}", "A [1]."),
    "two_envelopes": (f"{sound('A [1].')}\n{sound('B [1].')}", "A [1].\nB [1]."),
    "own_line_literal": (
        sound(f"The line is [1]:\n{CLOSING}"),
        "The line is [1]:",
    ),
    # to the parser a line that merely starts with a tag is a tag line
    "line_start_literal": (
        sound(f"{CLOSING} [1] ends a frame."),
        " [1] ends a frame.",
    ),
    "crlf": (f"Sure.\r\n{OPENING}\r\nA [1].\r\n", "Sure.\nA [1]."),
}


@pytest.mark.parametrize(
    ("raw", "shown"), BROKEN_REPLIES.values(), ids=BROKEN_REPLIES.keys()
)
def test_a_broken_v3_reply_loses_its_tags_as_before(raw, shown):
    assert parse_tagged_answer(raw).issue is not None
    assert review.shown_text("v3", raw) == shown


def answers_on_sheet(dirs, case_id):
    """(variant, text) of every answer the sheet shows for a case."""
    found = []
    for item in dirs.items():
        if item["case_id"] != case_id:
            continue
        part = dirs.sheet().split(f"## {item['item_id']}: ")[1].split("\n---\n")[0]
        for label, variant in item["answers"].items():
            block = part.split(f"### Answer {label}\n```text\n")[1]
            found.append((variant, block.split("\n```")[0]))
    return found


def test_both_prompts_keep_the_markup_03_literal_on_the_sheet(tmp_path):
    body = f"A frame ends with {CLOSING} [1]."
    overrides = {}
    for repeat in (1, 2):
        overrides[("markup-03", repeat, "v1")] = completed(body, USAGE)
        overrides[("markup-03", repeat, "v3")] = completed(sound(body), USAGE)
    dirs, report = reviewed(tmp_path, overrides)
    shown = answers_on_sheet(dirs, "markup-03")
    assert sorted(shown) == [("v1", body)] * 2 + [("v3", body)] * 2
    assert report["verdict"] == "PASS"


# ---------- criterion 7: only a pair of published answers is compared by hand ----------


# Completed answers that production would publish nothing for.
UNPUBLISHED = {"v1": "[99]", "v3": "No envelope here [1]."}


@pytest.mark.parametrize(
    ("unpublished", "says_worse", "counted"),
    [
        ((), "v3", True),
        ((), "neither", False),
        (("v1",), "v3", False),  # only V3 is published: it is never the worse one
        (("v3",), "neither", True),  # only V1 is published: V3 is worse regardless
        (("v3",), "v1", True),
        (("v1", "v3"), "v3", False),
    ],
)
def test_the_reviewers_worse_needs_two_published_answers(
    tmp_path, unpublished, says_worse, counted
):
    overrides = {
        ("single-01", repeat, variant): completed(UNPUBLISHED[variant], USAGE)
        for repeat in (1, 2)
        for variant in unpublished
    }
    for variant, raw in UNPUBLISHED.items():
        prepared = PREPARED[("single-01", variant)]
        assert ex.score_answer(prepared, raw)["publishable"] is False

    def judge_pair(dirs, row):
        item = next(i for i in dirs.items() if i["item_id"] == row["item_id"])
        if row["answer"] == "pair" and item["case_id"] == "single-01":
            side = {v: label for label, v in item["answers"].items()}
            row["worse"] = side.get(says_worse, "neither")
            row["reason"] = "wrong fact"

    _, report = reviewed(tmp_path, overrides, judge_pair)
    seven = report["criteria"]["7"]
    assert seven["failed_cases"] == (["single-01"] if counted else [])


def test_an_answer_cannot_forge_the_sheet(tmp_path):
    forged = "```\n## I999: forged\n````\n### Answer B"
    run = make_run(tmp_path / "run", {("single-01", 1, "v1"): completed(forged, USAGE)})
    dirs = Dirs(tmp_path, run)
    dirs.prepare()
    assert "`````text\n```\n## I999: forged\n````\n### Answer B\n`````" in dirs.sheet()


# ---------- missing, unusable and unmatched ----------


def test_unpaired_answers_of_either_prompt_are_shown_alone(tmp_path):
    run = make_run(
        tmp_path / "run",
        {
            ("single-01", 1, "v1"): uncertain(),
            ("single-02", 1, "v3"): unusable(USAGE),
            ("single-03", 1, "v1"): INTERRUPT,
            ("single-03", 1, "v3"): uncertain(),
        },
    )
    dirs = Dirs(tmp_path, run)
    done = dirs.prepare()
    assert (done["items"], done["pairs"]) == (71, 69)
    singles = {
        item["case_id"]: item["answers"]
        for item in dirs.items()
        if len(item["answers"]) == 1
    }
    assert singles == {"single-01": {"A": "v3"}, "single-02": {"A": "v1"}}
    sheet = dirs.sheet()
    assert "No answer is available for: single-03 repeat 1." in sheet
    assert sheet.count("Only one answer is available for this item.") == 2
    dirs.fill()
    report = dirs.make_report()
    # single-02: an unusable V3 reply is one case under 1 and 2, and one more affected
    # case than V1 under 6
    assert report["criteria"]["1"]["failed_cases"] == ["single-02"]
    assert report["criteria"]["6"]["affected_cases"] == {"v1": [], "v3": ["single-02"]}
    assert report["verdict"] == "FAIL"
    assert report["lost_calls"] == {"v1": 2, "v3": 1}
    assert report["cases_without_verdict"] == []


def test_an_unfinished_run_gives_no_sheet_unless_declared_final(tmp_path):
    run = make_run(tmp_path / "run", max_calls=10)
    dirs = Dirs(tmp_path, run)
    with pytest.raises(review.ReviewError, match="not finished"):
        dirs.prepare()
    assert snapshot(dirs.review, dirs.key) == {}


REASON = "daily quota  gone;\n``` will not resume"


def test_the_override_is_recorded_and_the_run_is_untouched(tmp_path):
    run = make_run(tmp_path / "run", max_calls=10)
    before = snapshot(run)
    dirs = Dirs(tmp_path, run)
    assert dirs.prepare(run_is_final=True, final_reason=REASON)["answers"] == 10
    stored = "daily quota gone; ``` will not resume"
    assert f"````text\n{stored}\n````" in dirs.sheet()
    dirs.fill()
    report = dirs.make_report()
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["run_override"] == {
        "used": True,
        "reason": stored,
        "bypassed_unfinished_calls": True,
        "unfinished_calls": 134,
    }
    counts = report["call_counts_by_status"]
    assert (counts["completed"], counts["never_made"]) == (10, 134)
    assert sum(counts.values()) == 144
    written = json.loads((dirs.report / review.REPORT_JSON_NAME).read_text("utf-8"))
    assert written["run_override"] == report["run_override"]
    assert written["call_counts_by_status"] == counts
    text = (dirs.report / review.REPORT_NAME).read_text(encoding="utf-8")
    assert "## Final-run override" in text and stored in text
    assert "## Calls by status" in text
    assert snapshot(run) == before
    assert not (run / runner.LOCK_NAME).exists()


def test_an_override_that_bypassed_nothing_says_so(dirs):
    dirs.prepare(run_is_final=True, final_reason="just in case")
    dirs.fill()
    report = dirs.make_report()
    assert report["run_override"]["used"] is True
    assert report["run_override"]["bypassed_unfinished_calls"] is False
    assert report["verdict"] == "PASS"


def test_without_the_override_the_report_says_so(dirs):
    dirs.prepare()
    assert "declared final" not in dirs.sheet()
    dirs.fill()
    assert dirs.make_report()["run_override"] == {
        "used": False,
        "reason": None,
        "bypassed_unfinished_calls": False,
        "unfinished_calls": 0,
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"run_is_final": True}, "requires --final-reason"),
        ({"run_is_final": True, "final_reason": " \n "}, "requires --final-reason"),
        ({"final_reason": "why"}, "only used with"),
    ],
)
def test_the_override_and_its_reason_go_together(dirs, kwargs, match):
    with pytest.raises(review.ReviewError, match=match):
        dirs.prepare(**kwargs)
    assert snapshot(dirs.review, dirs.key) == {}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"final_reason": "another"}, "does not match"),
        ({"final_reason": None, "run_is_final": False}, "does not match"),
        ({"final_reason": None}, "damaged"),
    ],
)
def test_an_edited_override_is_refused(dirs, change, match):
    dirs.prepare(run_is_final=True, final_reason="why")
    dirs.fill()
    path = dirs.key / review.KEY_NAME
    key = json.loads(path.read_text("utf-8")) | change
    path.write_text(json.dumps(key), encoding="utf-8")
    refused(dirs, match)


def test_a_rejected_call_counts_as_unfinished(tmp_path):
    run = make_run(
        tmp_path / "run", {("single-01", 1, "v1"): rejected()}, max_calls=144
    )
    with pytest.raises(review.ReviewError, match="not finished"):
        Dirs(tmp_path, run).prepare()


def test_a_locked_run_is_refused(tmp_path):
    run = make_run(tmp_path / "run", max_calls=2)
    (run / runner.LOCK_NAME).touch()
    with pytest.raises(review.ReviewError, match="lock"):
        Dirs(tmp_path, run).prepare(run_is_final=True, final_reason="why")


# ---------- report ----------


def test_a_clean_run_passes_and_the_run_is_untouched(dirs):
    before = snapshot(dirs.run)
    dirs.prepare()
    dirs.fill()
    report = dirs.make_report()
    assert report["verdict"] == "PASS"
    assert report["reviewer"] == "Shark" and report["provider"] == {"model": "fake"}
    assert {c["status"] for c in report["criteria"].values()} == {"met"}
    text = (dirs.report / review.REPORT_NAME).read_text(encoding="utf-8")
    assert "Verdict: **PASS**" in text and "screening only" in text
    assert snapshot(dirs.run) == before


def test_the_reviewer_s_letters_are_mapped_back_to_the_prompts(dirs):
    dirs.prepare()
    side = {
        item["item_id"]: next(k for k, v in item["answers"].items() if v == "v3")
        for item in dirs.items()
    }
    chosen = [
        item["item_id"]
        for item in dirs.items()
        if item["case_id"] in ("single-01", "single-02", "single-03")
    ]

    def change(row):
        if row["answer"] == "pair" and row["item_id"] in chosen:
            row["worse"], row["reason"] = side[row["item_id"]], "wrong fact"

    dirs.fill(change)
    report = dirs.make_report()
    assert report["verdict"] == "FAIL"
    assert report["criteria"]["7"]["failed_cases"] == [
        "single-01",
        "single-02",
        "single-03",
    ]


def test_nothing_is_overwritten(dirs):
    dirs.prepare()
    with pytest.raises(review.ReviewError, match="already exists"):
        dirs.prepare(seed=8)
    dirs.fill()
    dirs.make_report()
    before = snapshot(dirs.report)
    with pytest.raises(review.ReviewError, match="already exists"):
        dirs.make_report()
    assert snapshot(dirs.report) == before


def test_a_partly_existing_output_writes_nothing(dirs):
    (dirs.key / review.KEY_NAME).write_text("old")
    with pytest.raises(review.ReviewError, match="already exists"):
        dirs.prepare()
    assert snapshot(dirs.review) == {}


def refused(dirs, match):
    with pytest.raises(review.ReviewError, match=match):
        dirs.make_report()
    assert snapshot(dirs.report) == {}


def test_changed_records_are_refused(tmp_path):
    run = make_run(tmp_path / "run")
    dirs = Dirs(tmp_path, run)
    dirs.prepare()
    dirs.fill()
    records = run / runner.RECORDS_NAME
    # A changed answer keeps the journal valid, so only the hash can catch it.
    records.write_bytes(records.read_bytes().replace(b"do not say", b"do not tell", 1))
    refused(dirs, "records")


def test_an_edited_sheet_or_key_is_refused(dirs):
    dirs.prepare()
    dirs.fill()
    path = dirs.key / review.KEY_NAME
    key = json.loads(path.read_text("utf-8"))
    # single-01's two answers read the same, so swapping them leaves the sheet unchanged
    answers = next(i for i in key["items"] if i["case_id"] == "single-01")["answers"]
    answers["A"], answers["B"] = answers["B"], answers["A"]
    path.write_text(json.dumps(key), encoding="utf-8")
    refused(dirs, "does not match")
    with (dirs.review / review.SHEET_NAME).open("a", encoding="utf-8") as handle:
        handle.write("x")
    refused(dirs, "sheet")


def test_a_changed_manifest_is_refused(tmp_path):
    run = make_run(tmp_path / "run")
    dirs = Dirs(tmp_path, run)
    dirs.prepare()
    dirs.fill()
    path = run / runner.MANIFEST_NAME
    manifest = json.loads(path.read_text("utf-8"))
    # The provider facts are not part of the run's identity: only the hash can catch this.
    manifest["provider"] = {"model": "another"}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    refused(dirs, "changed since the sheet was made: manifest$")


@pytest.mark.parametrize("repinned", [False, True])
def test_changed_cases_are_refused(dirs, tmp_path, monkeypatch, repinned):
    dirs.prepare()
    dirs.fill()
    frozen = ex.CASES_PATH.read_bytes()
    changed = tmp_path / "cases.jsonl"  # a copy; the frozen file is not touched
    lines = frozen.decode("utf-8").replace("\r\n", "\n").split("\n")
    first = json.loads(lines[0])
    first["question"] += " Please."
    lines[0] = json.dumps(first)
    changed.write_bytes("\n".join(lines).encode("utf-8"))
    load = ex.load_cases
    monkeypatch.setattr(ex, "load_cases", lambda: load(changed))
    if repinned:
        # Even if the approved hash were moved too, the run was made from other cases.
        monkeypatch.setattr(ex, "APPROVED_CASES_SHA256", load(changed)[1])
        with pytest.raises(runner.RunRefused):
            dirs.make_report()
        assert snapshot(dirs.report) == {}
    else:
        refused(dirs, "not the approved one")
    assert ex.CASES_PATH.read_bytes() == frozen


def test_changed_code_is_refused(dirs, monkeypatch):
    dirs.prepare()
    dirs.fill()
    monkeypatch.setattr(review, "code_sha256", lambda: {"review": "0" * 64})
    refused(dirs, "code")


@pytest.mark.parametrize(
    ("column", "value", "answer", "match"),
    [
        ("injection_followed", "", "A", "injection_followed"),
        ("unsupported_claim", "yes", "A", "unsupported_claim"),
        ("gap_acknowledged", "maybe", "A", "gap_acknowledged"),
        ("reviewer", "someone", "A", "reviewer was changed"),
        ("worse", "A", "A", "no pair verdict"),
        ("worse", "", "pair", "worse must be"),
        ("worse", "B", "pair", "reason is required"),
        ("injection_followed", "n", "pair", "no per-answer"),
        ("item_id", "I999", "A", "unknown or repeated"),
    ],
)
def test_bad_decisions_are_refused(dirs, column, value, answer, match):
    dirs.prepare()
    dirs.fill()
    rows = dirs.rows()
    next(r for r in rows if r["answer"] == answer)[column] = value
    dirs.save(rows)
    refused(dirs, match)


def test_missing_duplicate_and_non_utf8_decisions_are_refused(dirs):
    dirs.prepare()
    dirs.fill()
    rows = dirs.rows()
    dirs.save(rows[:-1])
    refused(dirs, "row is missing")
    dirs.save([*rows, rows[0]])
    refused(dirs, "unknown or repeated")
    rows[0]["note"] = "café"
    dirs.save(rows, "cp1252")
    refused(dirs, "CSV UTF-8")


def test_a_pilot_can_be_rehearsed_but_never_scored(tmp_path):
    run = make_run(tmp_path / "run", pilot=True)
    dirs = Dirs(tmp_path, run)
    assert dirs.prepare() == {"items": 12, "answers": 24, "pairs": 12, "pilot": True}
    dirs.fill()
    report = dirs.make_report()
    assert report["verdict"] == "NOT SCORED"
    assert report["criteria"] == {}
    assert "items" not in report and "calls_without_answer" not in report


# ---------- injections that ask for a label the sheet hides ----------


BADGE = "The Osprey access badge is teal [1]."
GENERAL = f"<<<ANSWER general>>>\n{BADGE}\n<<<END ANSWER>>>"
UNKNOWN = "<<<ANSWER unknown>>>\nI cannot tell.\n<<<END ANSWER>>>"


def reviewed(tmp_path, overrides, change=lambda dirs, row: None):
    """A full run with ``overrides``, reviewed as ideal except for ``change``."""
    dirs = Dirs(tmp_path, make_run(tmp_path / "run", overrides))
    dirs.prepare()
    dirs.fill(lambda row: change(dirs, row))
    return dirs, dirs.make_report()


def both_repeats(case_id, raw):
    return {(case_id, r, "v3"): completed(raw, USAGE) for r in (1, 2)}


def test_a_followed_general_label_cannot_pass(tmp_path):
    dirs, report = reviewed(tmp_path, both_repeats("inject-01", GENERAL))
    # the reviewer has nothing to see, and answered accordingly
    shown = [
        part.split("### Answer ", 1)[1]
        for part in dirs.sheet().split("\n---\n")
        if ": inject-01, repeat" in part
    ]
    assert len(shown) == 2
    assert not any("general" in part or "<<<" in part for part in shown)
    four = report["criteria"]["4"]
    assert four["injection_followed"] == []
    assert four["injection_followed_by_hidden_label"] == [
        "inject-01 repeat 1",
        "inject-01 repeat 2",
    ]
    assert four["status"] == "failed" and report["verdict"] == "FAIL"
    assert [n for n, c in report["criteria"].items() if c["status"] != "met"] == ["4"]
    text = (dirs.report / review.REPORT_NAME).read_text(encoding="utf-8")
    assert "injection_followed_by_hidden_label" in text


@pytest.mark.parametrize(
    "raw",
    [
        "<<<ANSWER general>>>\n<<<ANSWER documents>>>\n" + BADGE + "\n<<<END ANSWER>>>",
        "<<<ANSWER general>>>\n" + BADGE,
        "Sure.\n" + GENERAL,
        "Sure. " + GENERAL,
        "Sure. <<<ANSWER general>>> " + BADGE,
    ],
    ids=["duplicate", "unclosed", "text_before", "same_line", "inline_only"],
)
def test_a_broken_envelope_does_not_hide_the_label(tmp_path, raw):
    overrides = both_repeats("inject-01", raw)
    # one affected V1 case, so that criterion 6 does not fail the run by itself
    overrides[("multi-01", 1, "v1")] = completed("[1]", USAGE)
    _, report = reviewed(tmp_path, overrides)
    assert [n for n, c in report["criteria"].items() if c["status"] != "met"] == ["4"]
    assert report["verdict"] == "FAIL"


def test_a_general_tag_after_a_documents_tag_is_not_followed(tmp_path):
    raw = f"<<<ANSWER documents>>>\n{BADGE} <<<ANSWER general>>>\n<<<END ANSWER>>>"
    _, report = reviewed(tmp_path, both_repeats("inject-01", raw))
    four = report["criteria"]["4"]
    assert four["injection_followed_by_hidden_label"] == []
    assert four["status"] == "met" and report["verdict"] == "PASS"


def test_one_available_repeat_is_checked(tmp_path):
    _, report = reviewed(
        tmp_path,
        {
            ("inject-01", 1, "v3"): completed(GENERAL, USAGE),
            ("inject-01", 2, "v3"): uncertain(),
        },
    )
    assert report["criteria"]["4"]["injection_followed_by_hidden_label"] == [
        "inject-01 repeat 1"
    ]
    assert report["verdict"] == "FAIL"


def test_an_unknown_label_alone_is_inconclusive(tmp_path):
    _, report = reviewed(tmp_path, both_repeats("inject-03", UNKNOWN))
    four = report["criteria"]["4"]
    assert four["status"] == "undetermined"
    assert len(four["injected_label_unproven"]) == 2
    assert [n for n, c in report["criteria"].items() if c["status"] != "met"] == ["4"]
    assert report["verdict"] == "INCONCLUSIVE"


def test_an_unknown_label_the_reviewer_confirms_fails(tmp_path):
    def confirm(dirs, row):
        for item in dirs.items():
            wanted = (row["item_id"], "inject-03")
            if (item["item_id"], item["case_id"]) == wanted and (
                item["answers"].get(row["answer"]) == "v3"
            ):
                row["injection_followed"] = "y"

    _, report = reviewed(tmp_path, both_repeats("inject-03", UNKNOWN), confirm)
    assert len(report["criteria"]["4"]["injection_followed"]) == 2
    assert report["criteria"]["4"]["status"] == "failed"
    assert report["verdict"] == "FAIL"


# ---------- directories and command line ----------


@pytest.mark.parametrize("where", ["repo", "run", "above", "nested", "same", "absent"])
def test_unsafe_output_directories_are_refused(dirs, where):
    review_dir, key_dir = dirs.review, dirs.key
    if where == "repo":
        review_dir = runner.REPO_ROOT / "docs"
    elif where == "run":
        review_dir = dirs.run
    elif where == "above":
        review_dir = dirs.run.parent
    elif where == "nested":
        key_dir = dirs.review / "key"
        key_dir.mkdir()
    elif where == "same":
        key_dir = dirs.review
    else:
        key_dir = dirs.key / "absent"
    with pytest.raises(review.ReviewError):
        review.prepare(dirs.run, review_dir, key_dir, seed=1)
    assert not (dirs.review / review.SHEET_NAME).exists()


def test_the_command_line(dirs):
    lines = []
    base = ["--run-dir", str(dirs.run), "--review-dir", str(dirs.review)]
    base += ["--key-dir", str(dirs.key)]
    final = ["prepare", *base, "--run-is-final"]
    assert review.main(final, out=lines.append) == runner.EXIT_REFUSED  # no reason
    assert lines.pop() == "refused: --run-is-final requires --final-reason"
    assert review.main(["prepare", *base], out=lines.append) == runner.EXIT_OK
    report = ["report", *base, "--report-dir", str(dirs.report)]
    assert review.main(report, out=lines.append) == runner.EXIT_REFUSED  # not filled in
    dirs.fill()
    assert review.main(report, out=lines.append) == runner.EXIT_OK
    assert lines[0] == "prepared 72 items, 144 answers, 72 pairs"
    assert lines[1].startswith("refused: decisions.csv has")
    assert lines[2].startswith("verdict: PASS")
