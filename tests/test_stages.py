"""The plan / embed / load stages of the company filings (``data_orchestrator.stages``).

Offline: fake vault rows (``DescribedFakeConn``), a local Qdrant (``QdrantStore.local``), the
engine's ``FakeEmbedder``, a fake BM25 encoder and a fake word tokenizer.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import models
from rag_engine.chunking import ChunkingOptions
from rag_engine.embedding import FakeEmbedder, ModelSpec
from rag_engine.schema import point_id
from rag_engine.spool import SpoolError, read_spool
from rag_engine.store import CollectionLayout, QdrantStore

from data_orchestrator import stages
from data_orchestrator.core import FatalRunError
from data_orchestrator.sources.vault import _SELECT_COLUMNS

from .conftest import DescribedFakeConn

# The local Qdrant of these tests creates no real payload index, and says so.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Payload indexes have no effect in the local Qdrant:UserWarning")

CORPUS = "company"
COLLECTION = "company-e5b-v2"
LAYOUT = CollectionLayout()
DIM = 8
SPEC = ModelSpec(name="fake/e5", dim=DIM, passage_prefix="passage: ", query_prefix="query: ")
SKIP = ("EX-31", "EX-32", "EX-10")
#: The commit the fake dense model is "loaded" at (a real embedder's ``model_revision``).
FAKE_REV = "a" * 40

ITEM1 = ("# Item 1. Business\n\nContoso builds cloud software for small businesses and sells it "
         "by subscription through partners in many countries.\n\n")
ITEM4 = "# Item 4. Mine Safety Disclosures\n\nNot applicable.\n\n"   # short: needs min_chunk_word_count=0
ITEM7 = ("# Item 7. Management's Discussion and Analysis\n\nRevenue grew 12 % in fiscal year 2025, "
         "driven by cloud services and by the new analytics suite.\n\n")
EX31 = "# EX-31.1 — Certification\n\nI, Jane Doe, certify that I have reviewed this report.\n"


def _fake(spec=SPEC, revision=FAKE_REV):
    """The engine's ``FakeEmbedder`` at a pinned revision, as ``make_embedder`` gives one."""
    embedder = FakeEmbedder(spec)
    embedder.model_revision = revision
    return embedder


class FakeTokenizer:
    """One token per whitespace word, plus two special tokens."""

    def encode(self, text: str) -> list[int]:
        return [0] * (len(text.split()) + 2)


class FakeSparse:
    """A BM25-like encoder: one index per distinct word (a hash), weight = count."""

    def __init__(self, avg_len: float = 256.0):
        self.avg_len = avg_len
        self.calls = 0

    @property
    def parameters(self) -> dict:
        return {"model": "Qdrant/bm25", "revision": "f" * 40, "language": "english",
                "k": 1.2, "b": 0.75, "avg_len": self.avg_len, "token_max_length": 40}

    def encode_passages(self, texts):
        self.calls += 1
        out = []
        for text in texts:
            counts: dict[int, float] = {}
            for word in text.lower().split():
                index = sum(word.encode()) * 31 + len(word)
                counts[index] = counts.get(index, 0.0) + 1.0
            indices = sorted(counts)
            out.append(models.SparseVector(indices=indices, values=[counts[i] for i in indices]))
        return out

    def encode_query(self, text):  # pragma: no cover - not used by the stages
        return self.encode_passages([text])[0]


class FormulaSparse(FakeSparse):
    """BM25 as fastembed computes it, on whitespace words (a term = a lower-cased word): each
    distinct term weighs ``f (k + 1) / (f + k (1 - b + b |d| / avg_len))``. Records ``|d|`` of
    every passage it encodes."""

    def __init__(self, avg_len: float = 256.0, k: float = 1.2, b: float = 0.75):
        super().__init__(avg_len)
        self.k, self.b = k, b
        self.lengths: list[int] = []

    @property
    def parameters(self) -> dict:
        return {**super().parameters, "k": self.k, "b": self.b}

    def vector(self, words):
        counts: dict[int, int] = {}
        for word in words:
            index = sum(word.encode()) * 31 + len(word) + 7 * len(set(word))
            counts[index] = counts.get(index, 0) + 1
        norm = self.k * (1 - self.b + self.b * len(words) / self.avg_len)
        indices = sorted(counts)
        return models.SparseVector(indices=indices, values=[
            counts[i] * (self.k + 1) / (counts[i] + norm) for i in indices])

    def encode_passages(self, texts):
        self.calls += 1
        out = []
        for text in texts:
            words = text.lower().split()
            self.lengths.append(len(words))
            out.append(self.vector(words))
        return out


class MemoryLedger:
    """The ledger interface (``in``, ``len``, ``mark``) in memory, recording each mark."""

    def __init__(self, done=()):
        self._done = set(done)
        self.marks: list[tuple[str, int, dict]] = []

    def __contains__(self, doc_id):
        return doc_id in self._done

    def __len__(self):
        return len(self._done)

    def mark(self, doc_id, chunks, payload=None):
        self.marks.append((doc_id, chunks, dict(payload or {})))
        self._done.add(doc_id)


PRIMARY_URL = "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/x.htm"
EX31_URL = "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/ex31.htm"
FIXTURES = Path(__file__).parent / "fixtures"


def _filing(root: Path, doc_id: str, parts, *, year=2025, sidecar=True, schema=1):
    """Write ``raw/<cik>/A1/<year>/<doc_id>.md`` and its sidecar; return their relative paths."""
    rel = Path("raw") / "0000000001" / "A1" / str(year)
    folder = root / rel
    folder.mkdir(parents=True, exist_ok=True)
    markdown = "".join(text for _, _, text in parts)
    (folder / f"{doc_id}.md").write_text(markdown, encoding="utf-8", newline="")
    sections, start = [], 0
    for name, kind, text in parts:
        sections.append({"name": name, "kind": kind, "start": start, "end": start + len(text),
                         "source": "x.htm"})
        start += len(text)
    if sidecar:
        sources = [{"name": "x.htm", "type": "10-K", "url": PRIMARY_URL},
                   {"name": "ex31.htm", "type": "EX-31.1", "url": EX31_URL}]
        for section in sections:
            if section["kind"] == "exhibit":
                section["source"] = "ex31.htm"
        (folder / f"{doc_id}.sections.json").write_text(
            json.dumps({"schema": schema, "title": "t", "form": "10-K", "sections": sections,
                        "sources": sources}),
            encoding="utf-8")
    return str(rel / f"{doc_id}.md"), str(rel / f"{doc_id}.sections.json")


PARTS = [("Item 1", "item", ITEM1), ("Item 4", "item", ITEM4), ("Item 7", "item", ITEM7),
         ("EX-31.1", "exhibit", EX31)]


def _payload(doc_id, **over):
    payload = {"doc_id": doc_id, "corpus": CORPUS, "source_code": "sec", "doc_type": "A1",
               "date": "2025-07-30", "year": 2025, "company": "CONTOSO CORP",
               "sec_form": "10-K", "period_of_report": "2025-06-30",
               "entity_scheme": "cik", "entity_value": "0000000001"}
    payload.update(over)
    return payload


def _markdown_sha256(root: Path, doc_id: str, *, year=2025) -> str:
    """The sha256 of the Markdown ``_filing`` wrote: what the vault's row carries."""
    path = root / "raw" / "0000000001" / "A1" / str(year) / f"{doc_id}.md"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _item(root, doc_id, parts=PARTS, **over) -> stages.WorkItem:
    md, side = _filing(root, doc_id, parts)
    over.setdefault("sha256", _markdown_sha256(root, doc_id))
    payload = _payload(doc_id, **over)
    return stages.WorkItem(doc_id=doc_id, local_path=md, sections_path=side, payload=payload,
                           title=stages.filing_title_of(payload))


@pytest.fixture()
def corpus_root(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    return root


@pytest.fixture()
def spool_dir(tmp_path):
    return tmp_path / "spool"


def _embed(items, corpus_root, spool_dir, *, embedder=None, sparse=None, options=None, **kw):
    return stages.embed_work(
        items, corpus_root=corpus_root, spool_dir=spool_dir,
        embedder=embedder or _fake(), sparse=sparse or FakeSparse(),
        options=options or stages.production_chunking(), tokenizer=FakeTokenizer(),
        skip=SKIP, **kw)


def _identity(sparse=None):
    return stages.CollectionIdentity(
        model=SPEC.name, model_revision=FAKE_REV,
        chunking=stages.production_chunking().version,
        sparse_parameters=(sparse or FakeSparse()).parameters)


def _load(items, spool_dir, store, ledger, *, identity=None, **kw):
    return stages.load_work(items, spool_dir=spool_dir, store=store, collection=COLLECTION,
                            layout=LAYOUT, ledger=ledger, identity=identity or _identity(),
                            dim=DIM, **kw)


def _points(store, collection=COLLECTION):
    points, _ = store.client.scroll(collection, limit=1000, with_payload=True, with_vectors=True)
    return sorted(points, key=lambda p: p.id)


# ---------------------------------------------------------------------------
# Title and production profile
# ---------------------------------------------------------------------------
def test_filing_title_is_the_mcp_format():
    assert stages.filing_title("MICROSOFT CORP", "10-K", "2022-06-30", "2022-07-28") == (
        "MICROSOFT CORP 10-K for the period ended 2022-06-30, filed 2022-07-28")
    assert stages.filing_title("MICROSOFT CORP", "10-K", None, "2022-07-28") == (
        "MICROSOFT CORP 10-K, filed 2022-07-28")
    assert stages.filing_title("MICROSOFT CORP", "10-K", "", "2022-07-28") == (
        "MICROSOFT CORP 10-K, filed 2022-07-28")
    assert stages.filing_title("MICROSOFT CORP", "10-K", "2022-06-30", None) == (
        "MICROSOFT CORP 10-K for the period ended 2022-06-30")


def test_filing_title_of_a_real_manifest_payload_equals_its_sidecar_title():
    """The 0.6.0 manifest fields (company, sec_form, period_of_report, date = filed) give the
    title company-corpus writes in the sidecar."""
    payload = {"company": "MICROSOFT CORP", "sec_form": "10-K", "period_of_report": "2022-06-30",
               "date": "2022-07-28", "title": "MICROSOFT CORP 10-K — 10-K"}
    assert stages.filing_title_of(payload) == (
        "MICROSOFT CORP 10-K for the period ended 2022-06-30, filed 2022-07-28")


@pytest.mark.parametrize("missing", ["company", "sec_form"])
def test_filing_title_of_needs_company_and_form(missing):
    payload = _payload("d1")
    payload[missing] = "  "
    with pytest.raises(ValueError, match=missing):
        stages.filing_title_of(payload)


def test_production_chunking_is_v2_keeping_short_chunks():
    options = stages.production_chunking()
    # The override is in the label, so the identity, the spools and the ledger record it.
    assert options == dataclasses.replace(ChunkingOptions.v2(), min_chunk_word_count=0,
                                          version="v2+min_words=0+year_row_alone")
    assert options.version == "v2+min_words=0+year_row_alone"


#: Every field of the production cut, as the label "v2+min_words=0+year_row_alone" names it
#: (rag-engine 0.3.1). A rag-engine release that changes a default of ``ChunkingOptions.v2()``
#: changes the cut under the same label, and spools or collections of the two cuts would mix
#: unnoticed: this test fails first, so the label is renamed with the new cut.
#:
#: rag-engine b1faa09 added two fields at values that keep the label: ``unicode_form="NFKD"``
#: is the text form of every cut before it (NFKC is v3 only), and ``cleanup_max_passes`` repeats
#: ChunkNorris's base64 cleanup until it settles, which re-cuts only a text that one pass did
#: not settle (a base64 image nested in another, or one whose removal leaves whitespace at an
#: end or three line breaks). The engine keeps the meaning of the v2 label across that commit
#: (its CHANGELOG, Compatibility); the label is kept with it, a decision recorded in MIGRATION.md.
PRODUCTION_CUT = {
    "cleanup_max_passes": 32,
    "context_header": True,
    "context_max_tokens": 120,
    "hard_max_chunk_word_count": 400,
    "max_chunk_token_count": 480,
    "max_chunk_word_count": 200,
    "max_headers_to_use": "h4",
    "min_chunk_word_count": 0,
    "overlap_tokens": 32,
    "repeat_first_row_when_blank_header": True,
    "repeat_head_max_rows": 3,
    "repeat_head_max_tokens": 120,
    "repeat_year_row_alone": True,
    "table_rows_per_chunk": None,
    "unicode_form": "NFKD",
    "year_row_label_max_chars": 48,
    "year_row_label_max_words": 6,
}


def test_the_production_label_names_one_cut():
    fields = dataclasses.asdict(stages.production_chunking())
    assert fields.pop("version") == "v2+min_words=0+year_row_alone"
    assert fields == PRODUCTION_CUT, "the cut changed: rename PRODUCTION_CHUNKING with it"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def test_stage_settings_defaults():
    settings = stages.stage_settings({})
    assert settings.max_missing_lines == 0
    assert settings.check_digit_lines is True
    assert settings.keep_spool is False
    assert settings.skipped_exhibit_types == ("EX-31", "EX-32", "EX-10")


def test_stage_settings_read_the_environment():
    settings = stages.stage_settings({
        stages.MAX_MISSING_LINES_ENV: " 3 ", stages.CHECK_DIGIT_LINES_ENV: "false",
        stages.KEEP_SPOOL_ENV: "yes", "DATA_ORCHESTRATOR_SKIP_EXHIBIT_TYPES": "none"})
    assert (settings.max_missing_lines, settings.check_digit_lines, settings.keep_spool,
            settings.skipped_exhibit_types) == (3, False, True, ())


@pytest.mark.parametrize("env,value", [
    ("DATA_ORCHESTRATOR_COVERAGE_MAX_MISSING_LINES", "-1"),
    ("DATA_ORCHESTRATOR_COVERAGE_MAX_MISSING_LINES", "1.5"),
    ("DATA_ORCHESTRATOR_COVERAGE_MAX_MISSING_LINES", "two"),
    ("DATA_ORCHESTRATOR_COVERAGE_CHECK_DIGIT_LINES", "maybe"),
    ("DATA_ORCHESTRATOR_KEEP_SPOOL", "2"),
    ("DATA_ORCHESTRATOR_SKIP_EXHIBIT_TYPES", "Item 7"),
])
def test_stage_settings_refuse_a_bad_value_naming_the_variable(env, value):
    with pytest.raises(ValueError, match=env):
        stages.stage_settings({env: value})


# ---------------------------------------------------------------------------
# Work list
# ---------------------------------------------------------------------------
def _row(doc_id="d1", **over):
    row = {
        "doc_id": doc_id, "corpus": CORPUS, "source_code": "sec", "doc_type": "A1",
        "title": "CONTOSO CORP 10-K — 10-K", "date": date(2025, 7, 30), "year": 2025,
        "language": "en", "sha256": "ab", "provenance": "edgar_submissions",
        "document_url": "https://www.sec.gov/x.htm", "source_url": "https://www.sec.gov/i.htm",
        "mime_type": "text/markdown", "date_precision": "day", "date_kind": "publication",
        "entity_scheme": "cik", "entity_value": "0000000001",
        "local_path": f"raw/0000000001/A1/2025/{doc_id}.md",
        "extra": {"company": "CONTOSO CORP", "sec_form": "10-K", "period_of_report": "2025-06-30",
                  "cik": "0000000001", "accepted_at": "2025-07-30T16:06:19-04:00",
                  "markdown_path": f"raw/0000000001/A1/2025/{doc_id}.md",
                  "sections_path": f"raw/0000000001/A1/2025/{doc_id}.sections.json",
                  "sources": [{"seq": 1, "type": "10-K"}]},
    }
    row.update(over)
    return row


def _conn(rows):
    return DescribedFakeConn(rows=[tuple(r[c] for c in _SELECT_COLUMNS) for r in rows],
                             columns=_SELECT_COLUMNS)


def test_plan_selects_unindexed_a1_in_years():
    conn = _conn([_row("d1"), _row("d2")])
    work = stages.plan_work(conn, corpus=CORPUS, collection=COLLECTION, doc_types=("A1",),
                            year_min=2016, year_max=2025, limit=None)
    sql, params = conn.executed[0]
    assert "LEFT JOIN rag_ingestions r" in sql and "r.doc_id IS NULL" in sql
    assert params["collection"] == COLLECTION and params["corpus"] == CORPUS
    assert params["doctypes"] == ["A1"]
    assert (params["year_min"], params["year_max"]) == (2016, 2025)
    assert params["supported_mimes"] == ["text/markdown"]          # Markdown filings only
    assert [w.doc_id for w in work] == ["d1", "d2"]
    first = work[0]
    assert first.local_path == "raw/0000000001/A1/2025/d1.md"
    assert first.sections_path == "raw/0000000001/A1/2025/d1.sections.json"
    assert first.title == "CONTOSO CORP 10-K for the period ended 2025-06-30, filed 2025-07-30"
    for key in ("sources", "sections_path", "markdown_path"):     # never in a payload
        assert key not in first.payload
    assert first.payload["accepted_at"] == "2025-07-30T16:06:19-04:00"
    assert first.payload["date"] == "2025-07-30"
    assert {w.collection for w in work} == {COLLECTION} and "collection" not in first.payload


def test_plan_limit_caps_the_work_list():
    conn = _conn([_row("d1"), _row("d2"), _row("d3")])
    work = stages.plan_work(conn, corpus=CORPUS, collection=COLLECTION, doc_types=("A1",),
                            year_min=None, year_max=None, limit=2)
    assert [w.doc_id for w in work] == ["d1", "d2"]


def test_plan_names_the_rows_it_cannot_plan_and_goes_on():
    no_sidecar = _row("d2")
    no_sidecar["extra"] = {k: v for k, v in no_sidecar["extra"].items() if k != "sections_path"}
    bad_path = _row("d3", local_path="/etc/passwd.md")
    bad_sidecar = _row("d4")
    bad_sidecar["extra"] = {**bad_sidecar["extra"], "sections_path": "../x.sections.json"}
    no_company = _row("d5")
    no_company["extra"] = {k: v for k, v in no_company["extra"].items() if k != "company"}
    refused: list = []
    work = stages.plan_work(_conn([_row("d1"), no_sidecar, bad_path, bad_sidecar, no_company,
                                   _row("d6")]),
                            corpus=CORPUS, collection=COLLECTION, doc_types=("A1",),
                            year_min=None, year_max=None, limit=None, refused=refused)
    assert [w.doc_id for w in work] == ["d1", "d6"]
    reasons = dict(refused)
    assert set(reasons) == {"d2", "d3", "d4", "d5"}
    assert "sections_path" in reasons["d2"]
    assert "local_path" in reasons["d3"]
    assert "sections_path" in reasons["d4"]
    assert "company" in reasons["d5"]


def test_the_work_file_round_trips(tmp_path, corpus_root):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2", period_of_report=None)]
    path = tmp_path / "work.jsonl"
    stages.write_work(path, items)
    assert stages.read_work(path) == items
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_read_work_takes_a_work_list_written_before_the_collection_field(tmp_path, corpus_root):
    item = _item(corpus_root, "d1")
    line = json.loads(item.to_json())
    del line["collection"]
    path = tmp_path / "work.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    assert stages.read_work(path) == [item] and item.collection is None


@pytest.mark.parametrize("value", ["", "  ", 3])
def test_read_work_refuses_a_collection_that_is_no_name(tmp_path, corpus_root, value):
    line = {**json.loads(_item(corpus_root, "d1").to_json()), "collection": value}
    path = tmp_path / "work.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: collection"):
        stages.read_work(path)


def test_read_work_names_a_bad_line(tmp_path):
    path = tmp_path / "work.jsonl"
    path.write_text('{"doc_id": "d1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        stages.read_work(path)


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------
def test_read_sections_gives_each_section_the_url_of_its_source_document():
    """A real company-corpus 0.6.0 sidecar (ORCL 10-K FY2023): each section's ``source`` is
    looked up in ``sources`` (by name) and its ``url`` becomes the section's url, so an exhibit
    cites its own document and an Item the primary document."""
    path = FIXTURES / "company_sidecar" / "98c65b54973c1ed4.sections.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    sections = stages.read_sections(path)
    urls = {s["name"]: s["url"] for s in data["sources"]}
    assert len(sections) == len(data["sections"])
    base = "https://www.sec.gov/Archives/edgar/data/1341439/000095017023028914/"
    by_name = {s.name: s for s in sections}
    assert by_name["Item 1"].url == base + "orcl-20230531.htm"
    assert by_name["EX-23.01"].url == base + "orcl-ex23_01.htm"
    assert by_name["EX-99.2"].url == base + "orcl-ex99_2.htm"
    for raw, section in zip(data["sections"], sections):
        assert section.url == urls[raw["source"]]


def _sidecar(tmp_path, sections, sources):
    path = tmp_path / "x.sections.json"
    path.write_text(json.dumps({"schema": 1, "sections": sections, "sources": sources}),
                    encoding="utf-8")
    return path


def test_read_sections_an_empty_url_or_no_source_is_none(tmp_path):
    """A part of a split complete submission (before ~2001) has an empty url: the section gets
    none, and its points keep the row's ``source_url``. No ``source`` key: none either."""
    path = _sidecar(tmp_path, [
        {"name": "Item 1", "kind": "item", "start": 0, "end": 5, "source": "0001.txt-1"},
        {"name": "Other", "kind": "other", "start": 5, "end": 9}],
        [{"name": "0001.txt-1", "type": "10-K", "url": ""}])
    assert [s.url for s in stages.read_sections(path)] == [None, None]


def test_read_sections_refuses_a_source_missing_from_the_inventory(tmp_path):
    path = _sidecar(tmp_path, [{"name": "EX-13", "kind": "exhibit", "start": 0, "end": 5,
                                "source": "ex13.htm"}],
                    [{"name": "x.htm", "type": "10-K", "url": "https://example.com/x.htm"}])
    with pytest.raises(ValueError, match="ex13.htm"):
        stages.read_sections(path)


def test_an_exhibit_s_points_cite_its_own_document(corpus_root, spool_dir):
    """Spec 5.9: ``source_url`` is the section's source document, ``document_url`` stays the
    filing's primary document (the row's)."""
    item = _item(corpus_root, "d1", parts=[("Item 1", "item", ITEM1),
                                           ("EX-13", "exhibit", EX31)],
                 source_url="https://www.sec.gov/index.htm", document_url=PRIMARY_URL)
    _embed([item], corpus_root, spool_dir)
    points, _ = read_spool(stages.spool_path(spool_dir, "d1"))
    by_section = {p["section"]: p for p in points.payloads}
    assert by_section["EX-13"]["source_url"] == EX31_URL
    assert by_section["Item 1"]["source_url"] == PRIMARY_URL
    assert {p["document_url"] for p in points.payloads} == {PRIMARY_URL}


@pytest.mark.parametrize("avg_len", [256.0, 80.0, 3.0])
@pytest.mark.parametrize("words", [
    [], ["revenue"], ["revenue", "revenue", "revenue"],
    "the cloud revenue grew and the cloud margin grew too".split(),
    [f"w{i % 37}" for i in range(450)],
])
def test_bm25_term_count_inverts_the_passage_weights(words, avg_len):
    """|d| is read back exactly from a passage vector and the encoder's k, b and avg_len."""
    sparse = FormulaSparse(avg_len=avg_len)
    vector = sparse.vector(words)
    assert stages.bm25_term_count(vector.indices, vector.values, sparse.parameters) == len(words)


def test_bm25_term_count_is_unknown_when_length_is_not_weighted():
    sparse = FormulaSparse(b=1.0)
    vector = sparse.vector(["a", "b", "b"])
    assert stages.bm25_term_count(vector.indices, vector.values, sparse.parameters) is None
    assert stages.bm25_term_count([], [], None) is None


def test_embed_measures_the_bm25_terms_per_chunk(corpus_root, spool_dir):
    """The measure the pilot sets RAG_ENGINE_SPARSE_AVG_LEN from: the mean and median term
    count of the chunks, read from the spools (those embedded now and those kept)."""
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2", parts=PARTS[:2])]
    sparse = FormulaSparse()
    stats = _embed(items, corpus_root, spool_dir, sparse=sparse)
    lengths = sorted(sparse.lengths)
    assert stats.bm25_chunks == len(lengths) == stats.chunks
    assert stats.bm25_terms_mean == pytest.approx(sum(lengths) / len(lengths))
    mid = len(lengths) // 2
    median = lengths[mid] if len(lengths) % 2 else (lengths[mid - 1] + lengths[mid]) / 2
    assert stats.bm25_terms_median == median
    again = _embed(items, corpus_root, spool_dir, sparse=FormulaSparse())
    assert again.docs_skipped == 2
    assert (again.bm25_chunks, again.bm25_terms_mean, again.bm25_terms_median) == (
        stats.bm25_chunks, stats.bm25_terms_mean, stats.bm25_terms_median)


def test_no_bm25_measure_without_chunks():
    stats = stages.StageStats()
    assert (stats.bm25_chunks, stats.bm25_terms_mean, stats.bm25_terms_median) == (0, None, None)


def test_embed_without_vault_or_qdrant(monkeypatch, corpus_root, spool_dir):
    """embed needs no vault and no Qdrant: both raise if touched."""
    import psycopg2

    from data_orchestrator import vault

    def touched(*a, **k):
        raise AssertionError("embed touched the vault or Qdrant")

    monkeypatch.setattr(psycopg2, "connect", touched)
    monkeypatch.setattr(vault, "connect", touched)
    monkeypatch.setattr(QdrantStore, "__init__", touched)
    monkeypatch.setattr(QdrantStore, "local", touched)
    stats = _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    assert (stats.docs_seen, stats.docs_done, stats.docs_failed) == (1, 1, 0)
    points, meta = read_spool(stages.spool_path(spool_dir, "d1"))
    assert meta["doc_id"] == "d1" and meta["chunking"] == "v2+min_words=0+year_row_alone"
    assert meta["model_revision"] == FAKE_REV   # the revision the embedder loaded
    assert meta["sparse_parameters"] == FakeSparse().parameters
    assert meta["model"] == SPEC.name
    assert stats.chunks == len(points.ids) > 0


def test_embed_writes_section_points_with_the_title_and_skips_exhibits(corpus_root, spool_dir):
    item = _item(corpus_root, "d1")
    _embed([item], corpus_root, spool_dir)
    points, _ = read_spool(stages.spool_path(spool_dir, "d1"))
    sections = [p["section"] for p in points.payloads]
    assert "EX-31.1" not in sections                       # skipped exhibit type
    assert {"Item 1", "Item 4", "Item 7"} <= set(sections)  # Item 4 kept: min_chunk_word_count=0
    assert points.coverage["skipped_sections"] == ["EX-31.1"]
    assert all(p["context"].startswith(item.title) for p in points.payloads)
    assert points.ids == [point_id("d1", 0, n) for n in range(len(points.ids))]
    assert points.payloads[0]["filename"] == "d1.md"
    assert points.payloads[0]["company"] == "CONTOSO CORP"


def test_embed_resumes_and_rewrites_bad_spool(corpus_root, spool_dir):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items, corpus_root, spool_dir)
    embedder = _fake()
    again = _embed(items, corpus_root, spool_dir, embedder=embedder)
    assert (again.docs_skipped, again.docs_done, embedder.calls) == (2, 0, [])

    # A spool truncated by a killed process is rewritten, the other one is kept.
    bad = stages.spool_path(spool_dir, "d2")
    bad.write_bytes(bad.read_bytes()[:100])
    with pytest.raises(SpoolError):
        read_spool(bad)
    embedder = _fake()
    third = _embed(items, corpus_root, spool_dir, embedder=embedder)
    assert (third.docs_skipped, third.docs_done, third.spools_rewritten) == (1, 1, 1)
    read_spool(bad)  # whole again
    assert embedder.calls and all("Contoso" in c or "Revenue" in c or "Not applicable" in c
                                  or "Item" in c for c in embedder.calls)


def test_embed_re_embeds_a_filing_converted_again(corpus_root, spool_dir):
    """The spool is kept only for the same Markdown: a filing re-converted between two runs
    (a ``refetch``: another ``sha256`` in the work list) is embedded again."""
    _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    old_sha = _markdown_sha256(corpus_root, "d1")
    same = _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    assert (same.docs_skipped, same.spools_rewritten) == (1, 0)
    embedder = _fake()
    reconverted = [("Item 1", "item", ITEM1.replace("partners", "resellers"))] + PARTS[1:]
    changed = _embed([_item(corpus_root, "d1", parts=reconverted)], corpus_root, spool_dir,
                     embedder=embedder)
    new_sha = _markdown_sha256(corpus_root, "d1")
    assert new_sha != old_sha
    assert (changed.docs_skipped, changed.docs_done, changed.spools_rewritten) == (0, 1, 1)
    assert embedder.calls
    points, _ = read_spool(stages.spool_path(spool_dir, "d1"))
    assert {p["sha256"] for p in points.payloads} == {new_sha}


def _payloads(spool_dir, doc_id="d1"):
    return read_spool(stages.spool_path(spool_dir, doc_id))[0].payloads


@pytest.mark.parametrize("before,after,key,value", [
    ({}, {"date": "2025-08-14"}, "date", "2025-08-14"),
    ({}, {"company": "CONTOSO HOLDINGS INC"}, "company", "CONTOSO HOLDINGS INC"),
    ({}, {"accepted_at": "2025-07-30T16:06:19-04:00"}, "accepted_at", "2025-07-30T16:06:19-04:00"),
    ({"accepted_at": "2025-07-30T16:06:19-04:00"}, {}, "accepted_at", None),      # withdrawn
    ({"notes": [{"seq": 1}]}, {"notes": [{"seq": 2}]}, "notes", [{"seq": 2}]),
], ids=["date", "company", "added", "withdrawn", "nested"])
def test_embed_re_embeds_a_filing_whose_metadata_was_corrected(corpus_root, spool_dir, before,
                                                               after, key, value):
    """Same Markdown, another payload in the work item (the vault corrected the row, plan ran
    again): the spool's points, and the title embedded with their text, are the old ones."""
    _embed([_item(corpus_root, "d1", **before)], corpus_root, spool_dir)
    item = _item(corpus_root, "d1", **after)
    embedder = _fake()
    stats = _embed([item], corpus_root, spool_dir, embedder=embedder)
    assert (stats.docs_skipped, stats.docs_done, stats.spools_rewritten) == (0, 1, 1)
    assert embedder.calls
    assert all(p.get(key) == value for p in _payloads(spool_dir))
    assert all(p["context"].startswith(item.title) for p in _payloads(spool_dir))


def test_embed_keeps_a_spool_whose_payload_differs_only_in_form(tmp_path, corpus_root, spool_dir,
                                                                store):
    """The work list of a later plan, for a row nobody corrected: other key order (nested too),
    a null where the key was absent and the reverse, another ``source_url`` (each section's
    points carry their own). Nothing is embedded again, and the spool loads."""
    sources = {"seq": 1, "type": "10-K", "url": PRIMARY_URL}
    old = _item(corpus_root, "d1", ticker=None, primary=sources, source_url=PRIMARY_URL)
    _embed([old], corpus_root, spool_dir)
    path = stages.spool_path(spool_dir, "d1")
    assert _payloads(spool_dir)[0]["ticker"] is None        # a null stored on the points
    payload = {k: v for k, v in reversed(old.payload.items()) if k != "ticker"}
    payload.update(primary=dict(reversed(sources.items())), accepted_at=None,
                   source_url="https://www.sec.gov/another-index.htm")
    work = tmp_path / "work.jsonl"
    stages.write_work(work, [dataclasses.replace(old, payload=payload)])
    before = path.stat().st_mtime_ns
    embedder = _fake()
    stats = _embed(stages.read_work(work), corpus_root, spool_dir, embedder=embedder)
    assert (stats.docs_skipped, stats.docs_done, embedder.calls) == (1, 0, [])
    assert path.stat().st_mtime_ns == before
    loaded = _load(stages.read_work(work), spool_dir, store, MemoryLedger())
    assert (loaded.docs_done, loaded.docs_failed) == (1, 0)


def _sidecar_sha256(root: Path, item) -> str:
    return hashlib.sha256((root / item.sections_path).read_bytes()).hexdigest()


def _item_with_sidecar_hash(root, doc_id="d1", **over):
    """An item whose row names its sidecar's hash, as company-corpus writes it."""
    item = _item(root, doc_id, **over)
    item.payload["sections_sha256"] = _sidecar_sha256(root, item)
    return item


def _merge_item_4_into_item_1(root, item):
    """The same Markdown with another sidecar: Item 1 swallows Item 4 (it still tiles)."""
    path = root / item.sections_path
    data = json.loads(path.read_text(encoding="utf-8"))
    first, second = data["sections"][:2]
    first["end"] = second["end"]
    del data["sections"][1]
    path.write_text(json.dumps(data), encoding="utf-8")


def test_embed_fails_a_filing_whose_sidecar_is_not_the_one_its_row_names(corpus_root, spool_dir):
    ok, stale = _item_with_sidecar_hash(corpus_root, "d1"), _item_with_sidecar_hash(corpus_root,
                                                                                    "d2")
    _merge_item_4_into_item_1(corpus_root, stale)
    named, found = stale.payload["sections_sha256"], _sidecar_sha256(corpus_root, stale)
    stats = _embed([stale, ok], corpus_root, spool_dir)
    assert (stats.docs_done, stats.docs_failed) == (1, 1)
    (doc_id, message), = stats.errors
    assert doc_id == "d2" and "sidecar" in message and named in message and found in message
    assert not stages.spool_path(spool_dir, "d2").exists()
    assert {p["section"] for p in _payloads(spool_dir)} == {"Item 1", "Item 4", "Item 7"}


def test_embed_re_embeds_a_filing_whose_sidecar_was_redone(corpus_root, spool_dir):
    """Same Markdown, a corrected sidecar (another ``sections_sha256`` in the work item)."""
    old = _item(corpus_root, "d1")
    _merge_item_4_into_item_1(corpus_root, old)
    old.payload["sections_sha256"] = _sidecar_sha256(corpus_root, old)
    _embed([old], corpus_root, spool_dir)
    assert {p["section"] for p in _payloads(spool_dir)} == {"Item 1", "Item 7"}
    stats = _embed([_item_with_sidecar_hash(corpus_root)], corpus_root, spool_dir)
    assert (stats.docs_skipped, stats.spools_rewritten) == (0, 1)
    assert {p["section"] for p in _payloads(spool_dir)} == {"Item 1", "Item 4", "Item 7"}


def test_embed_rewrites_an_empty_spool_it_cannot_check(corpus_root, spool_dir):
    """A spool with no chunk carries no payload to compare: it is written again (cheap: no
    chunk means nothing to encode)."""
    parts = [("EX-31.1", "exhibit", EX31)]          # skipped: no chunk
    _embed([_item(corpus_root, "d1", parts=parts)], corpus_root, spool_dir)
    again = _embed([_item(corpus_root, "d1", parts=parts)], corpus_root, spool_dir)
    assert (again.docs_skipped, again.docs_empty, again.spools_rewritten) == (0, 1, 1)


def test_embed_rewrites_a_spool_of_other_sparse_parameters(corpus_root, spool_dir):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir, sparse=FakeSparse(avg_len=256.0))
    stats = _embed(items, corpus_root, spool_dir, sparse=FakeSparse(avg_len=80.0))
    assert (stats.docs_done, stats.spools_rewritten) == (1, 1)
    _, meta = read_spool(stages.spool_path(spool_dir, "d1"))
    assert meta["sparse_parameters"]["avg_len"] == 80.0


def test_coverage_refusal_counted_no_spool(corpus_root, spool_dir):
    """Under plain v2 (min_chunk_word_count=15) the short Item 4 gives no chunk: the coverage
    gate refuses the filing; it is counted apart, named, and gets no spool."""
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2",
                                             parts=[("Item 1", "item", ITEM1),
                                                    ("Item 7", "item", ITEM7)])]
    stats = _embed(items, corpus_root, spool_dir, options=ChunkingOptions.v2())
    assert (stats.docs_refused_coverage, stats.docs_failed, stats.docs_done) == (1, 0, 1)
    assert [doc_id for doc_id, _ in stats.refused_coverage] == ["d1"]
    assert "Item 4" in stats.refused_coverage[0][1]
    assert not stages.spool_path(spool_dir, "d1").exists()
    assert stages.spool_path(spool_dir, "d2").exists()


def test_embed_fails_a_filing_whose_markdown_is_not_the_one_its_sha256_names(corpus_root,
                                                                           spool_dir):
    """The Markdown read must be the one the work item's ``sha256`` names: a copy converted
    again after plan (or a stale one) would give points whose payload ``sha256`` is not the
    hash of their text. That filing fails by name; the run goes on."""
    ok = _item(corpus_root, "d1")
    stale = _item(corpus_root, "d2", sha256="1" * 64)
    stats = _embed([stale, ok], corpus_root, spool_dir)
    assert (stats.docs_done, stats.docs_failed) == (1, 1)
    assert [doc_id for doc_id, _ in stats.errors] == ["d2"]
    assert "sha256" in stats.errors[0][1] and "1" * 64 in stats.errors[0][1]
    assert not stages.spool_path(spool_dir, "d2").exists()
    points, _ = read_spool(stages.spool_path(spool_dir, "d1"))
    assert {p["sha256"] for p in points.payloads} == {_markdown_sha256(corpus_root, "d1")}


def test_a_sha256_mismatch_removes_the_filing_s_stale_spool(corpus_root, spool_dir):
    """A filing failed for its Markdown's sha256 keeps no spool: load must not pick up the
    spool of an earlier Markdown for it."""
    _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    path = stages.spool_path(spool_dir, "d1")
    assert path.exists()
    stats = _embed([_item(corpus_root, "d1", sha256="1" * 64)], corpus_root, spool_dir)
    assert not path.exists()
    assert stats.docs_failed == 1 and "sha256" in stats.errors[0][1]
    assert stats.spools_removed == 1


def test_any_failure_removes_a_pre_existing_spool_that_does_not_match(corpus_root, spool_dir):
    """A filing converted again whose new copy cannot be read (here: no sidecar, read before
    the sha256 check) fails, and the spool of its earlier Markdown is removed and counted:
    load must not pick it up for the new sha256."""
    _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    path = stages.spool_path(spool_dir, "d1")
    assert path.exists()
    reconverted = [("Item 1", "item", ITEM1.replace("partners", "resellers"))] + PARTS[1:]
    item = _item(corpus_root, "d1", parts=reconverted)
    (corpus_root / item.sections_path).unlink()
    stats = _embed([item], corpus_root, spool_dir)
    assert not path.exists()
    assert (stats.docs_failed, stats.spools_removed) == (1, 1)
    assert "sections.json" in stats.errors[0][1]


def test_a_failure_without_a_spool_removes_nothing(corpus_root, spool_dir):
    item = _item(corpus_root, "d1")
    (corpus_root / item.sections_path).unlink()
    stats = _embed([item], corpus_root, spool_dir)
    assert (stats.docs_failed, stats.spools_removed) == (1, 0)


def test_a_kept_spool_is_never_removed(corpus_root, spool_dir):
    """A spool that matches is kept before any file of the filing is read: a sidecar gone
    since does not touch it."""
    item = _item(corpus_root, "d1")
    _embed([item], corpus_root, spool_dir)
    (corpus_root / item.sections_path).unlink()
    stats = _embed([item], corpus_root, spool_dir)
    assert stages.spool_path(spool_dir, "d1").exists()
    assert (stats.docs_skipped, stats.docs_failed, stats.spools_removed) == (1, 0, 0)


def _undeletable(monkeypatch, path):
    """``Path.unlink`` of ``path`` raises ``PermissionError``; any other path unlinks."""
    real = Path.unlink

    def unlink(self, *args, **kwargs):
        if self == path:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)


def test_a_stale_spool_that_cannot_be_removed_is_named_and_the_run_goes_on(
        corpus_root, spool_dir, monkeypatch, capsys):
    _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    path = stages.spool_path(spool_dir, "d1")
    reconverted = [("Item 1", "item", ITEM1.replace("partners", "resellers"))] + PARTS[1:]
    item = _item(corpus_root, "d1", parts=reconverted)
    (corpus_root / item.sections_path).unlink()
    _undeletable(monkeypatch, path)
    stats = _embed([item, _item(corpus_root, "d2")], corpus_root, spool_dir)
    assert path.exists()
    assert (stats.docs_failed, stats.docs_done, stats.spools_removed) == (1, 1, 0)
    message = dict(stats.errors)["d1"]
    assert "sections.json" in message and "not removed" in message
    assert "Permission denied" in message
    err = capsys.readouterr().err
    assert "d1" in err and "not removed" in err


def test_a_refused_filing_s_spool_that_cannot_be_removed_is_named(corpus_root, spool_dir,
                                                                    monkeypatch, capsys):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir)
    path = stages.spool_path(spool_dir, "d1")
    path.write_bytes(b"not a spool")
    _undeletable(monkeypatch, path)
    stats = _embed(items, corpus_root, spool_dir, options=ChunkingOptions.v2())
    assert path.exists()
    assert (stats.docs_refused_coverage, stats.docs_failed, stats.spools_removed) == (1, 0, 0)
    assert "not removed" in stats.refused_coverage[0][1]
    assert "not removed" in capsys.readouterr().err


def _refusals(spool_dir):
    path = spool_dir / stages.COVERAGE_REFUSALS_FILE
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_every_coverage_refusal_is_written_in_full_beside_the_spools(corpus_root, spool_dir,
                                                                     monkeypatch):
    """The run report names at most ``DATA_ORCHESTRATOR_REPORT_DOC_IDS`` refused filings and
    no lost line: each refusal (doc_id, section, every lost line) goes, whole, to one JSON
    line of a file beside the spools. Outcome and counts do not change."""
    from data_orchestrator import cli

    monkeypatch.setenv("DATA_ORCHESTRATOR_REPORT_DOC_IDS", "1")
    refused = [_item(corpus_root, f"r{i}") for i in range(3)]
    ok = _item(corpus_root, "ok", parts=[("Item 1", "item", ITEM1), ("Item 7", "item", ITEM7)])
    stats = _embed([*refused, ok], corpus_root, spool_dir, options=ChunkingOptions.v2())
    assert (stats.docs_refused_coverage, stats.docs_done, stats.docs_failed) == (3, 1, 0)
    lines = _refusals(spool_dir)
    assert [line["doc_id"] for line in lines] == ["r0", "r1", "r2"]
    for line in lines:
        assert line["section"] == "Item 4"
        assert line["missing_lines"] == ["# Item 4. Mine Safety Disclosures", "Not applicable."]
        assert line["missing"] == 2
        assert "Item 4" in line["message"]
    assert len({line["run_started_at"] for line in lines}) == 1
    report = cli._stage_report("embed", stats, "2026-12-09T00:00:00+00:00", corpus=CORPUS,
                               ratio=0.1)
    assert report["refused_coverage_doc_ids"] == ["r0"]        # the report keeps its cap
    assert report["totals"]["docs_refused_coverage"] == 3

    # A later run appends its own refusals; nothing of the earlier run is lost.
    _embed(refused[:1], corpus_root, spool_dir, options=ChunkingOptions.v2())
    lines = _refusals(spool_dir)
    assert [line["doc_id"] for line in lines] == ["r0", "r1", "r2", "r0"]


def test_a_refusal_that_cannot_be_written_is_reported_and_the_run_goes_on(corpus_root,
                                                                          spool_dir):
    """The refusal file is a report: failing to write it changes no count or outcome. The
    refusal is counted as always, the write failure is named, and the run goes on."""
    (spool_dir / stages.COVERAGE_REFUSALS_FILE).mkdir(parents=True)   # cannot be appended to
    refused = _item(corpus_root, "r0")
    ok = _item(corpus_root, "ok", parts=[("Item 1", "item", ITEM1), ("Item 7", "item", ITEM7)])
    stats = _embed([refused, ok], corpus_root, spool_dir, options=ChunkingOptions.v2())
    assert (stats.docs_refused_coverage, stats.docs_done, stats.docs_failed) == (1, 1, 0)
    assert [doc_id for doc_id, _ in stats.refused_coverage] == ["r0"]
    assert stats.errors == []
    assert [doc_id for doc_id, _ in stats.refusals_not_written] == ["r0"]
    assert "Error" in stats.refusals_not_written[0][1]
    assert stats.refused_coverage_file is None


def test_no_refusal_file_without_a_refusal(corpus_root, spool_dir):
    _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    assert not (spool_dir / stages.COVERAGE_REFUSALS_FILE).exists()


def test_a_fatal_error_in_embed_carries_the_statistics_so_far(corpus_root, spool_dir):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]

    def on_progress(stats, item, status):
        if item.doc_id == "d2":
            raise RuntimeError("disk gone")

    with pytest.raises(RuntimeError) as info:
        _embed(items, corpus_root, spool_dir, on_progress=on_progress)
    stats = stages.interrupted_stage_stats(info.value)
    assert stats is not None and (stats.docs_seen, stats.docs_done) == (2, 2)


def test_coverage_max_missing_lines_is_a_parameter(corpus_root, spool_dir):
    items = [_item(corpus_root, "d1")]
    stats = _embed(items, corpus_root, spool_dir, options=ChunkingOptions.v2(),
                   max_missing_lines=5)
    assert (stats.docs_refused_coverage, stats.docs_done) == (0, 1)


def test_a_coverage_refusal_removes_a_stale_spool(corpus_root, spool_dir):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir)  # production profile: spooled
    path = stages.spool_path(spool_dir, "d1")
    path.write_bytes(b"not a spool")       # unreadable: embed redoes it
    stats = _embed(items, corpus_root, spool_dir, options=ChunkingOptions.v2())
    assert not path.exists()
    assert (stats.docs_refused_coverage, stats.spools_removed) == (1, 1)


def test_a_filing_without_sidecar_or_tiling_is_named_and_the_run_goes_on(corpus_root, spool_dir):
    ok = _item(corpus_root, "d1")
    no_sidecar = _item(corpus_root, "d2")
    (corpus_root / no_sidecar.sections_path).unlink()
    gap = _item(corpus_root, "d3")
    side = corpus_root / gap.sections_path
    data = json.loads(side.read_text(encoding="utf-8"))
    data["sections"][1]["start"] += 1      # a gap: the sections no longer tile the Markdown
    side.write_text(json.dumps(data), encoding="utf-8")
    old_schema = _item(corpus_root, "d4")
    side = corpus_root / old_schema.sections_path
    data = json.loads(side.read_text(encoding="utf-8"))
    data["schema"] = 2
    side.write_text(json.dumps(data), encoding="utf-8")
    no_md = _item(corpus_root, "d5")
    (corpus_root / no_md.local_path).unlink()

    stats = _embed([no_sidecar, gap, old_schema, no_md, ok], corpus_root, spool_dir)
    assert (stats.docs_done, stats.docs_failed) == (1, 4)
    errors = dict(stats.errors)
    assert set(errors) == {"d2", "d3", "d4", "d5"}
    assert "sections.json" in errors["d2"]
    assert "tile" in errors["d3"]
    assert "schema" in errors["d4"]
    assert "d5.md" in errors["d5"]
    assert [p.name for p in sorted(spool_dir.iterdir())] == ["d1.npz"]


def test_embed_refuses_a_path_leaving_the_corpus_root(corpus_root, spool_dir):
    item = dataclasses.replace(_item(corpus_root, "d1"), local_path="../outside.md")
    stats = _embed([item], corpus_root, spool_dir)
    assert stats.docs_failed == 1 and "local_path" in stats.errors[0][1]


def test_spool_path_refuses_a_doc_id_that_is_no_file_name(spool_dir):
    for doc_id in ("../x", "a/b", "", ".hidden", "a\\b"):
        with pytest.raises(ValueError, match="doc_id"):
            stages.spool_path(spool_dir, doc_id)
    assert stages.spool_path(spool_dir, "77ea34f459ed444b") == spool_dir / "77ea34f459ed444b.npz"


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------
@pytest.fixture()
def store(tmp_path):
    return QdrantStore.local(tmp_path / "qdrant")


def test_load_marks_ledger_and_deletes_spool(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items, corpus_root, spool_dir)
    ledger = MemoryLedger()
    stats = _load(items, spool_dir, store, ledger)
    assert (stats.docs_done, stats.docs_failed) == (2, 0)
    assert [m[0] for m in ledger.marks] == ["d1", "d2"]
    _doc_id, chunks, payload = ledger.marks[0]
    assert chunks > 0
    assert payload["chunking"] == "v2+min_words=0+year_row_alone"
    assert payload["sparse"] == "Qdrant/bm25@" + "f" * 40
    assert payload["source_code"] == "sec"
    assert payload["coverage"]["chunks"] == chunks
    assert set(payload["coverage"]) >= {"lines", "missing", "chunks"}
    assert not any(spool_dir.iterdir())                       # spools deleted
    points = _points(store)
    assert len(points) == stats.chunks == sum(m[1] for m in ledger.marks)
    assert set(points[0].vector) == {"dense", "bm25"}
    assert {p.payload["doc_id"] for p in points} == {"d1", "d2"}
    # The collection records what its vectors depend on.
    recorded = stages.recorded_identity(store, COLLECTION)
    assert recorded == _identity()


def test_load_keep_spool(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir)
    _load(items, spool_dir, store, MemoryLedger(), keep_spool=True)
    assert stages.spool_path(spool_dir, "d1").exists()


def test_load_skips_already_ingested(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items, corpus_root, spool_dir)
    ledger = MemoryLedger(done={"d1"})
    stats = _load(items, spool_dir, store, ledger)
    assert (stats.docs_skipped, stats.docs_done) == (1, 1)
    assert [m[0] for m in ledger.marks] == ["d2"]
    assert {p.payload["doc_id"] for p in _points(store)} == {"d2"}


def test_load_counts_a_filing_without_spool_apart(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items[:1], corpus_root, spool_dir)
    ledger = MemoryLedger()
    stats = _load(items, spool_dir, store, ledger)
    assert (stats.docs_done, stats.docs_no_spool, stats.docs_failed) == (1, 1, 0)
    assert [m[0] for m in ledger.marks] == ["d1"]


def test_load_refuses_a_truncated_spool_by_name(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items, corpus_root, spool_dir)
    bad = stages.spool_path(spool_dir, "d1")
    bad.write_bytes(bad.read_bytes()[:200])
    ledger = MemoryLedger()
    stats = _load(items, spool_dir, store, ledger)
    assert (stats.docs_done, stats.docs_failed) == (1, 1)
    doc_id, message = stats.errors[0]
    assert doc_id == "d1" and "SpoolError" in message and "unreadable" in message
    assert [m[0] for m in ledger.marks] == ["d2"]
    assert bad.exists()                                        # kept for the next run


class FlakyStore:
    """A store whose ``upsert`` raises once, after writing nothing."""

    def __init__(self, store, fail_doc):
        self._store = store
        self._fail_doc = fail_doc
        self.failed = False

    def __getattr__(self, name):
        return getattr(self._store, name)

    def upsert(self, collection, points, batch_size=None):
        points = list(points)
        if not self.failed and points and points[0].payload["doc_id"] == self._fail_doc:
            self.failed = True
            raise ConnectionError("Qdrant went away")
        return self._store.upsert(collection, points, batch_size=batch_size)


def test_a_load_that_raises_midway_marks_nothing_keeps_the_spool_and_the_rerun_completes(
        corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2"), _item(corpus_root, "d3")]
    _embed(items, corpus_root, spool_dir)
    ledger = MemoryLedger()
    flaky = FlakyStore(store, "d2")
    stats = _load(items, spool_dir, flaky, ledger)
    assert (stats.docs_done, stats.docs_failed) == (2, 1)
    assert stats.errors[0][0] == "d2" and "Qdrant went away" in stats.errors[0][1]
    assert [m[0] for m in ledger.marks] == ["d1", "d3"]
    assert [p.name for p in spool_dir.iterdir()] == ["d2.npz"]
    again = _load(items, spool_dir, flaky, ledger)
    assert (again.docs_skipped, again.docs_done, again.docs_failed) == (2, 1, 0)
    assert [m[0] for m in ledger.marks] == ["d1", "d3", "d2"]
    assert not any(spool_dir.iterdir())


def test_an_undeletable_spool_is_reported_not_fatal(corpus_root, spool_dir, store, monkeypatch):
    """The filing is loaded and recorded; a spool that cannot be deleted afterwards is named,
    and the next run (which skips the filing, already in the ledger) goes on too."""
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items, corpus_root, spool_dir)
    real = Path.unlink

    def unlink(self, *a, **k):
        if self.name == "d1.npz":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", unlink)
    ledger = MemoryLedger()
    stats = _load(items, spool_dir, store, ledger)
    assert (stats.docs_done, stats.docs_failed) == (2, 0)
    assert [m[0] for m in ledger.marks] == ["d1", "d2"]
    assert [d for d, _ in stats.spools_not_removed] == ["d1"]
    assert "Permission denied" in stats.spools_not_removed[0][1]
    again = _load(items, spool_dir, store, ledger)
    assert (again.docs_skipped, again.docs_failed) == (2, 0)
    assert [d for d, _ in again.spools_not_removed] == ["d1"]


class PartialStore(FlakyStore):
    """A store whose ``upsert`` writes the first point of the failing filing, then raises."""

    def upsert(self, collection, points, batch_size=None):
        points = list(points)
        if not self.failed and points and points[0].payload["doc_id"] == self._fail_doc:
            self.failed = True
            self._store.upsert(collection, points[:1], batch_size=batch_size)
            raise ConnectionError("Qdrant went away mid-batch")
        return self._store.upsert(collection, points, batch_size=batch_size)


def test_a_load_that_fails_after_part_of_a_filing_is_written_completes_on_rerun(
        corpus_root, spool_dir, store):
    """Points already in, no record: the spool is kept, and the rerun upserts the whole spool
    (deterministic ids), leaving exactly its points, one record, and no spool."""
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items, corpus_root, spool_dir)
    spooled, _ = read_spool(stages.spool_path(spool_dir, "d2"))
    assert len(spooled.ids) > 1
    ledger = MemoryLedger()
    partial = PartialStore(store, "d2")
    stats = _load(items, spool_dir, partial, ledger)
    assert (stats.docs_done, stats.docs_failed) == (1, 1)
    assert "mid-batch" in stats.errors[0][1]
    d2 = [p for p in _points(store) if p.payload["doc_id"] == "d2"]
    assert len(d2) == 1                                     # a partial filing in Qdrant
    assert [m[0] for m in ledger.marks] == ["d1"]
    assert stages.spool_path(spool_dir, "d2").exists()
    again = _load(items, spool_dir, partial, ledger)
    assert (again.docs_skipped, again.docs_done, again.docs_failed) == (1, 1, 0)
    d2 = [p for p in _points(store) if p.payload["doc_id"] == "d2"]
    assert sorted(p.id for p in d2) == sorted(spooled.ids)
    assert [m[0] for m in ledger.marks] == ["d1", "d2"]
    assert not any(spool_dir.iterdir())


def test_the_point_in_time_fields_reach_the_spool_and_qdrant(corpus_root, spool_dir, store):
    """Spec review focus: ``accepted_at`` (with its offset), ``date_start`` and ``date_end``
    are on every spooled point and every loaded one."""
    accepted = "2025-07-30T16:06:19-04:00"
    item = _item(corpus_root, "d1", accepted_at=accepted, date_precision="day")
    _embed([item], corpus_root, spool_dir)
    points, _ = read_spool(stages.spool_path(spool_dir, "d1"))
    expected = {"accepted_at": accepted, "date": "2025-07-30",
                "date_start": "2025-07-30T00:00:00Z", "date_end": "2025-07-30T00:00:00Z"}
    for payload in points.payloads:
        assert {k: payload.get(k) for k in expected} == expected
    _load([item], spool_dir, store, MemoryLedger())
    loaded = _points(store)
    assert loaded and all({k: p.payload.get(k) for k in expected} == expected for p in loaded)


def test_a_ledger_failure_leaves_the_spool_for_the_next_run(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir)

    class BrokenLedger(MemoryLedger):
        def mark(self, doc_id, chunks, payload=None):
            raise RuntimeError("FK violation")

    stats = _load(items, spool_dir, store, BrokenLedger())
    assert stats.docs_failed == 1 and "FK violation" in stats.errors[0][1]
    assert stages.spool_path(spool_dir, "d1").exists()


def test_a_fatal_ledger_error_ends_the_load(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items, corpus_root, spool_dir)

    class LostLedger(MemoryLedger):
        def mark(self, doc_id, chunks, payload=None):
            raise FatalRunError("vault session lost")

    with pytest.raises(FatalRunError) as info:
        _load(items, spool_dir, store, LostLedger())
    assert stages.interrupted_stage_stats(info.value).docs_seen == 1
    assert stages.spool_path(spool_dir, "d1").exists()


def test_sparse_parameter_mismatch_refused(corpus_root, spool_dir, store):
    """The collection records the BM25 parameters of its first load; a spool encoded with
    other parameters is refused (not loaded, not marked, kept)."""
    first = [_item(corpus_root, "d1")]
    _embed(first, corpus_root, spool_dir, sparse=FakeSparse(avg_len=256.0))
    _load(first, spool_dir, store, MemoryLedger())
    second = [_item(corpus_root, "d2")]
    _embed(second, corpus_root, spool_dir, sparse=FakeSparse(avg_len=80.0))
    ledger = MemoryLedger()
    stats = _load(second, spool_dir, store, ledger, identity=_identity(FakeSparse(avg_len=80.0)))
    assert (stats.docs_done, stats.docs_failed) == (0, 1)
    message = stats.errors[0][1]
    assert "identity" in message and "sparse_parameters" in message
    assert ledger.marks == []
    assert stages.spool_path(spool_dir, "d2").exists()
    assert {p.payload["doc_id"] for p in _points(store)} == {"d1"}
    assert stages.recorded_identity(store, COLLECTION).sparse_parameters["avg_len"] == 256.0


def test_load_refuses_a_spool_of_another_markdown(corpus_root, spool_dir, store):
    """A spool embedded before the filing was converted again (planned again: a new sha256 in
    the work item) is refused by name: not loaded, not marked, kept."""
    _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    old_sha = _markdown_sha256(corpus_root, "d1")
    reconverted = [("Item 1", "item", ITEM1.replace("partners", "resellers"))] + PARTS[1:]
    item = _item(corpus_root, "d1", parts=reconverted)      # plan again: the new sha256
    assert item.payload["sha256"] != old_sha
    ledger = MemoryLedger()
    stats = _load([item], spool_dir, store, ledger)
    assert (stats.docs_done, stats.docs_failed) == (0, 1)
    message = stats.errors[0][1]
    assert "identity" in message and "sha256" in message and old_sha in message
    assert ledger.marks == []
    assert stages.spool_path(spool_dir, "d1").exists()
    assert _points(store) == []


@pytest.mark.parametrize("over,keys", [
    ({"date": "2025-08-14", "company": "CONTOSO HOLDINGS INC"}, "company, date"),
    ({"sections_sha256": "2" * 64}, "sections_sha256"),
])
def test_load_refuses_a_spool_of_other_metadata(corpus_root, spool_dir, store, over, keys):
    """A spool embedded before the row was corrected, or its sidecar redone (planned again,
    not embedded again): refused by name, not loaded, not marked, kept."""
    embedded = _item_with_sidecar_hash(corpus_root)
    _embed([embedded], corpus_root, spool_dir)
    ledger = MemoryLedger()
    item = dataclasses.replace(embedded, payload={**embedded.payload, **over})
    stats = _load([item], spool_dir, store, ledger)
    assert (stats.docs_done, stats.docs_failed) == (0, 1)
    message = stats.errors[0][1]
    assert "identity" in message and f"{keys} differ" in message and "embed again" in message
    assert ledger.marks == [] and _points(store) == []
    assert stages.spool_path(spool_dir, "d1").exists()


def test_the_identity_is_recorded_only_once_a_spool_matches_it(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir, sparse=FakeSparse(avg_len=80.0))
    stats = _load(items, spool_dir, store, MemoryLedger())   # local identity: avg_len 256
    assert stats.docs_failed == 1
    assert stages.recorded_identity(store, COLLECTION) is None


def test_an_empty_collection_s_identity_is_recorded_again(corpus_root, spool_dir, store):
    """A first load that failed after recording leaves an empty collection with an identity:
    a run with corrected settings re-records it (a collection with no point holds no vector
    to protect)."""
    stale = _identity(FakeSparse(avg_len=80.0))
    stages.prepare_collection(store, COLLECTION, DIM, layout=LAYOUT)
    stages.record_identity(store, COLLECTION, stale)
    stages.check_identity(store, COLLECTION, _identity())     # empty: any identity passes
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir)
    stats = _load(items, spool_dir, store, MemoryLedger())
    assert (stats.docs_done, stats.docs_failed) == (1, 0)
    assert stages.recorded_identity(store, COLLECTION) == _identity()
    # With points in, it is fixed: the stale identity is refused from now on.
    with pytest.raises(stages.CollectionIdentityError, match="avg_len"):
        stages.check_identity(store, COLLECTION, stale)
    assert stages.target_identity(store, COLLECTION, stale) == _identity()


def test_target_identity_is_this_run_s_for_a_missing_or_empty_collection(store):
    assert stages.target_identity(store, "nothing-here", _identity()) == _identity()


def test_load_refuses_a_collection_with_points_and_no_recorded_identity(corpus_root, spool_dir,
                                                                        store):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir)
    _load(items, spool_dir, store, MemoryLedger(), keep_spool=True)
    store.client.update_collection(COLLECTION, metadata={stages.IDENTITY_METADATA_KEY: None})
    assert stages.recorded_identity(store, COLLECTION) is None
    with pytest.raises(stages.CollectionIdentityError, match="no recorded identity"):
        _load(items, spool_dir, store, MemoryLedger())


def test_check_identity_refuses_local_settings_that_differ(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir)
    _load(items, spool_dir, store, MemoryLedger())
    stages.check_identity(store, COLLECTION, _identity())   # same: fine
    with pytest.raises(stages.CollectionIdentityError, match="avg_len"):
        stages.check_identity(store, COLLECTION, _identity(FakeSparse(avg_len=80.0)))
    stages.check_identity(store, "missing-collection", _identity())   # nothing recorded: fine


def test_a_zero_chunk_spool_removes_the_points_and_is_marked_empty(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, spool_dir)
    _load(items, spool_dir, store, MemoryLedger())
    assert _points(store)
    empty = [_item(corpus_root, "d1", parts=[("EX-31.1", "exhibit", EX31)])]  # all skipped
    _embed(empty, corpus_root, spool_dir)
    ledger = MemoryLedger()
    stats = _load(empty, spool_dir, store, ledger)
    assert (stats.docs_empty, stats.docs_done) == (1, 0)
    assert ledger.marks[0][:2] == ("d1", 0)
    assert _points(store) == []


def test_load_creates_the_hybrid_collection_with_the_company_indexes(corpus_root, spool_dir,
                                                                     store, monkeypatch):
    calls = []
    from data_orchestrator import core

    real = core.prepare_collection

    def spy(*a, **k):
        calls.append((a[1:], k))
        return real(*a, **k)

    monkeypatch.setattr(stages, "prepare_collection", spy)
    _load([], spool_dir, store, MemoryLedger())
    assert calls == [((COLLECTION, DIM), {"layout": LAYOUT})]


def test_load_checks_the_lock_before_each_filing(corpus_root, spool_dir, store):
    items = [_item(corpus_root, "d1"), _item(corpus_root, "d2")]
    _embed(items, corpus_root, spool_dir)
    seen = []

    def guard():
        seen.append(len(seen))
        if len(seen) == 2:
            raise FatalRunError("lock lost")

    with pytest.raises(FatalRunError, match="lock lost"):
        _load(items, spool_dir, store, MemoryLedger(), guard=guard)
    assert stages.spool_path(spool_dir, "d2").exists()


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------
def _vectors(points):
    return [(p.id, p.payload["text"], p.payload["section"],
             np.round(np.asarray(p.vector["dense"]), 5).tolist(),
             list(p.vector["bm25"].indices)) for p in points]


def test_pipeline_equals_three_stages(tmp_path, corpus_root):
    _filing(corpus_root, "d1", PARTS)
    _filing(corpus_root, "d2", PARTS[:3])
    rows = [_row(d, sha256=_markdown_sha256(corpus_root, d)) for d in ("d1", "d2")]
    when = "2026-12-03T10:00:00"

    # Three stages, through the work file.
    store_a = QdrantStore.local(tmp_path / "qa")
    ledger_a = MemoryLedger()
    work = stages.plan_work(_conn(rows), corpus=CORPUS, collection=COLLECTION,
                            doc_types=("A1",), year_min=2016, year_max=2025, limit=None)
    stages.write_work(tmp_path / "work-a.jsonl", work)
    stages.embed_work(stages.read_work(tmp_path / "work-a.jsonl"), corpus_root=corpus_root,
                      spool_dir=tmp_path / "spool-a", embedder=_fake(),
                      sparse=FakeSparse(), options=stages.production_chunking(),
                      tokenizer=FakeTokenizer(), skip=SKIP, ingestion_date=when)
    stages.load_work(stages.read_work(tmp_path / "work-a.jsonl"), spool_dir=tmp_path / "spool-a",
                     store=store_a, collection=COLLECTION, layout=LAYOUT, ledger=ledger_a,
                     identity=_identity(), dim=DIM)

    # The pipeline.
    store_b = QdrantStore.local(tmp_path / "qb")
    ledger_b = MemoryLedger()
    result = stages.run_pipeline(
        _conn(rows), corpus=CORPUS, collection=COLLECTION, doc_types=("A1",), year_min=2016,
        year_max=2025, limit=None, work_path=tmp_path / "work-b.jsonl",
        spool_dir=tmp_path / "spool-b", corpus_root=corpus_root, embedder=_fake(),
        sparse=FakeSparse(), options=stages.production_chunking(), tokenizer=FakeTokenizer(),
        skip=SKIP, store=store_b, layout=LAYOUT, ledger=ledger_b, identity=_identity(), dim=DIM,
        ingestion_date=when)
    assert result.load.docs_done == 2
    assert [w.doc_id for w in result.work] == ["d1", "d2"]
    assert (tmp_path / "work-a.jsonl").read_bytes() == (tmp_path / "work-b.jsonl").read_bytes()
    assert ledger_a.marks == ledger_b.marks
    points_a, points_b = _points(store_a), _points(store_b)
    assert [p.payload for p in points_a] == [p.payload for p in points_b]
    assert _vectors(points_a) == _vectors(points_b)


def test_the_pipeline_reopens_the_vault_session_between_embed_and_load(tmp_path, corpus_root,
                                                                       store):
    """Hours of embedding may outlive the vault session: ``reconnect`` is called once, after
    embed and before load, and load uses the ledger and the lock guard it returns."""
    _filing(corpus_root, "d1", PARTS)
    events = []
    stale, fresh = MemoryLedger(), MemoryLedger()

    def stale_guard():
        raise FatalRunError("the old session is gone")

    def reconnect():
        events.append("reconnect")
        return fresh, lambda: events.append("guard")

    def on_stage(name, value):
        events.append(name)

    result = stages.run_pipeline(
        _conn([_row("d1", sha256=_markdown_sha256(corpus_root, "d1"))]), corpus=CORPUS,
        collection=COLLECTION, doc_types=("A1",),
        year_min=None, year_max=None, limit=None, work_path=tmp_path / "w.jsonl",
        spool_dir=tmp_path / "s", corpus_root=corpus_root, embedder=_fake(),
        sparse=FakeSparse(), options=stages.production_chunking(), tokenizer=FakeTokenizer(),
        skip=SKIP, store=store, layout=LAYOUT, ledger=stale, identity=_identity(), dim=DIM,
        guard=stale_guard, reconnect=reconnect, on_stage=on_stage)
    assert result.load.docs_done == 1
    assert events == ["plan", "reconnect", "embed", "guard", "load"]
    assert stale.marks == [] and [m[0] for m in fresh.marks] == ["d1"]


def test_pipeline_refuses_settings_that_differ_from_the_collection_before_embedding(
        tmp_path, corpus_root, store):
    _filing(corpus_root, "d1", PARTS)
    items = [_item(corpus_root, "d1")]
    _embed(items, corpus_root, tmp_path / "s0")
    _load(items, tmp_path / "s0", store, MemoryLedger())
    embedder = _fake()
    with pytest.raises(stages.CollectionIdentityError):
        stages.run_pipeline(
            _conn([_row("d2")]), corpus=CORPUS, collection=COLLECTION, doc_types=("A1",),
            year_min=None, year_max=None, limit=None, work_path=tmp_path / "w.jsonl",
            spool_dir=tmp_path / "s1", corpus_root=corpus_root, embedder=embedder,
            sparse=FakeSparse(avg_len=80.0), options=stages.production_chunking(),
            tokenizer=FakeTokenizer(), skip=SKIP, store=store, layout=LAYOUT,
            ledger=MemoryLedger(), identity=_identity(FakeSparse(avg_len=80.0)), dim=DIM)
    assert embedder.calls == []


# ---------------------------------------------------------------------------
# Identity helpers
# ---------------------------------------------------------------------------
def test_sparse_parameters_of_the_settings_have_the_encoder_keys():
    from rag_engine.config import Settings

    params = stages.sparse_parameters(Settings(sparse_avg_len=91.5))
    assert set(params) == set(FakeSparse().parameters)
    assert params["avg_len"] == 91.5 and params["model"] == "Qdrant/bm25"
    assert isinstance(params["k"], float) and isinstance(params["token_max_length"], int)


def test_dense_model_revision_is_the_one_make_embedder_requests(monkeypatch):
    """The load host's expected dense revision is what the engine's torch factory passes for
    each model (the onnx query side's commit for a table model of the same repository, None
    otherwise), so that settings and spools agree without loading the model."""
    import rag_engine.embedding as engine_embedding
    from rag_engine.config import Settings
    from rag_engine.embedding import ONNX_MODELS

    requested = {}

    class Recorder:
        def __init__(self, spec, **kwargs):
            requested[spec.name] = kwargs.get("revision")

    monkeypatch.setattr(engine_embedding, "TorchEmbedder", Recorder)
    names = [*ONNX_MODELS, "some/other-model"]
    for name in names:
        engine_embedding.make_embedder(Settings(model_name=name, model_dim=8))
        assert stages.dense_model_revision(name) == requested[name], name
    pinned = ONNX_MODELS["intfloat/multilingual-e5-base"].revision
    assert stages.dense_model_revision("intfloat/multilingual-e5-base") == pinned
    assert stages.dense_model_revision("INTFLOAT/multilingual-e5-base") == pinned
    assert stages.dense_model_revision("some/other-model") is None


@pytest.mark.parametrize("revision", [None, "main", "A" * 40, "a" * 39, 42])
def test_embed_refuses_a_dense_revision_that_is_not_a_commit(corpus_root, spool_dir, revision):
    """A branch name or no revision must never define a collection: embed stops before any
    filing, with nothing written and no encoder call."""
    embedder = _fake(revision=revision)
    sparse = FakeSparse()
    with pytest.raises(stages.UnpinnedModelError, match="40"):
        _embed([_item(corpus_root, "d1")], corpus_root, spool_dir, embedder=embedder,
               sparse=sparse)
    assert embedder.calls == [] and sparse.calls == 0
    assert not spool_dir.exists() or not any(spool_dir.iterdir())


def test_settings_identity_records_the_requested_revision():
    from rag_engine.config import Settings
    from rag_engine.embedding import ONNX_MODELS

    identity = stages.settings_identity(Settings(model_name="intfloat/multilingual-e5-base"))
    assert identity.model_revision == ONNX_MODELS["intfloat/multilingual-e5-base"].revision
    assert identity.chunking == "v2+min_words=0+year_row_alone"
    with pytest.raises(stages.UnpinnedModelError, match="some/other-model"):
        stages.require_pinned(stages.settings_identity(
            Settings(model_name="some/other-model", model_dim=8)))


def test_load_never_records_an_identity_whose_revision_is_not_a_commit(corpus_root, spool_dir,
                                                                       store):
    """Defence in depth: a spool written by hand at a branch name matches an identity at that
    branch, but the collection refuses to record it (nothing written)."""
    from rag_engine.spool import write_spool

    _embed([_item(corpus_root, "d1")], corpus_root, spool_dir)
    path = stages.spool_path(spool_dir, "d1")
    points, meta = read_spool(path)
    write_spool(path, points, doc_id="d1", model=meta["model"], model_revision="main",
                chunking=meta["chunking"], sparse_parameters=meta["sparse_parameters"],
                layout=LAYOUT, dim=DIM)
    identity = dataclasses.replace(_identity(), model_revision="main")
    with pytest.raises(stages.CollectionIdentityError, match="main"):
        _load([_item(corpus_root, "d1")], spool_dir, store, MemoryLedger(), identity=identity)
    assert stages.recorded_identity(store, COLLECTION) is None
    assert store.count(COLLECTION) == 0


def test_pipeline_refuses_an_embedder_at_another_revision_than_the_identity(tmp_path,
                                                                           corpus_root, store):
    embedder = _fake(revision="b" * 40)
    with pytest.raises(stages.CollectionIdentityError, match="model_revision"):
        stages.run_pipeline(
            _conn([_row("d1")]), corpus=CORPUS, collection=COLLECTION, doc_types=("A1",),
            year_min=None, year_max=None, limit=None, work_path=tmp_path / "w.jsonl",
            spool_dir=tmp_path / "s1", corpus_root=corpus_root, embedder=embedder,
            sparse=FakeSparse(), options=stages.production_chunking(),
            tokenizer=FakeTokenizer(), skip=SKIP, store=store, layout=LAYOUT,
            ledger=MemoryLedger(), identity=_identity(), dim=DIM)
    assert embedder.calls == [] and not (tmp_path / "w.jsonl").exists()


def test_embedding_version_names_chunking_and_sparse_model():
    identity = _identity()
    assert stages.embedding_version(identity) == (
        "e5-prefixes-v1+chunking-v2+min_words=0+year_row_alone+Qdrant/bm25@" + "f" * 7)
