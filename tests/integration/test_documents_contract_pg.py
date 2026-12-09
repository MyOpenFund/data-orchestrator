"""The vault's identity (corpus, doc_id), against a real Postgres at the
schema of vault 12ffd11 (documents contract 1.0.0): two corpora may both
have a doc_id, and every read and write of this repo tells them apart."""
import hashlib
import json
import os

import psycopg2
import pytest

from data_orchestrator import sync_metadata as sm
from data_orchestrator.sources.vault import build_selection_sql
from data_orchestrator.vault import VaultLedger, VaultSchemaTooOld

from .conftest import insert_documents

pytestmark = pytest.mark.integration

SHARED = "shared-collection"  # a collection both corpora write to, for the test only


def _ledger(conn, corpus, collection=SHARED):
    return VaultLedger(conn, collection=collection, corpus=corpus, embedding_model="m",
                       embedding_version="v")


@pytest.fixture()
def two_corpora(clean_pg):
    insert_documents(clean_pg, [
        {"doc_id": "same", "corpus": "central-bank", "source_code": "ecb",
         "mime_type": "application/pdf", "local_path": "raw/ecb/same.pdf",
         "date": "2016-07-01", "year": 2016, "date_precision": "month"},
        {"doc_id": "same", "corpus": "company", "source_code": "sec",
         "mime_type": "application/pdf", "local_path": "raw/0000320193/A1/2024/same.pdf",
         "date": "2024-11-01", "year": 2024, "date_precision": "day",
         "entity_scheme": "cik", "entity_value": "0000320193"},
    ])
    conn = psycopg2.connect(clean_pg)
    try:
        yield conn
    finally:
        conn.close()


def test_a_document_of_one_corpus_does_not_hide_the_same_doc_id_of_another(two_corpora):
    _ledger(two_corpora, "central-bank").mark("same", 3, {"source_code": "ecb"})
    for corpus, selected in (("central-bank", []), ("company", ["same"])):
        sql, params = build_selection_sql(corpus, SHARED)
        with two_corpora.cursor() as cur:
            cur.execute(sql, params)
            assert [r[0] for r in cur.fetchall()] == selected, corpus
    two_corpora.rollback()
    assert "same" in _ledger(two_corpora, "central-bank")
    assert "same" not in _ledger(two_corpora, "company")  # the resume set is per corpus


def test_mark_upserts_on_the_vault_s_key(two_corpora):
    led = _ledger(two_corpora, "company", "company-e5b-v1")
    led.mark("same", 3, {"source_code": "sec"})
    led.mark("same", 5, {"source_code": "sec"})  # a re-ingestion: same row, updated
    with two_corpora.cursor() as cur:
        cur.execute("SELECT corpus, doc_id, collection, chunk_count FROM rag_ingestions")
        assert cur.fetchall() == [("company", "same", "company-e5b-v1", 5)]


def test_the_ledger_rows_join_the_document_of_their_own_corpus(two_corpora):
    _ledger(two_corpora, "company", "company-e5b-v1").mark("same", 3, {})
    (row,) = sm.ledger_rows(two_corpora, "company", "company-e5b-v1")
    assert row["source_code"] == "sec" and row["entity_value"] == "0000320193"
    assert row["date_precision"] == "day"


def test_a_vault_before_the_contract_stops_the_run_with_its_reason(clean_pg):
    conn = psycopg2.connect(clean_pg)
    conn.autocommit = True
    with conn.cursor() as cur:  # rag_ingestions as vault 2d0457e had it
        cur.execute("DROP TABLE rag_ingestions; CREATE TABLE rag_ingestions ("
                    "doc_id TEXT NOT NULL, collection TEXT NOT NULL, corpus TEXT NOT NULL, "
                    "source_code TEXT, embedding_model TEXT NOT NULL, embedding_version TEXT, "
                    "chunk_count INTEGER NOT NULL, ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(), "
                    "PRIMARY KEY (doc_id, collection))")
    conn.autocommit = False
    insert_documents(clean_pg, [{"doc_id": "d", "corpus": "central-bank"}])
    led = _ledger(conn, "central-bank")
    with pytest.raises(VaultSchemaTooOld, match="predates the documents contract"):
        led.mark("d", 1, {})
    with conn.cursor() as cur:  # the connection is healthy again
        cur.execute("SELECT 1")
    conn.close()


E5 = "intfloat/multilingual-e5-base"
FILED_ACCEPTED = "2024-11-01T06:01:36-04:00"
EX21_URL = ("https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/"
            "aapl-20240928_ex21.htm")
# A 10-K in company-corpus 0.6.0 form: the Markdown and its sections sidecar (the shape of
# tests/fixtures/company_sidecar), the exhibit cut from its own EDGAR document.
FILING_PARTS = (
    ("Item 1", "item", "aapl-20240928.htm",
     ("# Item 1. Business\n\nThe Company designs, manufactures and markets smartphones, "
      "personal computers, tablets, wearables and accessories, and sells a variety of related "
      "services.\n\n")),
    ("Item 7", "item", "aapl-20240928.htm",
     ("# Item 7. Management's Discussion and Analysis\n\nTotal net sales increased 2 % "
      "during 2024 compared to 2023, driven by higher net sales of Services.\n\n")),
    ("EX-21.1", "exhibit", "aapl-20240928_ex21.htm",
     ("# EX-21.1 — Subsidiaries of the Registrant\n\nApple Operations International "
      "Limited, Ireland; Apple Sales International Limited, Ireland; Braeburn Capital, Inc., "
      "Nevada.\n")),
)


@pytest.fixture()
def company_filing(clean_state, qdrant_addr, tmp_path, monkeypatch):
    """The golden SEC 10-K as a company-corpus 0.6.0 row (Markdown + sections sidecar under
    COMPANY_CORPUS_ROOT) next to a central-bank row with the same doc_id; the CLI's
    environment points at the test Postgres and Qdrant, and its model is e5 (the company
    collection's)."""
    from vault_contract import golden

    from data_orchestrator.payload import manifest_row_to_vault_row

    case = golden.accepted()["sec_10k"]["row"]
    doc_id = case["doc_id"]
    folder = "raw/0000320193/A1/2024"
    markdown = "".join(t for *_, t in FILING_PARTS)
    # A Markdown row's sha256 is the Markdown's (company-corpus: markdown_sha256), not the
    # golden PDF row's: embed checks the file it reads against it.
    manifest = {**case, "mime_type": "text/markdown", "local_path": f"{folder}/{doc_id}.md",
                "sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
                "sections_path": f"{folder}/{doc_id}.sections.json",
                "markdown_path": f"{folder}/{doc_id}.md", "accepted_at": FILED_ACCEPTED,
                "sources": [{"name": "aapl-20240928.htm", "type": "10-K",
                             "url": case["document_url"]},
                            {"name": "aapl-20240928_ex21.htm", "type": "EX-21.1",
                             "url": EX21_URL}]}
    row = manifest_row_to_vault_row(manifest, "company")
    row["extra"] = json.dumps(row["extra"])
    insert_documents(clean_state, [row, {"doc_id": doc_id, "corpus": "central-bank",
                                         "local_path": "raw/x.pdf"}])

    root = tmp_path / "company-data"
    (root / folder).mkdir(parents=True)
    sections, start = [], 0
    for name, kind, source, text in FILING_PARTS:
        sections.append({"name": name, "kind": kind, "start": start,
                         "end": start + len(text), "source": source})
        start += len(text)
    (root / manifest["local_path"]).write_text(markdown, encoding="utf-8", newline="")
    (root / manifest["sections_path"]).write_text(json.dumps({
        "schema": 1, "title": "Apple Inc. 10-K for the period ended 2024-09-28, filed "
        "2024-11-01", "form": "10-K", "sections": sections,
        "sources": manifest["sources"]}), encoding="utf-8")

    monkeypatch.setenv("DATABASE_URL", clean_state)
    monkeypatch.setenv("COMPANY_CORPUS_ROOT", str(root))
    monkeypatch.setenv("QDRANT_HOST", qdrant_addr[0])
    monkeypatch.setenv("QDRANT_PORT", str(qdrant_addr[1]))
    monkeypatch.setenv("DATA_ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("DATA_ORCHESTRATOR_EMBEDDING_MODEL", E5)
    monkeypatch.delenv("DATA_ORCHESTRATOR_EMBEDDING_DIM")
    return {"doc_id": doc_id, "case": case, "pg": clean_state,
            "central_bank": _central_bank_row(clean_state, doc_id)}


def _central_bank_row(pg_url, doc_id):
    with psycopg2.connect(pg_url) as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE corpus = 'central-bank' AND doc_id = %s",
                    (doc_id,))
        return cur.fetchall()


def _store(qdrant_addr):
    from rag_engine.store import QdrantStore

    return QdrantStore(host=qdrant_addr[0], port=qdrant_addr[1], https=False)


def _ledger_rows(pg_url):
    with psycopg2.connect(pg_url) as conn, conn.cursor() as cur:
        cur.execute("SELECT corpus, doc_id, collection, embedding_model, embedding_version "
                    "FROM rag_ingestions")
        return cur.fetchall()


def test_vault_company_is_refused_before_any_write(company_filing, qdrant_addr, capsys):
    """``vault --corpus company``: the per-document path writes single-vector points and
    cannot fill the hybrid company collection, so it exits 2 before any write: no
    rag_ingestions row, no collection, and it names the stages."""
    from qdrant_client import QdrantClient

    from data_orchestrator import cli

    assert cli.main(["vault", "--corpus", "company"]) == 2
    assert "plan, then embed, then load" in capsys.readouterr().err
    assert _ledger_rows(company_filing["pg"]) == []
    client = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1])
    assert client.get_collections().collections == []
    assert _central_bank_row(company_filing["pg"], company_filing["doc_id"]) \
        == company_filing["central_bank"]


def test_the_company_corpus_is_ingested_by_the_stages(company_filing, qdrant_addr, tmp_path,
                                                      monkeypatch):
    """plan -> embed -> load (the CLI, the engine's fake dense embedder at e5's pinned
    revision, the real BM25 encoder and e5 tokenizer) against the real Postgres and Qdrant:
    the ledger row records the full embedding_version, the points carry the contract's
    payload and each section's own source_url, and the central-bank row with the same doc_id
    is untouched."""
    cache = (os.environ.get("DATA_ORCHESTRATOR_IT_MODEL_CACHE") or "").strip()
    if not cache:
        pytest.skip("DATA_ORCHESTRATOR_IT_MODEL_CACHE is not set")
    pytest.importorskip("fastembed")
    from qdrant_client import QdrantClient
    from rag_engine.chunking import load_tokenizer
    from rag_engine.config import Settings
    from rag_engine.embedding import FakeEmbedder, ModelSpec
    from rag_engine.sparse import FastembedBm25

    from data_orchestrator import cli, stages
    from data_orchestrator.routing import collection_name

    monkeypatch.setenv("RAG_ENGINE_MODEL_CACHE", cache)

    def fake_dense_tools(settings):
        embedder = FakeEmbedder(ModelSpec(name=E5, dim=768, passage_prefix="passage: ",
                                          query_prefix="query: "))
        embedder.model_revision = stages.dense_model_revision(E5)
        return (embedder, FastembedBm25.from_settings(settings),
                load_tokenizer(stages.model_cache_dir(settings), settings.model_name))

    monkeypatch.setattr(cli, "_embed_tools", fake_dense_tools)
    doc_id, pg = company_filing["doc_id"], company_filing["pg"]
    work, spool = tmp_path / "work.jsonl", tmp_path / "spool"
    assert cli.main(["plan", "--corpus", "company", "--out", str(work)]) == 0
    assert [json.loads(line)["doc_id"] for line in work.read_text().splitlines()] == [doc_id]
    assert cli.main(["embed", "--corpus", "company", "--work", str(work),
                     "--spool", str(spool)]) == 0
    assert cli.main(["load", "--corpus", "company", "--work", str(work),
                     "--spool", str(spool)]) == 0

    collection = collection_name("company")
    assert collection == "company-e5b-v2"
    client = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1])
    identity = stages.recorded_identity(_store(qdrant_addr), collection)
    assert identity == stages.settings_identity(Settings(model_name=E5, model_dim=768))
    version = stages.embedding_version(identity)
    assert version.startswith("e5-prefixes-v1+chunking-") and "+Qdrant/bm25@" in version
    assert _ledger_rows(pg) == [("company", doc_id, collection, E5, version)]

    points, _ = client.scroll(collection, limit=100, with_payload=True)
    case = company_filing["case"]
    # Each section cites its own EDGAR document: the exhibit its own, not the 10-K's.
    source_urls = {"Item 1": case["document_url"], "Item 7": case["document_url"],
                   "EX-21.1": EX21_URL}
    assert {p.payload["section"] for p in points} == set(source_urls)
    for point in points:
        payload = point.payload
        assert (payload["corpus"], payload["doc_id"], payload["doc_type"]) \
            == ("company", doc_id, "A1")
        assert (payload["entity_scheme"], payload["entity_value"]) == ("cik", "0000320193")
        assert (payload["date_precision"], payload["date_kind"]) == ("day", "publication")
        assert payload["date_start"] == "2024-11-01T00:00:00Z"
        assert payload["accepted_at"] == FILED_ACCEPTED
        assert payload["accession"] == "0000320193-24-000123"
        assert payload["section_kind"] == ("exhibit" if payload["section"] == "EX-21.1"
                                           else "item")
        assert payload["source_url"] == source_urls[payload["section"]]
        assert payload["document_url"] == case["document_url"]
        assert not {"local_path", "pdf_path", "text_path", "primary_path", "sections_path",
                    "markdown_path", "sources"} & set(payload)
    assert _central_bank_row(pg, doc_id) == company_filing["central_bank"]


def test_the_preflight_reads_the_real_catalog(clean_pg):
    from data_orchestrator.vault import require_contract_schema

    conn = psycopg2.connect(clean_pg)
    require_contract_schema(conn)  # the schema of vault 12ffd11
    conn.autocommit = True
    with conn.cursor() as cur:  # the vault before the contract
        cur.execute("DROP TABLE rag_ingestions; CREATE TABLE rag_ingestions ("
                    "doc_id TEXT NOT NULL, collection TEXT NOT NULL, corpus TEXT NOT NULL, "
                    "embedding_model TEXT NOT NULL, chunk_count INTEGER NOT NULL, "
                    "PRIMARY KEY (doc_id, collection))")
        cur.execute("ALTER TABLE documents DROP COLUMN date_kind")
    conn.autocommit = False
    with pytest.raises(VaultSchemaTooOld,
                       match="no column date_kind; rag_ingestions has no key"):
        require_contract_schema(conn)
    conn.close()


@pytest.mark.parametrize("index", [
    "CREATE UNIQUE INDEX k ON rag_ingestions (corpus, doc_id, collection) WHERE corpus <> ''",
    "CREATE UNIQUE INDEX k ON rag_ingestions (corpus, doc_id) INCLUDE (collection)",
    "CREATE INDEX k ON rag_ingestions (corpus, doc_id, collection)",
])
def test_only_a_key_on_conflict_can_use_passes_the_preflight(clean_pg, index):
    """A partial index, one with the third column only included, or a plain
    index cannot serve ON CONFLICT (corpus, doc_id, collection)."""
    from data_orchestrator.vault import require_contract_schema

    conn = psycopg2.connect(clean_pg)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("ALTER TABLE rag_ingestions DROP CONSTRAINT rag_ingestions_pkey")
        cur.execute(index)
    conn.autocommit = False
    with pytest.raises(VaultSchemaTooOld, match="^rag_ingestions has no key"):
        require_contract_schema(conn)
    conn.close()
