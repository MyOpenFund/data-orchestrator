"""End-to-end, vault source: vault-selected documents through the full chain via the CLI."""
import socket

import psycopg2
import pytest
from qdrant_client import QdrantClient
from rag_engine.schema import PAYLOAD_INDEXES

from data_orchestrator import cli
from data_orchestrator.routing import collection_name

from .conftest import insert_documents, write_note_md, write_text_pdf

pytestmark = pytest.mark.integration


@pytest.fixture()
def corpus_dir(tmp_path):
    """Vault-realistic corpus root, overriding conftest's flat disk-source fixture.

    Vault rows have local_path values like "raw/us/C1/2010/<doc_id>.pdf", relative to the
    corpus data root (documents contract), and CB_CORPUS_ROOT points at that
    data root, which contains raw/ — so fixtures must live under
    <corpus_dir>/raw/... with CB_CORPUS_ROOT=<corpus_dir> to actually exercise
    the CB_CORPUS_ROOT/local_path join (F6), instead of masking it with bare
    filenames.
    """
    d = tmp_path / "corpus"
    d.mkdir()
    write_text_pdf(d / "raw" / "us" / "C1" / "2015" / "text.pdf")
    write_note_md(d / "raw" / "ecb" / "A3" / "2020" / "note.md")
    # "raw/fr/C1/2019/missing.pdf" deliberately left absent (doc-gone).
    return d


def _coll():
    """Derive collection name at test runtime from DATA_ORCHESTRATOR_EMBEDDING_MODEL."""
    return collection_name("central-bank")


def _seed(pg_url, corpus_dir):
    insert_documents(pg_url, [
        {"doc_id": "doc-text", "corpus": "central-bank", "source_code": "us",
         "doc_type": "C1", "year": 2015, "local_path": "raw/us/C1/2015/text.pdf"},
        {"doc_id": "doc-md", "corpus": "central-bank", "source_code": "ecb",
         "doc_type": "A3", "year": 2020, "local_path": "raw/ecb/A3/2020/note.md"},
        {"doc_id": "doc-gone", "corpus": "central-bank", "source_code": "fr",
         "doc_type": "C1", "year": 2019, "local_path": "raw/fr/C1/2019/missing.pdf"},
        {"doc_id": "doc-other-corpus", "corpus": "company", "source_code": "edgar",
         "local_path": "raw/text.pdf"},
    ])


def _cli(monkeypatch, pg_url, qdrant_addr, corpus_dir, extra_args=()):
    """Run the CLI against this test's containers.

    The CLI reads its targets from the process environment, so they are set
    through ``monkeypatch`` rather than ``os.environ`` directly: a bare
    assignment survives the test and leaves a live DATABASE_URL / corpus root
    behind for whatever runs next (issue #8).
    """
    monkeypatch.setenv("DATABASE_URL", pg_url)
    monkeypatch.setenv("CB_CORPUS_ROOT", str(corpus_dir))
    monkeypatch.setenv("QDRANT_HOST", qdrant_addr[0])
    monkeypatch.setenv("QDRANT_PORT", str(qdrant_addr[1]))
    return cli.main(["vault", "--corpus", "central-bank", *extra_args])


def test_cli_vault_ingests_selection_and_records_state(
    clean_state, qdrant_addr, corpus_dir, monkeypatch
):
    _seed(clean_state, corpus_dir)
    rc = _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir)
    # doc-gone is 1 failure of 3 attempted (33 %), above the 10 % default
    # failure ratio (policy.py): the run ingested something but is degraded.
    assert rc == 3
    conn = psycopg2.connect(clean_state)
    with conn.cursor() as cur:
        cur.execute("SELECT doc_id FROM rag_ingestions ORDER BY doc_id")
        done = [r[0] for r in cur.fetchall()]
    conn.close()
    # doc-gone errored (missing file), doc-other-corpus filtered out by corpus.
    assert done == ["doc-md", "doc-text"]
    client = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1])
    assert client.count(_coll()).count > 0
    # The run created the collection: it has the engine's payload indexes, the two date
    # ones included (a search in auto mode reads them to use the date intervals).
    assert {f: i.data_type.value for f, i in
            client.get_collection(_coll()).payload_schema.items()} == dict(PAYLOAD_INDEXES)

    with psycopg2.connect(clean_state) as conn2, conn2.cursor() as cur:
        cur.execute("SELECT tool, outcome, corpus, totals->>'docs_unsupported' FROM runs")
        runs = cur.fetchall()
    # Every seeded row is a supported type (NULL mime + .pdf/.md path).
    assert runs == [("data-orchestrator", "degraded", "central-bank", "0")]


def test_a_pre_contract_local_path_is_skipped_and_counted(
    clean_state, qdrant_addr, corpus_dir, monkeypatch, capsys
):
    """A local_path in the pre-contract central-bank form ("data/raw/...") is
    refused as the vault refuses it (transition=False): never stripped, never
    read, counted in the run report even though the file exists under raw/."""
    insert_documents(clean_state, [
        {"doc_id": "doc-text", "corpus": "central-bank", "source_code": "us",
         "doc_type": "C1", "year": 2015, "local_path": "raw/us/C1/2015/text.pdf"},
        {"doc_id": "doc-legacy", "corpus": "central-bank", "source_code": "ecb",
         "doc_type": "A3", "year": 2020, "local_path": "data/raw/ecb/A3/2020/note.md"},
    ])
    rc = _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir)
    # 1 skipped of 2: past the 10 % default failure ratio, degraded.
    assert rc == 3
    assert "doc-legacy" in capsys.readouterr().err
    with psycopg2.connect(clean_state) as conn, conn.cursor() as cur:
        cur.execute("SELECT doc_id FROM rag_ingestions ORDER BY doc_id")
        assert [r[0] for r in cur.fetchall()] == ["doc-text"]
        cur.execute("SELECT extra->>'docs_bad_local_path', extra->'bad_local_path_doc_ids' "
                    "FROM runs")
        assert cur.fetchall() == [("1", ["doc-legacy"])]


def test_a_manifest_row_the_contract_refuses_is_skipped_by_the_disk_source(
    clean_state, qdrant_addr, tmp_path, monkeypatch, capsys
):
    """``cb_corpus`` with the vault ledger: a manifest row ``check_row``
    (``transition=False``) refuses is never read, and the run report the vault
    stores counts it (``runs.extra``) and as a failure for the outcome. Since
    contract 1.1.0 an old key is refused (``legacy_key``) even beside its
    contract key (``doc-shadow``: ``pdf_url`` next to ``document_url``)."""
    import json

    root = tmp_path / "cbc"
    good = {"corpus": "central-bank", "source_code": "us", "doc_type": "C1",
            "language": "en", "provenance": "bank_site", "date": "2015-01-01", "year": 2015}
    doc_ids = ("doc-a", "doc-legacy", "doc-shadow")
    for doc_id in doc_ids:
        write_text_pdf(root / "raw" / "us" / "C1" / "2015" / f"{doc_id}.pdf")
    legacy = dict(good, doc_id="doc-legacy", bank_code="us")
    del legacy["source_code"], legacy["corpus"]
    shadow = dict(good, doc_id="doc-shadow", document_url="https://x.org/s.pdf",
                  pdf_url="https://x.org/s.pdf")
    lines = [json.dumps({"doc_id": "doc-a", **good}), json.dumps(legacy), json.dumps(shadow)]
    (root / "manifest").mkdir()
    (root / "manifest" / "us.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    insert_documents(clean_state, [
        {"doc_id": d, "corpus": "central-bank", "source_code": "us", "doc_type": "C1",
         "year": 2015, "local_path": f"raw/us/C1/2015/{d}.pdf"} for d in doc_ids])
    monkeypatch.setenv("DATABASE_URL", clean_state)
    monkeypatch.setenv("QDRANT_HOST", qdrant_addr[0])
    monkeypatch.setenv("QDRANT_PORT", str(qdrant_addr[1]))
    monkeypatch.setenv("DATA_ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    rc = cli.main(["cb_corpus", "--root", str(root), "--corpus", "central-bank"])
    assert rc == 3  # 2 skipped of 3: past the 10 % default failure ratio
    err = capsys.readouterr().err
    assert "doc-legacy" in err and "doc-shadow" in err
    assert err.count("skipped, never read") == 1
    with psycopg2.connect(clean_state) as conn, conn.cursor() as cur:
        cur.execute("SELECT doc_id FROM rag_ingestions ORDER BY doc_id")
        assert [r[0] for r in cur.fetchall()] == ["doc-a"]
        cur.execute("SELECT outcome, extra->>'docs_refused_contract', "
                    "extra->'refused_contract_doc_ids', extra->'refused_contract_reasons' "
                    "FROM runs")
        assert cur.fetchall() == [("degraded", "2", ["doc-legacy", "doc-shadow"],
                                   {"legacy_key": 2, "missing_corpus": 1,
                                    "missing_source_code": 1})]


def test_cli_vault_second_run_selects_nothing(
    clean_state, qdrant_addr, corpus_dir, monkeypatch
):
    _seed(clean_state, corpus_dir)
    _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir)
    before = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1]).count(_coll()).count
    rc = _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir)
    # Honest exit code: the anti-join leaves only doc-gone as a
    # candidate on the second run, and it re-errors (missing file), so this
    # run has docs_ingested == 0 and docs_error > 0 — degraded, exit 3 — not
    # the old always-0 behavior.
    assert rc == 3
    after = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1]).count(_coll()).count
    assert after == before  # anti-join found nothing new (doc-gone re-errors)


def test_a_vault_run_into_a_qdrant_that_lost_the_collection_stops(
    clean_state, qdrant_addr, corpus_dir, monkeypatch, capsys
):
    """The ledger records documents, the collection is gone (another instance, a lost
    volume): exit 1, nothing created, nothing recorded; the ledger rows deleted, the same
    command builds it again."""
    _seed(clean_state, corpus_dir)
    args = ["--source-codes", "us,ecb"]
    assert _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir, args) == 0
    client = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1])
    client.delete_collection(_coll())
    capsys.readouterr()
    assert _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir, args) == 1
    err = capsys.readouterr().err
    assert "MissingPointsError" in err and "2 document(s)" in err
    assert not client.collection_exists(_coll())
    conn = psycopg2.connect(clean_state)
    with conn, conn.cursor() as cur:
        cur.execute("SELECT outcome, exit_code FROM runs ORDER BY finished_at DESC LIMIT 1")
        assert cur.fetchall() == [("failed", 1)]
        cur.execute("DELETE FROM rag_ingestions WHERE collection = %s", (_coll(),))
        assert cur.rowcount == 2
    conn.close()
    assert _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir, args) == 0
    assert client.count(_coll()).count > 0


def test_cli_vault_filters(clean_state, qdrant_addr, corpus_dir, monkeypatch):
    _seed(clean_state, corpus_dir)
    rc = _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir, ["--doctypes", "A3"])
    assert rc == 0
    conn = psycopg2.connect(clean_state)
    with conn.cursor() as cur:
        cur.execute("SELECT doc_id FROM rag_ingestions")
        assert [r[0] for r in cur.fetchall()] == ["doc-md"]
    conn.close()


def test_cli_vault_count_only_does_not_ingest(
    clean_state, qdrant_addr, corpus_dir, capsys, monkeypatch
):
    """`vault --count-only` must only count: no engine work, no ledger
    writes, no Qdrant collection created."""
    _seed(clean_state, corpus_dir)
    rc = _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir, ["--count-only"])
    assert rc == 0

    out = capsys.readouterr().out
    assert "Matching documents: 3" in out  # doc-text, doc-md, doc-gone
    assert "by source_code" in out
    assert "by doc_type" in out
    assert "Unsupported (not offered to the engine): 0" in out

    conn = psycopg2.connect(clean_state)
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM rag_ingestions")
        (count,) = cur.fetchone()
    conn.close()
    assert count == 0

    client = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1])
    assert _coll() not in {c.name for c in client.get_collections().collections}


PROSE = ("Central banks track consumer prices closely and adjust policy rates "
         "when inflation drifts away from target. This note discusses how "
         "inflation expectations feed back into wage negotiations.\n")


def _seed_mixed_types(pg_url, corpus_dir):
    """One row per edge of the supported-type predicate: typed PDF, an
    unsupported mime, a NULL mime on an upper-case extension, a mime with
    parameters, a blank mime, and no local_path."""
    base = corpus_dir / "raw" / "us" / "C1" / "2015"
    write_text_pdf(base / "typed.pdf")
    write_text_pdf(base / "UPPER.PDF")
    (base / "page.html").write_text(f"<html><body><p>{PROSE}</p></body></html>")
    (base / "plain.txt").write_text(PROSE * 3)
    write_note_md(base / "blank.md")
    common = {"corpus": "central-bank", "source_code": "us", "doc_type": "C1", "year": 2015}
    rel = "raw/us/C1/2015/"
    insert_documents(pg_url, [
        {"doc_id": "doc-pdf", **common, "mime_type": "application/pdf",
         "local_path": rel + "typed.pdf"},
        {"doc_id": "doc-html", **common, "mime_type": "text/html",
         "local_path": rel + "page.html"},
        {"doc_id": "doc-upper", **common, "mime_type": None,
         "local_path": rel + "UPPER.PDF"},
        {"doc_id": "doc-charset", **common, "mime_type": "text/plain; charset=utf-8",
         "local_path": rel + "plain.txt"},
        {"doc_id": "doc-blank", **common, "mime_type": "", "local_path": rel + "blank.md"},
        {"doc_id": "doc-nopath", **common, "mime_type": None, "local_path": None},
    ])


def test_cli_vault_offers_only_supported_types_and_counts_the_rest(
    clean_state, qdrant_addr, corpus_dir, monkeypatch
):
    _seed_mixed_types(clean_state, corpus_dir)
    rc = _cli(monkeypatch, clean_state, qdrant_addr, corpus_dir)
    assert rc == 0  # unsupported documents never degrade a run
    with psycopg2.connect(clean_state) as conn, conn.cursor() as cur:
        cur.execute("SELECT doc_id FROM rag_ingestions ORDER BY doc_id")
        done = [r[0] for r in cur.fetchall()]
        cur.execute("SELECT outcome, corpus, totals->>'docs_unsupported', "
                    "totals->>'docs_failed', sources, extra->'unsupported_by_source', "
                    "extra ? 'fatal', extra ? 'error' FROM runs")
        (outcome, corpus, unsupported, failed, sources, split,
         has_fatal, has_error), = cur.fetchall()
    # html: unsupported mime; nopath: no file extension to dispatch on.
    assert done == ["doc-blank", "doc-charset", "doc-pdf", "doc-upper"]
    assert (outcome, corpus, unsupported, failed) == ("ok", "central-bank", "2", "0")
    # "us" was touched by the run, so its entry carries its unsupported count.
    assert [(s["source_code"], s["docs_unsupported"]) for s in sources] == [("us", 2)]
    # The full split is a report field without a runs column: swept into extra.
    assert split == {"us": 2}
    assert (has_fatal, has_error) == (False, False)


def _closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_fatal_vault_run_reports_fatal_not_error(clean_pg, corpus_dir, monkeypatch):
    """Forced fatal: nothing listens on the Qdrant port, so creating the
    collection fails before any document. Postgres only (no Qdrant needed),
    but the embedding model is still loaded first (its dimension is checked
    against the collection): it needs the tiny embedding model
    (``_no_repo_dotenv``, DATA_ORCHESTRATOR_EMBEDDING_MODEL) downloadable or
    cached."""
    _seed(clean_pg, corpus_dir)
    rc = _cli(monkeypatch, clean_pg, ("127.0.0.1", _closed_port()), corpus_dir)
    assert rc == 1
    with psycopg2.connect(clean_pg) as conn, conn.cursor() as cur:
        cur.execute("SELECT outcome, exit_code, corpus, extra->>'fatal', extra ? 'error' "
                    "FROM runs")
        (outcome, exit_code, corpus, fatal, has_error), = cur.fetchall()
        cur.execute("SELECT count(*) FROM rag_ingestions")
        (ingested,) = cur.fetchone()
    assert (outcome, exit_code, corpus) == ("failed", 1, "central-bank")
    assert fatal and len(fatal) <= 500
    assert has_error is False
    assert ingested == 0


def test_cli_vault_count_only_splits_the_mixed_types(clean_pg, corpus_dir, capsys, monkeypatch):
    """Same seed as above, Postgres only: the selection and its unsupported
    complement, as the operator sees them before a run."""
    _seed_mixed_types(clean_pg, corpus_dir)
    rc = _cli(monkeypatch, clean_pg, ("127.0.0.1", _closed_port()), corpus_dir, ["--count-only"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Matching documents: 4" in out
    assert "Unsupported (not offered to the engine): 2" in out
    assert "by source_code: {'us': 2}" in out
