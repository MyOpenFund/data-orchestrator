"""reembed on real PostgreSQL and Qdrant: a document re-printed shorter is
written again with no stale point left, its ledger row rewritten, the other
documents untouched; an unknown doc_id is refused before any write."""
from __future__ import annotations

import hashlib

import psycopg2
import pytest
from qdrant_client import QdrantClient

from data_orchestrator import cli
from data_orchestrator.routing import collection_name

from .conftest import insert_documents

pytestmark = pytest.mark.integration

PARA = ("The committee discussed inflation, wages and the outlook for policy rates. Members "
        "noted that price pressures had eased and that the balance of risks to growth had "
        "shifted over the quarter, with services prices still firm. ")


def _speech(path, sections):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Speech\n\n" + "".join(f"## Part {i}\n\n{PARA * 3}\n\n"
                                            for i in range(sections)), encoding="utf-8")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _set_sha(pg_url, doc_id, sha256):
    conn = psycopg2.connect(pg_url)
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE documents SET sha256 = %s WHERE doc_id = %s", (sha256, doc_id))
        conn.commit()
    finally:
        conn.close()


def _points(client, coll, doc_id):
    out, offset = [], None
    while True:
        page, offset = client.scroll(coll, limit=256, offset=offset, with_payload=True)
        out += [p for p in page if p.payload.get("doc_id") == doc_id]
        if offset is None:
            return out


def _ledger(pg_url):
    conn = psycopg2.connect(pg_url)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_id, chunk_count FROM rag_ingestions ORDER BY doc_id")
            return dict(cur.fetchall())
    finally:
        conn.close()


def test_a_shorter_reprint_is_reembedded_with_no_stale_point(
        clean_state, qdrant_addr, tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus"
    files = {f: corpus / "raw" / "bis" / "C1" / f for f in ("s.md", "o.md")}
    _speech(files["s.md"], 8)
    _speech(files["o.md"], 3)
    monkeypatch.setenv("DATABASE_URL", clean_state)
    monkeypatch.setenv("CB_CORPUS_ROOT", str(corpus))
    monkeypatch.setenv("QDRANT_HOST", qdrant_addr[0])
    monkeypatch.setenv("QDRANT_PORT", str(qdrant_addr[1]))
    monkeypatch.setenv("DATA_ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    insert_documents(clean_state, [
        {"doc_id": d, "corpus": "central-bank", "source_code": "bis", "doc_type": "C1",
         "title": "Speech", "date": "2024-05-02", "year": 2024, "language": "en",
         "sha256": _sha(files[f]), "local_path": f"raw/bis/C1/{f}"}
        for d, f in (("bis-s", "s.md"), ("bis-o", "o.md"))])
    assert cli.main(["vault", "--corpus", "central-bank"]) == 0
    coll = collection_name("central-bank")
    client = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1])
    old = _points(client, coll, "bis-s")
    other = {p.id: p.payload for p in _points(client, coll, "bis-o")}
    assert len(old) > 2 and _ledger(clean_state)["bis-s"] == len(old)

    _speech(files["s.md"], 2)  # the re-print: shorter
    base = ["reembed", "--corpus", "central-bank", "--collection", coll]
    capsys.readouterr()

    # The vault does not know the re-print yet: its sha256 is the old file's.
    assert cli.main(base + ["--doc-ids", "bis-s", "--write"]) == 2
    assert _sha(files["s.md"]) in capsys.readouterr().err
    assert {p.id: p.payload for p in _points(client, coll, "bis-s")} == {
        p.id: p.payload for p in old}
    _set_sha(clean_state, "bis-s", _sha(files["s.md"]))

    assert cli.main(base + ["--doc-ids", "bis-s,nope", "--write"]) == 2
    assert "nope" in capsys.readouterr().err
    assert len(_points(client, coll, "bis-s")) == len(old)

    assert cli.main(base + ["--doc-ids", "bis-s"]) == 0  # dry run
    assert len(_points(client, coll, "bis-s")) == len(old)

    assert cli.main(base + ["--doc-ids", "bis-s", "--write"]) == 0
    new = _points(client, coll, "bis-s")
    assert 0 < len(new) < len(old)
    assert {p.payload["sha256"] for p in new} == {_sha(files["s.md"])}
    assert len({p.payload["ingestion_date"] for p in new}) == 1
    assert _ledger(clean_state) == {"bis-s": len(new), "bis-o": len(other)}
    assert {p.id: p.payload for p in _points(client, coll, "bis-o")} == other

    # Again: idempotent, same points.
    assert cli.main(base + ["--doc-ids", "bis-s", "--write"]) == 0
    assert {p.id for p in _points(client, coll, "bis-s")} == {p.id for p in new}
    conn = psycopg2.connect(clean_state)
    with conn.cursor() as cur:
        cur.execute("SELECT command, outcome FROM runs ORDER BY started_at")
        assert [r for r in cur.fetchall() if r[0] == "reembed"] == [("reembed", "ok")] * 2
    conn.close()
