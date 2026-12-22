"""reconcile on real PostgreSQL and Qdrant: which corpora it refuses to audit."""
from __future__ import annotations

import csv

import psycopg2
import pytest
from qdrant_client import QdrantClient, models

from data_orchestrator import cli

from .conftest import insert_documents

pytestmark = pytest.mark.integration

COLLECTION = "zz-reconcile"


def _points(client, doc_id, corpus, n=2):
    start = client.count(COLLECTION, exact=True).count
    payload = {"doc_id": doc_id, "sha256": "aa", **({} if corpus is None else {"corpus": corpus})}
    client.upsert(COLLECTION, wait=True, points=[
        models.PointStruct(id=start + i + 1, vector=[0.1, 0.2], payload=payload)
        for i in range(n)])


def test_a_forgotten_corpus_is_refused_and_a_lost_one_is_listed(
        clean_state, qdrant_addr, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", clean_state)
    monkeypatch.setenv("QDRANT_HOST", qdrant_addr[0])
    monkeypatch.setenv("QDRANT_PORT", str(qdrant_addr[1]))
    monkeypatch.setenv("DATA_ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    client = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1])
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(
        size=2, distance=models.Distance.COSINE))
    insert_documents(clean_state, [{"doc_id": d, "corpus": "company", "sha256": "aa"}
                                   for d in ("co1", "bare")])
    conn = psycopg2.connect(clean_state)
    with conn, conn.cursor() as cur:
        cur.execute("INSERT INTO rag_ingestions (doc_id, collection, corpus, embedding_model, "
                    "chunk_count) SELECT doc_id, %s, corpus, 'm', 2 FROM documents", (COLLECTION,))
    conn.close()
    _points(client, "co1", "company")
    _points(client, "bare", None)       # recorded under company, its points name no corpus
    out_csv = tmp_path / "r.csv"
    argv = ["reconcile", "--collection", COLLECTION, "--csv", str(out_csv)]

    assert cli.main(argv) == 1          # --corpus forgotten
    err = capsys.readouterr().err
    assert "UnrecordedCorpusError" in err and "run again with --corpus company" in err
    assert not out_csv.exists()

    _points(client, "cb1", "central-bank")   # points of the default corpus, no ledger row
    _points(client, "cb2", None)
    assert cli.main(argv) == 3
    with out_csv.open(encoding="utf-8") as fh:
        assert {r["doc_id"]: r["class"] for r in csv.DictReader(fh)} == {
            "cb1": "orphan-unknown", "cb2": "orphan-unknown"}
