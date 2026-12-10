"""The company stages (embed, load) against a real Qdrant, with the real BM25 encoder and the
real e5 tokenizer.

Needs, besides the Qdrant of ``qdrant_addr`` (``DATA_ORCHESTRATOR_IT_QDRANT`` or Docker):

- ``DATA_ORCHESTRATOR_IT_MODEL_CACHE``: a model cache holding (or able to fetch) the pinned
  ``Qdrant/bm25`` files and the e5 ``tokenizer.json`` (``RAG_ENGINE_MODEL_CACHE`` of a host);
  the tests skip without it. The dense vectors are the engine's ``FakeEmbedder`` (768-d): what
  is under test is the stages, the BM25 vectors, the coverage gate and the collection.
- ``DATA_ORCHESTRATOR_IT_COMPANY_CORPUS`` (optional): a company-corpus 0.6.0 data root
  (``manifest/*.jsonl`` and the ``raw/`` Markdown and sidecars it names); its Markdown filings
  go through embed and load as the production profile cuts them. Skipped without it.

These tests create and delete **their own collection only** (a unique name): never the
collections of the server (unlike ``clean_state``), so they may run against a Qdrant that
holds other work.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models
from rag_engine.config import Settings
from rag_engine.embedding import FakeEmbedder, ModelSpec
from rag_engine.store import COMPANY_INDEXES, QdrantStore

from data_orchestrator import stages
from data_orchestrator.routing import ROUTING
from data_orchestrator.payload import manifest_row_to_vault_row
from tests.test_stages import EX31, ITEM1, ITEM4, ITEM7, MemoryLedger, _filing, _payload

pytestmark = pytest.mark.integration

MODEL = "intfloat/multilingual-e5-base"
SPEC = ModelSpec(name=MODEL, dim=768, passage_prefix="passage: ", query_prefix="query: ")
LAYOUT = ROUTING["company"].layout
SKIP = ("EX-31", "EX-32", "EX-10")
TABLE = ("# Item 8. Financial Statements\n\n"
         "| | | |\n|---|---|---|\n| | 2025 | 2024 |\n| Revenue | 1,200 | 1,071 |\n"
         "| Net income | 310 | 288 |\n\n")


@pytest.fixture()
def model_cache():
    cache = (os.environ.get("DATA_ORCHESTRATOR_IT_MODEL_CACHE") or "").strip()
    if not cache:
        pytest.skip("DATA_ORCHESTRATOR_IT_MODEL_CACHE is not set")
    return cache


@pytest.fixture()
def tools(model_cache):
    pytest.importorskip("fastembed")
    from rag_engine.chunking import load_tokenizer
    from rag_engine.sparse import FastembedBm25

    settings = Settings(model_cache=model_cache)
    sparse = FastembedBm25.from_settings(settings)
    tokenizer = load_tokenizer(model_cache, MODEL)
    return settings, sparse, tokenizer


@pytest.fixture()
def target(qdrant_addr):
    """A store on the integration Qdrant and a collection name of this test alone."""
    name = f"it-company-stages-{uuid.uuid4().hex[:10]}"
    store = QdrantStore(host=qdrant_addr[0], port=qdrant_addr[1], https=False)
    client = QdrantClient(host=qdrant_addr[0], port=qdrant_addr[1], https=False)
    yield store, name
    if client.collection_exists(name):
        client.delete_collection(name)


def _fake_dense():
    """The engine's ``FakeEmbedder`` at the revision ``make_embedder`` requests for e5."""
    embedder = FakeEmbedder(SPEC)
    embedder.model_revision = stages.dense_model_revision(MODEL)
    return embedder


def _embed(items, root, spool, sparse, tokenizer):
    return stages.embed_work(items, corpus_root=root, spool_dir=spool,
                             embedder=_fake_dense(), sparse=sparse,
                             options=stages.production_chunking(), tokenizer=tokenizer,
                             skip=SKIP)


def _load(items, spool, store, name, ledger, identity, **kw):
    return stages.load_work(items, spool_dir=spool, store=store, collection=name,
                            layout=LAYOUT, ledger=ledger, identity=identity, dim=768, **kw)


def test_embed_then_load_into_a_real_hybrid_collection(tmp_path, tools, target):
    settings, sparse, tokenizer = tools
    store, name = target
    root = tmp_path / "corpus"
    parts = [("Item 1", "item", ITEM1), ("Item 4", "item", ITEM4), ("Item 7", "item", ITEM7),
             ("Item 8", "item", TABLE), ("EX-31.1", "exhibit", EX31)]
    items = []
    for doc_id in ("d1", "d2"):
        md, side = _filing(root, doc_id, parts)
        payload = _payload(doc_id)
        items.append(stages.WorkItem(doc_id, md, side, payload, stages.filing_title_of(payload)))
    spool = tmp_path / "spool"
    identity = stages.settings_identity(Settings(model_name=MODEL, model_dim=768))
    assert identity.sparse_parameters == sparse.parameters   # settings == the real encoder

    embedded = _embed(items, root, spool, sparse, tokenizer)
    assert (embedded.docs_done, embedded.docs_refused_coverage, embedded.docs_failed) == (2, 0, 0)
    assert embedded.bm25_chunks == embedded.chunks and embedded.bm25_terms_mean > 0
    ledger = MemoryLedger()
    loaded = _load(items, spool, store, name, ledger, identity)
    assert (loaded.docs_done, loaded.docs_failed) == (2, 0)
    assert store.count(name) == loaded.chunks == embedded.chunks
    assert list(spool.iterdir()) == []

    info = store.client.get_collection(name)
    assert set(info.config.params.vectors) == {"dense"}
    assert info.config.params.sparse_vectors["bm25"].modifier == models.Modifier.IDF
    assert set(info.payload_schema) >= {field for field, _ in COMPANY_INDEXES}
    # on disk by default, the chunks of one company together
    assert info.config.hnsw_config.on_disk is True
    assert info.config.quantization_config.scalar.always_ram is False
    assert all(info.payload_schema[field].params.on_disk for field, _ in COMPANY_INDEXES)
    assert info.payload_schema["entity_value"].params.is_tenant is True
    assert info.config.metadata[stages.IDENTITY_METADATA_KEY] == identity.as_dict()
    assert stages.recorded_identity(store, name) == identity

    # BM25 finds the filing's Item 7 by its words; the table kept its year row.
    hits = store.client.query_points(name, query=sparse.encode_query("analytics suite revenue"),
                                     using="bm25", limit=3, with_payload=True).points
    assert hits and hits[0].payload["section"] == "Item 7"
    table_chunks = [p.payload["text"] for p in store.client.scroll(
        name, limit=100, with_payload=True)[0] if p.payload["section"] == "Item 8"]
    assert table_chunks and all("2025" in text for text in table_chunks)

    # A second load skips both; a spool of other BM25 parameters is refused by name.
    again = _load(items, spool, store, name, ledger, identity)
    assert (again.docs_skipped, again.docs_done) == (2, 0)
    from rag_engine.sparse import FastembedBm25

    other = FastembedBm25.from_settings(settings, avg_len=80.0)
    md, side = _filing(root, "d3", parts)
    third = [stages.WorkItem("d3", md, side, _payload("d3"),
                             stages.filing_title_of(_payload("d3")))]
    _embed(third, root, spool, other, tokenizer)
    refused = _load(third, spool, store, name, MemoryLedger(), identity)
    assert refused.docs_failed == 1 and "sparse_parameters" in refused.errors[0][1]
    assert (spool / "d3.npz").exists()
    assert store.count(name) == loaded.chunks


def test_the_bm25_term_count_is_fastembed_s_own(tools):
    """``stages.bm25_term_count`` reads back, from the real encoder's passage vectors, the
    number of terms fastembed counted (its tokenizer, stopwords and stemmer: private API,
    read here only to check the measure)."""
    from fastembed.common.utils import remove_non_alphanumeric

    _settings, sparse, _tokenizer = tools
    bm25 = sparse._model.model
    texts = [ITEM1, ITEM4, ITEM7, EX31, TABLE, "", "the and of",
             " ".join(["Revenue grew in fiscal year 2025 and cloud revenue grew again."] * 40)]
    vectors = sparse.encode_passages(texts)
    for text, vector in zip(texts, vectors):
        expected = len(bm25._stem(bm25.tokenizer.tokenize(remove_non_alphanumeric(text))))
        assert stages.bm25_term_count(vector.indices, vector.values,
                                      sparse.parameters) == expected, text[:40]


def _real_items(root: Path, limit: int):
    items = []
    for manifest in sorted((root / "manifest").glob("*.jsonl")):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("mime_type") != "text/markdown" or not rec.get("sections_path"):
                continue
            row = manifest_row_to_vault_row(rec, "company")
            items.append(stages.row_to_work_item(row, "company"))
            if len(items) >= limit:
                return items
    return items


def test_real_filings_pass_the_coverage_gate_and_load(tmp_path, tools, target):
    corpus = (os.environ.get("DATA_ORCHESTRATOR_IT_COMPANY_CORPUS") or "").strip()
    if not corpus:
        pytest.skip("DATA_ORCHESTRATOR_IT_COMPANY_CORPUS is not set")
    root = Path(corpus)
    limit = int(os.environ.get("DATA_ORCHESTRATOR_IT_COMPANY_LIMIT") or "5")
    _settings, sparse, tokenizer = tools
    store, name = target
    items = _real_items(root, limit)
    assert items, f"no Markdown filing in {root}/manifest"
    for item in items:   # the title of the payload fields is the one company-corpus wrote
        sidecar = json.loads((root / item.sections_path).read_text(encoding="utf-8"))
        assert item.title == sidecar["title"]
    spool = tmp_path / "spool"
    t0 = time.time()
    embedded = _embed(items, root, spool, sparse, tokenizer)
    t1 = time.time()
    assert embedded.refused_coverage == [] and embedded.errors == []
    assert embedded.docs_done == len(items)
    sizes = sum(p.stat().st_size for p in spool.iterdir())
    identity = stages.settings_identity(Settings(model_name=MODEL, model_dim=768))
    loaded = _load(items, spool, store, name, MemoryLedger(), identity, keep_spool=True)
    t2 = time.time()
    assert loaded.docs_done == len(items) and store.count(name) == embedded.chunks
    # Spec 5.9: an exhibit's points cite its own document; document_url stays the primary.
    points = []
    offset = None
    while True:
        page, offset = store.client.scroll(name, limit=500, offset=offset, with_payload=True)
        points += page
        if offset is None:
            break
    for item in items:
        sidecar = json.loads((root / item.sections_path).read_text(encoding="utf-8"))
        urls = {s["name"]: s["url"] or None for s in sidecar["sources"]}
        by_section = {s["name"]: urls.get(s.get("source")) for s in sidecar["sections"]}
        for point in (p for p in points if p.payload["doc_id"] == item.doc_id):
            own = by_section[point.payload["section"]]
            assert point.payload.get("source_url") == (own or item.payload.get("source_url"))
            assert point.payload.get("document_url") == item.payload.get("document_url")
    exhibits = [p for p in points if p.payload["section_kind"] == "exhibit"]
    assert all(p.payload["source_url"] != p.payload.get("document_url") for p in exhibits)
    print(f"\nreal filings: {len(items)}, chunks {embedded.chunks}, coverage lines "
          f"{embedded.coverage_lines} (missing {embedded.coverage_missing}), spool "
          f"{sizes / 1e6:.1f} MB, embed {t1 - t0:.1f}s (fake dense), load {t2 - t1:.1f}s, "
          f"BM25 terms per chunk mean {embedded.bm25_terms_mean:.1f} median "
          f"{embedded.bm25_terms_median:g}")
