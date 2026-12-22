"""reconcile: a read-only audit of a collection against rag_ingestions and the
vault's documents. Fakes: a scripted vault connection and qdrant-client's
local mode behind a real ``rag_engine.store.QdrantStore``."""
from __future__ import annotations

import csv
import datetime

import pytest
from qdrant_client import QdrantClient, models
from rag_engine.config import Settings
from rag_engine.store import QdrantStore

from data_orchestrator import cli
from data_orchestrator import reconcile as rc

COLLECTION = "c-test"
CORPUS = "central-bank"
DELETED = datetime.datetime(2026, 1, 1)


# ---------------------------------------------------------------------------
# classify (pure)
# ---------------------------------------------------------------------------
def ledger(doc_id, chunk_count=2, *, sha="aa", deleted=False, gone=False):
    return rc.LedgerRow(doc_id=doc_id, chunk_count=chunk_count, vault_exists=not gone,
                        deleted=deleted, vault_sha256=None if gone else sha)


def pts(n=2, *, shas=("aa",), corpora=(CORPUS,)):
    return rc.PointInfo(count=n, sha256=set(shas), corpora=set(corpora))


def classes(rows, points, *, other=(), orphans=None):
    findings = rc.classify(rows, points, corpus=CORPUS, other_corpus_ids=set(other),
                           orphan_vault=orphans or {})
    return {f.doc_id: f.cls for f in findings}


def test_a_document_in_step_is_ok():
    assert classes([ledger("a")], {"a": pts()}) == {"a": rc.OK}


def test_a_document_recorded_empty_without_points_is_empty():
    assert classes([ledger("e", 0)], {}) == {"e": rc.EMPTY}


@pytest.mark.parametrize("row", [ledger("d", deleted=True), ledger("d", gone=True),
                                 ledger("d", 0, deleted=True)])
@pytest.mark.parametrize("points", [{}, {"d": pts(5, shas=("zz", "yy"))}])
def test_missing_in_vault_comes_first(row, points):
    assert classes([row], points) == {"d": rc.MISSING_IN_VAULT}


@pytest.mark.parametrize("chunk_count", [3, None])
def test_a_live_document_recorded_with_points_and_none_in_qdrant(chunk_count):
    assert classes([ledger("m", chunk_count)], {}) == {"m": rc.MISSING_IN_QDRANT}


@pytest.mark.parametrize("corpora", [{"company"}, {None}, {CORPUS, None}])
def test_points_of_another_or_no_corpus_are_a_corpus_mismatch(corpora):
    assert classes([ledger("c")], {"c": pts(corpora=corpora)}) == {"c": rc.CORPUS_MISMATCH}


def test_several_sha256_on_the_points():
    assert classes([ledger("s")], {"s": pts(shas=("aa", "bb"))}) == {"s": rc.SHA_DISAGREE}


def test_a_sha256_the_vault_no_longer_has():
    assert classes([ledger("x")], {"x": pts(shas=("old",))}) == {"x": rc.CHANGED_IN_VAULT}


@pytest.mark.parametrize("chunk_count,n", [(2, 3), (3, 2), (0, 4), (None, 2)])
def test_a_point_count_that_is_not_the_recorded_one(chunk_count, n):
    assert classes([ledger("n", chunk_count)], {"n": pts(n)}) == {"n": rc.COUNT_MISMATCH}


def test_precedence_corpus_then_sha_then_change_then_count():
    rows = [ledger("a"), ledger("b"), ledger("c")]
    points = {"a": pts(9, shas=("p", "q"), corpora={"company"}),
              "b": pts(9, shas=("p", "q")),
              "c": pts(9, shas=("old",))}
    assert classes(rows, points) == {"a": rc.CORPUS_MISMATCH, "b": rc.SHA_DISAGREE,
                                     "c": rc.CHANGED_IN_VAULT}


@pytest.mark.parametrize("vault_sha,shas", [(None, ("aa",)), ("aa", (None,)), (None, (None,))])
def test_no_sha256_to_compare_is_said_not_drift(vault_sha, shas):
    row = rc.LedgerRow(doc_id="q", chunk_count=2, vault_exists=True, deleted=False,
                       vault_sha256=vault_sha)
    assert classes([row], {"q": pts(shas=shas)}) == {"q": rc.NO_SHA}
    assert rc.NO_SHA not in rc.DRIFT_CLASSES


def test_no_sha_with_a_wrong_count_is_a_count_mismatch():
    row = rc.LedgerRow(doc_id="q", chunk_count=2, vault_exists=True, deleted=False,
                       vault_sha256=None)
    assert classes([row], {"q": pts(5)}) == {"q": rc.COUNT_MISMATCH}


def test_orphans_are_told_apart_by_their_documents_row():
    points = {"o-del": pts(), "o-unk": pts(), "o-live": pts()}
    orphans = {"o-del": rc.VaultDoc(exists=True, deleted=True),
               "o-live": rc.VaultDoc(exists=True, deleted=False)}
    assert classes([], points, orphans=orphans) == {
        "o-del": rc.ORPHAN_DELETED, "o-unk": rc.ORPHAN_UNKNOWN, "o-live": rc.ORPHAN_LIVE}


def test_points_of_another_corpus_are_out_of_scope():
    points = {"theirs": pts(corpora={"company"}), "recorded-there": pts(corpora={None})}
    assert classes([], points, other=("recorded-there",)) == {}


def test_an_orphan_without_corpus_key_is_in_scope():
    assert classes([], {"bare": pts(corpora={None})}) == {"bare": rc.ORPHAN_UNKNOWN}


def test_findings_are_sorted_by_doc_id():
    rows = [ledger("b"), ledger("a")]
    findings = rc.classify(rows, {"a": pts(), "b": pts(), "c": pts()}, corpus=CORPUS,
                           other_corpus_ids=set(), orphan_vault={})
    assert [f.doc_id for f in findings] == ["a", "b", "c"]


def test_the_orphans_to_look_up_are_the_in_scope_unrecorded_ones():
    points = {"a": pts(), "o": pts(), "x": pts(corpora={"company"}), "y": pts()}
    assert rc.orphan_candidates([ledger("a")], points, corpus=CORPUS,
                                other_corpus_ids={"y"}) == ["o"]


# ---------------------------------------------------------------------------
# scan_points (qdrant-client local mode)
# ---------------------------------------------------------------------------
def make_store(*, named=False):
    client = QdrantClient(":memory:")
    if named:
        client.create_collection(COLLECTION, vectors_config={
            "dense": models.VectorParams(size=4, distance=models.Distance.COSINE)})
    else:
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=4, distance=models.Distance.COSINE))
    return QdrantStore(client=client, settings=Settings())


_next_id = [0]


def put(store, payloads, *, named=False):
    points = []
    for payload in payloads:
        _next_id[0] += 1
        vec = [0.1, 0.2, 0.3, 0.4 + _next_id[0] / 1000]
        points.append(models.PointStruct(id=_next_id[0], vector={"dense": vec} if named else vec,
                                         payload=payload))
    store.client.upsert(COLLECTION, points=points, wait=True)


def doc(doc_id, n=2, *, corpus=CORPUS, sha="aa"):
    out = []
    for chunk in range(n):
        p = {"doc_id": doc_id, "chunk_number": chunk, "text": "t"}
        if corpus is not None:
            p["corpus"] = corpus
        if sha is not None:
            p["sha256"] = sha
        out.append(p)
    return out


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("page_size", [1, 1000])
def test_scan_groups_every_point_by_doc_id(named, page_size):
    store = make_store(named=named)
    put(store, doc("a", 3) + doc("b", 1, corpus="company", sha="bb") + doc("c", 2, corpus=None,
                                                                         sha=None)
        + [{"text": "no doc id"}], named=named)
    points, no_doc_id = rc.scan_points(store, COLLECTION, page_size=page_size)
    assert no_doc_id == 1
    assert points == {"a": rc.PointInfo(3, {"aa"}, {CORPUS}),
                      "b": rc.PointInfo(1, {"bb"}, {"company"}),
                      "c": rc.PointInfo(2, {None}, {None})}


def test_scan_reads_no_vector(monkeypatch):
    store = make_store()
    put(store, doc("a"))
    seen = []
    real = store.client.scroll

    def spy(*args, **kwargs):
        seen.append((kwargs.get("with_vectors"), kwargs.get("with_payload")))
        return real(*args, **kwargs)

    monkeypatch.setattr(store.client, "scroll", spy)
    rc.scan_points(store, COLLECTION, page_size=10)
    assert seen and all(v is False and set(p) == {"doc_id", "corpus", "sha256"} for v, p in seen)


# ---------------------------------------------------------------------------
# run_reconcile against a scripted vault
# ---------------------------------------------------------------------------
class Cursor:
    def __init__(self, conn):
        self._conn = conn
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        flat = " ".join(sql.split())
        self._conn.executed.append((flat, params))
        head = flat.split()[0].upper()
        assert head == "SELECT", f"reconcile wrote to the vault: {flat}"
        if "information_schema" in flat or "pg_index" in flat or "pg_catalog" in flat:
            self._rows = []
            return
        if flat.startswith("SELECT count(*) FROM rag_ingestions"):
            self._rows = [(sum(1 for r in self._conn.ledger if (r["chunk_count"] or 0) > 0)
                           + sum(self._conn.other_corpora.values()),)]
            return
        if flat.startswith("SELECT corpus, count(*) FROM rag_ingestions"):
            assert params["collection"]
            counts = {**({CORPUS: len(self._conn.ledger)} if self._conn.ledger else {}),
                      **self._conn.other_corpora}
            self._rows = sorted(counts.items())
            return
        if "FROM rag_ingestions r" in flat:
            assert params["collection"] == COLLECTION and params["corpus"] == CORPUS
            self._rows = [(r["doc_id"], r["chunk_count"], r.get("vault_doc_id", r["doc_id"]),
                           r.get("deleted_at"), r.get("sha256", "aa"))
                          for r in sorted(self._conn.ledger, key=lambda r: r["doc_id"])]
            return
        if "FROM rag_ingestions WHERE" in flat:
            self._rows = [(d,) for d in self._conn.other_ids]
            return
        if "FROM documents" in flat:
            wanted = set(params["doc_ids"])
            self._rows = [(d, deleted) for d, deleted in self._conn.documents.items()
                          if d in wanted]
            return
        raise AssertionError(f"unexpected SQL: {flat}")

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0]


class Conn:
    def __init__(self, ledger=(), *, other_ids=(), documents=None):
        self.ledger = list(ledger)
        self.other_ids = list(other_ids)
        self.other_corpora = {}  # {corpus: documents the ledger records under it}
        self.documents = dict(documents or {})
        self.executed = []
        self.closed = False
        self.rollbacks = 0

    def cursor(self):
        return Cursor(self)

    def commit(self):
        raise AssertionError("reconcile never commits")

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


def row(doc_id, chunk_count=2, **kw):
    return {"doc_id": doc_id, "chunk_count": chunk_count, **kw}


def snapshot(store):
    points, _ = store.client.scroll(COLLECTION, limit=10_000, with_payload=True, with_vectors=True)
    return {p.id: (dict(p.payload), list(p.vector)) for p in points}


def run(conn, store, tmp_path, **kw):
    path = tmp_path / "out.csv"
    stats = rc.run_reconcile(conn, store, corpus=CORPUS, collection=COLLECTION, csv_path=path,
                             **kw)
    with path.open(encoding="utf-8") as fh:
        return stats, list(csv.DictReader(fh))


def test_run_reports_every_class_and_writes_nothing(tmp_path):
    store = make_store()
    put(store, doc("ok") + doc("del") + doc("orph") + doc("theirs", corpus="company")
        + [{"text": "x"}])
    conn = Conn([row("ok"), row("del", deleted_at=DELETED), row("lost"), row("blank", 0)],
                documents={"orph": DELETED})
    before = snapshot(store)
    stats, rows = run(conn, store, tmp_path)
    assert snapshot(store) == before
    assert stats.classes[rc.OK] == 1 and stats.classes[rc.EMPTY] == 1
    assert stats.classes[rc.MISSING_IN_VAULT] == 1 and stats.classes[rc.MISSING_IN_QDRANT] == 1
    assert stats.classes[rc.ORPHAN_DELETED] == 1
    assert stats.points_scanned == 9 and stats.no_doc_id == 1 and stats.other_corpus_points == 2
    assert stats.drift == 3
    assert {r["doc_id"]: r["class"] for r in rows} == {
        "del": rc.MISSING_IN_VAULT, "lost": rc.MISSING_IN_QDRANT, "orph": rc.ORPHAN_DELETED}
    lost = next(r for r in rows if r["doc_id"] == "lost")
    assert lost["ledger_chunk_count"] == "2" and lost["points"] == "0"
    assert conn.rollbacks >= 1  # the read transaction ends before Qdrant is read


def test_run_with_nothing_drifted_has_no_drift(tmp_path):
    store = make_store()
    put(store, doc("a"))
    stats, rows = run(conn := Conn([row("a")]), store, tmp_path)
    assert stats.drift == 0 and rows == []
    assert not [s for s, _ in conn.executed if "FROM documents" in s and "ANY" in s]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    import data_orchestrator.core as core
    import data_orchestrator.vault as vault_mod

    monkeypatch.setenv("DATA_ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("DATA_ORCHESTRATOR_EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    store = make_store()
    conn = Conn()
    monkeypatch.setattr(vault_mod, "connect", lambda: conn)
    monkeypatch.setattr(vault_mod, "require_contract_schema", lambda conn: None)
    monkeypatch.setattr(core, "build_store", lambda settings: store)
    return store, conn


def test_cli_exits_0_when_nothing_drifted(cli_env, capsys):
    store, conn = cli_env
    put(store, doc("a"))
    conn.ledger = [row("a")]
    assert cli.main(["reconcile", "--collection", COLLECTION]) == 0
    out = capsys.readouterr().out
    assert "read-only" in out and "  ok                 : 1" in out
    assert conn.closed


def test_cli_exits_3_on_drift_and_names_it(cli_env, capsys, tmp_path):
    store, conn = cli_env
    put(store, doc("a") + doc("orph"))
    conn.ledger = [row("a")]
    out_csv = tmp_path / "r.csv"
    assert cli.main(["reconcile", "--collection", COLLECTION, "--csv", str(out_csv)]) == 3
    captured = capsys.readouterr()
    assert "  orphan-unknown     : 1" in captured.out
    assert "drift" in captured.err and "orphan-unknown" in captured.err
    assert out_csv.read_text(encoding="utf-8").startswith("doc_id,class,")


def test_cli_default_csv_goes_to_the_state_dir(cli_env, tmp_path):
    assert cli.main(["reconcile", "--collection", COLLECTION]) == 0
    (path,) = (tmp_path / "state").glob(f"reconcile-{COLLECTION}-*.csv")
    assert path.read_text(encoding="utf-8").startswith("doc_id,class,")


@pytest.mark.parametrize("recorded,said", [
    ({"company": 3}, ["none of them an orphan of corpus", "company (3)", "run again with --corpus company"]),
    ({"company": 3, "macro": 1}, ["company (3), macro (1)",
                                  "run again with --corpus set to one of them"]),
    ({}, ["records no document of this collection under any corpus"]),
])
def test_cli_a_corpus_the_ledger_does_not_record_is_no_clean_audit(
        cli_env, capsys, tmp_path, monkeypatch, recorded, said):
    """--corpus forgotten on the company collection: every point would be "elsewhere", no class
    counted, a header-only CSV and exit 0 on a collection that may well have drifted."""
    store, conn = cli_env
    put(store, doc("gone", corpus="company") + doc("orph", corpus="company"))
    conn.other_corpora = recorded
    monkeypatch.setattr(rc, "scan_points", lambda *a, **k: pytest.fail("scanned"))
    before = snapshot(store)
    earlier = tmp_path / "earlier.csv"
    earlier.write_text("the CSV of an earlier audit", encoding="utf-8")
    assert cli.main(["reconcile", "--collection", COLLECTION]) == 1
    assert cli.main(["reconcile", "--collection", COLLECTION, "--csv", str(earlier)]) == 1
    captured = capsys.readouterr()
    assert "error: fatal: UnrecordedCorpusError:" in captured.err
    for text in [f"'{COLLECTION}'", f"'{CORPUS}'", *said]:
        assert text in captured.err
    assert "Done" not in captured.out
    assert not list((tmp_path / "state").glob("*.csv"))
    assert earlier.read_text(encoding="utf-8") == "the CSV of an earlier audit"
    assert snapshot(store) == before and conn.closed


@pytest.mark.parametrize("points", [
    [{"doc_id": "old", "sha256": "aa"}],                        # no corpus key
    [{"doc_id": "old", "corpus": CORPUS}],                      # another corpus's value
    [{"corpus": CORPUS}, {"text": "neither key"}],              # no doc_id
], ids=["no-corpus-key", "wrong-corpus-value", "no-doc-id"])
def test_cli_points_the_audit_would_not_list_do_not_make_it_clean(cli_env, capsys, points):
    """--corpus forgotten again: these points carry the default corpus or none, but their
    document is recorded under company, or they name no document. No orphan would be listed."""
    store, conn = cli_env
    put(store, doc("a", corpus="company") + points)
    conn.other_corpora, conn.other_ids = {"company": 2}, ["a", "old"]
    assert cli.main(["reconcile", "--collection", COLLECTION]) == 1
    assert "run again with --corpus company" in capsys.readouterr().err


@pytest.mark.parametrize("page_size", ["1", "1000"])
@pytest.mark.parametrize("corpus", [CORPUS, None, ""], ids=["corpus", "no-corpus-key", "empty"])
@pytest.mark.parametrize("recorded", [{}, {"company": 1}], ids=["ledger-less", "mixed"])
def test_cli_points_of_a_corpus_the_ledger_lost_are_listed_as_orphans(
        cli_env, capsys, tmp_path, recorded, corpus, page_size):
    """A lost ledger, a --no-vault run, or a mixed collection that lost the rows of one corpus:
    the points are the corpus's own (or carry none), and only this audit lists them."""
    store, conn = cli_env
    # "bare" is read before the orphans: recorded under company, its points name no corpus.
    put(store, doc("bare", corpus=None if recorded else corpus)
        + doc("theirs", corpus="company" if recorded else corpus)
        + doc("unk", corpus=corpus) + doc("del", corpus=corpus))
    conn.other_corpora, conn.other_ids = recorded, ["bare", "theirs"] if recorded else []
    conn.documents = {"del": DELETED}
    out_csv = tmp_path / "r.csv"
    assert cli.main(["reconcile", "--collection", COLLECTION, "--csv", str(out_csv),
                     "--page-size", page_size]) == 3
    assert "UnrecordedCorpusError" not in capsys.readouterr().err
    with out_csv.open(encoding="utf-8") as fh:
        listed = {r["doc_id"]: r["class"] for r in csv.DictReader(fh)}
    assert listed == {"unk": rc.ORPHAN_UNKNOWN, "del": rc.ORPHAN_DELETED,
                      **({} if recorded else dict.fromkeys(["bare", "theirs"],
                                                           rc.ORPHAN_UNKNOWN))}


def test_a_refused_key_while_looking_for_orphans_is_a_qdrant_auth_error(cli_env, capsys,
                                                                        monkeypatch):
    from qdrant_client.http.exceptions import UnexpectedResponse

    store, conn = cli_env
    put(store, doc("a", corpus="company"))
    conn.other_corpora = {"company": 1}

    def refuse(*a, **k):
        raise UnexpectedResponse(403, "Forbidden", b"denied", None)

    monkeypatch.setattr(store.client, "scroll", refuse)
    assert cli.main(["reconcile", "--collection", COLLECTION]) == 1
    assert "error: fatal: QdrantAuthError:" in capsys.readouterr().err


def test_cli_a_corpus_beside_others_in_the_ledger_is_audited(cli_env, capsys):
    store, conn = cli_env
    put(store, doc("a") + doc("theirs", corpus="company"))
    conn.ledger, conn.other_corpora, conn.other_ids = [row("a")], {"company": 1}, ["theirs"]
    assert cli.main(["reconcile", "--collection", COLLECTION]) == 0
    assert "  points elsewhere   : 2 (other corpora)" in capsys.readouterr().out


def test_cli_an_empty_qdrant_for_a_recorded_ledger_is_fatal(cli_env, capsys):
    _store, conn = cli_env
    conn.ledger = [row("a")]
    assert cli.main(["reconcile", "--collection", COLLECTION]) == 1
    assert "MissingPointsError" in capsys.readouterr().err


def test_cli_a_missing_collection_is_fatal(cli_env, capsys):
    assert cli.main(["reconcile", "--collection", "nope"]) == 1
    assert "error: fatal:" in capsys.readouterr().err


@pytest.mark.parametrize("extra,message", [
    (["--write"], "read-only"),
    (["--page-size", "0"], "--page-size"),
    (["--doc-ids", "a"], "--doc-ids"),
    (["--count-only"], "--count-only"),
    (["--limit", "3"], "--limit"),
])
def test_cli_usage_errors(cli_env, capsys, extra, message):
    assert cli.main(["reconcile", "--collection", COLLECTION, *extra]) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--pipeline"], ["--out", "w.jsonl"], ["--work", "w.jsonl"],
                                   ["--spool", "s"], ["--keep-spool"], ["--years", "2020-2021"]])
def test_cli_stage_flags_are_refused(cli_env, capsys, extra):
    assert cli.main(["reconcile", "--collection", COLLECTION, *extra]) == 2
    assert extra[0] in capsys.readouterr().err


def test_cli_an_unwritable_csv_fails_before_the_scan(cli_env, capsys, tmp_path, monkeypatch):
    store, _conn = cli_env
    scanned = []
    monkeypatch.setattr(rc, "scan_points", lambda *a, **k: scanned.append(1) or ({}, 0))
    target = tmp_path / "a-dir"
    target.mkdir()
    assert cli.main(["reconcile", "--collection", COLLECTION, "--csv", str(target)]) == 1
    assert "error: fatal:" in capsys.readouterr().err and scanned == []


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_key_during_the_scan_is_a_qdrant_auth_error(monkeypatch, status):
    from qdrant_client.http.exceptions import UnexpectedResponse
    from rag_engine.store import QdrantAuthError

    store = make_store()

    def refuse(*a, **k):
        raise UnexpectedResponse(status, "Forbidden", b"denied", None)

    monkeypatch.setattr(store.client, "scroll", refuse)
    with pytest.raises(QdrantAuthError):
        rc.scan_points(store, COLLECTION)


def test_another_error_mentioning_not_found_is_not_a_missing_collection(monkeypatch):
    from qdrant_client.http.exceptions import UnexpectedResponse
    from rag_engine.store import MissingIndexError

    store = make_store()

    def strict(*a, **k):
        raise UnexpectedResponse(400, "Bad Request", b"Index required but not found for x", None)

    monkeypatch.setattr(store.client, "scroll", strict)
    with pytest.raises(MissingIndexError):
        rc.scan_points(store, COLLECTION)


def test_a_missing_collection_on_a_server_is_a_sync_error(monkeypatch):
    from qdrant_client.http.exceptions import UnexpectedResponse

    store = make_store()

    def missing(*a, **k):
        raise UnexpectedResponse(404, "Not Found", b"Not found: Collection `x` doesn't exist!",
                                 None)

    monkeypatch.setattr(store.client, "scroll", missing)
    with pytest.raises(rc.SyncError, match="does not exist"):
        rc.scan_points(store, COLLECTION)


def test_sync_flags_are_still_refused_by_an_ingestion(capsys):
    assert cli.main(["vault", "--csv", "x.csv"]) == 2
    assert "only apply to" in capsys.readouterr().err
