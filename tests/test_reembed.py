"""reembed: write named documents again (upsert with this run's ingestion_date), then
delete their points of an earlier ingestion."""
from __future__ import annotations

from pathlib import Path

import pytest

from data_orchestrator import policy
from data_orchestrator import reembed as re_
from data_orchestrator.sources import vault as vault_source

COLLECTION = "c-test"
CORPUS = "central-bank"


# ---------------------------------------------------------------------------
# Small pieces
# ---------------------------------------------------------------------------
def test_parse_doc_ids_from_a_comma_list_keeps_order_and_drops_duplicates():
    assert re_.parse_doc_ids("b, a,,b ,c") == ["b", "a", "c"]


def test_parse_doc_ids_from_a_file(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("# BIS speeches\n\nbis-1\n  bis-2  \nbis-1\n# end\n", encoding="utf-8")
    assert re_.parse_doc_ids(f"@{path}") == ["bis-1", "bis-2"]


@pytest.mark.parametrize("value", ["", " , ", "@"])
def test_parse_doc_ids_refuses_an_empty_list(value):
    with pytest.raises(ValueError):
        re_.parse_doc_ids(value)


def test_parse_doc_ids_refuses_a_missing_file(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        re_.parse_doc_ids(f"@{tmp_path / 'nope.txt'}")


def test_parse_doc_ids_refuses_an_id_with_a_comma_in_a_file(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one doc_id per line"):
        re_.parse_doc_ids(f"@{path}")


def test_the_cap_has_a_default_and_refuses_garbage(monkeypatch):
    monkeypatch.delenv(policy.REEMBED_MAX_DOCS_ENV, raising=False)
    assert policy.reembed_max_docs() == 200
    monkeypatch.setenv(policy.REEMBED_MAX_DOCS_ENV, " 5 ")
    assert policy.reembed_max_docs() == 5
    for bad in ("0", "-1", "1.5", "x"):
        monkeypatch.setenv(policy.REEMBED_MAX_DOCS_ENV, bad)
        with pytest.raises(ValueError):
            policy.reembed_max_docs()


def test_the_selection_can_be_narrowed_to_doc_ids():
    sql, params = vault_source.build_selection_sql(CORPUS, COLLECTION, doc_ids=["a", "b"])
    assert "d.doc_id = ANY(%(doc_ids)s)" in sql and params["doc_ids"] == ["a", "b"]
    sql, params = vault_source.build_selection_sql(CORPUS, COLLECTION)
    assert "doc_ids" not in sql and "doc_ids" not in params


def test_the_selection_can_take_recorded_rows_instead_of_the_anti_join():
    sql, _ = vault_source.build_selection_sql(CORPUS, COLLECTION, doc_ids=["a"], recorded=True)
    assert "r.doc_id IS NOT NULL" in sql and "r.doc_id IS NULL" not in sql
    sql, _ = vault_source.build_selection_sql(CORPUS, COLLECTION)
    assert "r.doc_id IS NULL" in sql and "IS NOT NULL" not in sql


def test_an_ingestion_date_reaches_every_point(tmp_path):
    from qdrant_client import QdrantClient
    from rag_engine.config import Settings
    from rag_engine.store import QdrantStore

    from data_orchestrator.core import run_ingest
    from tests.test_core_engine import FakeEmbedder, _md_item

    store = QdrantStore(client=QdrantClient(":memory:"), settings=Settings())
    stats = run_ingest([_md_item(tmp_path)], collection=COLLECTION, store=store,
                       embedder=FakeEmbedder(), ingestion_date="2026-12-23T09:00:00+00:00")
    points, _ = store.client.scroll(COLLECTION, limit=100, with_payload=True)
    assert stats.docs_ingested == 1 and points
    assert {p.payload["ingestion_date"] for p in points} == {"2026-12-23T09:00:00+00:00"}


# ---------------------------------------------------------------------------
# Planning and writing (local-mode Qdrant, the engine's fake embedder, real chunking)
# ---------------------------------------------------------------------------
from qdrant_client import QdrantClient  # noqa: E402
from rag_engine.config import Settings  # noqa: E402
from rag_engine.store import QdrantStore  # noqa: E402

from data_orchestrator.core import SourceItem, run_ingest  # noqa: E402
from tests.test_core_engine import FakeEmbedder  # noqa: E402

OLD = "2026-11-17T10:00:00"
NEW = "2026-12-23T09:00:00+00:00"
PARA = ("This is a substantial paragraph about monetary policy with enough words to make the "
        "chunker produce a chunk of its own. It talks about rates, inflation and the outlook, "
        "and it keeps going for a while so that the minimum chunk length is met. ")


def write_md(path, paragraphs):
    path.write_text("# Speech\n\n" + "\n\n".join(PARA * 3 for _ in range(paragraphs)) + "\n",
                    encoding="utf-8")
    return path


def write_pdf(path, pages_text):
    """One string per page ("" = a blank page)."""
    import fitz

    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=9)
    doc.save(path)
    doc.close()
    return path


def sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def item(path, doc_id, corpus=CORPUS, **payload):
    """A vault row's item: its ``sha256`` is the file's as it is now (the vault knows
    this version), unless ``payload`` says otherwise."""
    base = {"corpus": corpus, "source_code": "bis",
            "sha256": sha(path) if Path(path).is_file() else "f" * 64}
    return SourceItem(doc_id=doc_id, path=path, payload={**base, **payload})


def make_store():
    store = QdrantStore(client=QdrantClient(":memory:"), settings=Settings())
    store.ensure_collection(COLLECTION, 8)
    return store


def seed(store, items):
    run_ingest(items, collection=COLLECTION, store=store, embedder=FakeEmbedder(),
               ingestion_date=OLD)


def points_of(store, doc_id=None):
    pts, _ = store.client.scroll(COLLECTION, limit=10_000, with_payload=True)
    return [p for p in pts if doc_id is None or p.payload.get("doc_id") == doc_id]


class Ledger:
    """The real ledger's interface: (corpus, doc_id) recorded with chunk counts."""

    def __init__(self, recorded=None, fail_on=()):
        self.recorded = dict(recorded or {})
        self.marks = []
        self.fail_on = set(fail_on)

    def __contains__(self, doc_id):
        return doc_id in self.recorded

    def __len__(self):
        return len(self.recorded)

    def mark(self, doc_id, chunks, payload=None):
        if doc_id in self.fail_on:
            self.fail_on.discard(doc_id)
            raise RuntimeError("ledger write failed")
        self.recorded[doc_id] = chunks
        self.marks.append((doc_id, chunks))


class Vault:
    """The three planning queries; ``documents``: doc_id -> deleted_at."""

    def __init__(self, recorded, *, elsewhere=(), documents=None):
        self.recorded = dict(recorded)
        self.elsewhere = set(elsewhere)
        self.documents = ({d: None for d in recorded} if documents is None else dict(documents))
        self.executed = []

    def cursor(self):
        vault = self

        class Cur:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def execute(self, sql, params):
                vault.executed.append(sql)
                assert sql.lstrip().upper().startswith("SELECT")
                wanted = params["doc_ids"]
                if sql is re_.LEDGER_SQL:
                    self.rows = [(d, n) for d, n in vault.recorded.items() if d in wanted]
                elif sql is re_.OTHER_CORPUS_SQL:
                    self.rows = [(d,) for d in vault.elsewhere if d in wanted]
                elif sql is re_.DOCUMENTS_SQL:
                    self.rows = [(d, x) for d, x in vault.documents.items() if d in wanted]
                else:
                    raise AssertionError(sql)

            def fetchall(self):
                return self.rows

        return Cur()

    def rollback(self):
        pass

    def commit(self):
        raise AssertionError("planning never commits")


def selection(items_by_id, refused=()):
    seen = {}

    def iter_items(conn, corpus, collection, *, refused: list, doc_ids, recorded,
                   supported_mimes=None):
        seen.update(corpus=corpus, collection=collection, doc_ids=doc_ids, recorded=recorded)
        for doc_id in doc_ids:
            if doc_id in refused_ids:
                refused.append(doc_id)
            elif doc_id in items_by_id:
                yield items_by_id[doc_id]
    refused_ids = set(refused)
    iter_items.seen = seen
    return iter_items


def plan(vault, store, ids, items_by_id, refused=()):
    sel = selection(items_by_id, refused)
    targets = re_.plan_targets(vault, store, corpus=CORPUS, collection=COLLECTION,
                               doc_ids=ids, iter_items=sel)
    assert sel.seen["recorded"] is True and sel.seen["doc_ids"] == list(ids)
    return {t.doc_id: t for t in targets}


def test_planning_accepts_recorded_live_documents_and_counts_their_points(tmp_path):
    store = make_store()
    a = item(write_md(tmp_path / "a.md", 3), "a")
    seed(store, [a])
    targets = plan(Vault({"a": 3}), store, ["a"], {"a": a})
    assert targets["a"].refusal == "" and targets["a"].points_before == len(points_of(store))
    assert targets["a"].chunk_count == 3


def test_planning_refuses_every_bad_id_and_says_why(tmp_path):
    store = make_store()
    ok = item(write_md(tmp_path / "ok.md", 1), "ok")
    gone = item(tmp_path / "gone.md", "gone")  # file never written
    mixed = item(write_md(tmp_path / "mixed.md", 1), "mixed")
    bare = item(write_md(tmp_path / "bare.md", 1), "bare")
    seed(store, [ok, mixed, item(mixed.path, "mixed", corpus="company"), bare])
    store.client.set_payload(COLLECTION, payload={"corpus": None},
                             points=[p.id for p in points_of(store, "bare")][:1])
    vault = Vault({"ok": 1, "gone": 1, "mixed": 1, "bare": 1, "dup": 1, "del": 1, "row": 1,
                   "unsup": 1, "path": 1},
                  elsewhere={"dup", "theirs"},
                  documents={"ok": None, "gone": None, "mixed": None, "bare": None, "dup": None,
                             "del": OLD, "unsup": None, "path": None, "theirs": None})
    ids = ["ok", "unknown", "theirs", "dup", "del", "row", "unsup", "path", "gone", "mixed",
           "bare"]
    targets = plan(vault, store, ids,
                   {"ok": ok, "gone": gone, "mixed": mixed, "bare": bare}, refused={"path"})
    why = {d: t.refusal for d, t in targets.items()}
    assert why["ok"] == ""
    assert "not recorded" in why["unknown"]
    assert "under another corpus only" in why["theirs"]
    assert "also recorded" in why["dup"]
    assert "deleted" in why["del"]
    assert why["row"] == "no documents row"
    assert "cannot read" in why["unsup"]
    assert "local_path refused" in why["path"]
    assert "file missing" in why["gone"]
    assert "another corpus" in why["mixed"] and "another corpus" in why["bare"]
    assert list(targets) == ids


def test_planning_refuses_a_missing_collection_without_creating_it(tmp_path):
    store = QdrantStore(client=QdrantClient(":memory:"), settings=Settings())
    with pytest.raises(re_.ReembedRefused, match="does not exist"):
        re_.plan_targets(Vault({}), store, corpus=CORPUS, collection=COLLECTION,
                         doc_ids=["a"], iter_items=selection({}))
    assert not store.client.collection_exists(COLLECTION)


def reembed(store, targets, ledger, **kw):
    return re_.run_reembed(targets, inner_ledger=ledger, store=store, collection=COLLECTION,
                           corpus=CORPUS, ingestion_date=NEW, embedder=FakeEmbedder(), **kw)


def ready(vault, store, ids, items_by_id):
    targets = re_.plan_targets(vault, store, corpus=CORPUS, collection=COLLECTION, doc_ids=ids,
                               iter_items=selection(items_by_id))
    assert all(not t.refusal for t in targets), [t.refusal for t in targets]
    return targets


def test_a_reprint_with_fewer_chunks_leaves_no_stale_point(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 6)
    other = item(write_md(tmp_path / "o.md", 2), "other")
    seed(store, [item(path, "s"), other])
    before_other = {p.id: p.payload for p in points_of(store, "other")}
    n_old = len(points_of(store, "s"))
    write_md(path, 2)  # the re-print: shorter
    ledger = Ledger({"s": n_old, "other": len(before_other)})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    stats, rows = reembed(store, targets, ledger)
    new = points_of(store, "s")
    assert 0 < len(new) < n_old
    assert {p.payload["ingestion_date"] for p in new} == {NEW}
    assert ledger.marks == [("s", len(new))]
    assert rows["s"].status == "reembedded" and rows["s"].stale_deleted == n_old - len(new)
    assert {p.id: p.payload for p in points_of(store, "other")} == before_other
    assert stats.docs_ingested == 1


def section(n, tag):
    return "\n\n".join(f"Section {tag}{i}. " + PARA.replace("monetary", f"{tag}{i} monetary") * 2
                       for i in range(n))


def test_a_reprint_whose_chunks_move_pages_leaves_no_stale_point(tmp_path):
    store = make_store()
    path = write_pdf(tmp_path / "p.pdf", [section(3, "a"), section(3, "b")])
    seed(store, [item(path, "p")])
    old_ids = {p.id for p in points_of(store, "p")}
    assert len(old_ids) == 2
    write_pdf(path, [section(3, "a") + "\n\n" + section(3, "b")])  # one page now
    ledger = Ledger({"p": len(old_ids)})
    targets = ready(Vault(ledger.recorded), store, ["p"], {"p": item(path, "p")})
    _stats, rows = reembed(store, targets, ledger)
    new = points_of(store, "p")
    assert {p.id for p in new} - old_ids  # a chunk landed under another id...
    assert {p.payload["ingestion_date"] for p in new} == {NEW}  # ...and no old point is left
    assert len(new) == 2 and rows["p"].stale_deleted == 1


def test_the_first_failure_stops_the_run_and_the_rest_is_untouched(tmp_path):
    store = make_store()
    paths = {d: write_md(tmp_path / f"{d}.md", 2) for d in "abc"}
    seed(store, [item(p, d) for d, p in paths.items()])
    before_c = {p.id: p.payload for p in points_of(store, "c")}
    ledger = Ledger({d: 2 for d in "abc"}, fail_on={"b"})
    targets = ready(Vault(ledger.recorded), store, list("abc"),
                    {d: item(p, d) for d, p in paths.items()})
    with pytest.raises(re_.ReembedStopped, match="'b'") as info:
        reembed(store, targets, ledger)
    rows = info.value.reembed_rows
    assert [rows[d].status for d in "abc"] == ["reembedded", "not-recorded", "not-reached"]
    assert info.value.ingest_stats.docs_ingested == 1
    assert {p.id: p.payload for p in points_of(store, "c")} == before_c


def test_a_crash_before_the_stale_delete_is_finished_by_a_rerun(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 5)
    seed(store, [item(path, "s")])
    write_md(path, 2)
    ledger = Ledger({"s": len(points_of(store, "s"))})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})

    def crash(*a, **k):
        raise ConnectionError("Qdrant went away")

    with pytest.raises(re_.ReembedStopped):
        reembed(store, targets, ledger, delete=crash)
    assert ledger.marks == []  # not recorded: the old row stays, rag_ingestions ⊆ Qdrant
    assert {p.payload["ingestion_date"] for p in points_of(store, "s")} == {OLD, NEW}

    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    _stats, rows = reembed(store, targets, ledger)
    assert {p.payload["ingestion_date"] for p in points_of(store, "s")} == {NEW}
    assert rows["s"].status == "reembedded" and ledger.marks == [("s", len(points_of(store, "s")))]


def test_an_empty_reprint_of_a_document_with_chunks_stops_and_keeps_it(tmp_path):
    store = make_store()
    path = write_pdf(tmp_path / "e.pdf", [PARA * 4])
    seed(store, [item(path, "e")])
    before = {p.id: p.payload for p in points_of(store, "e")}
    write_pdf(path, [""])  # no text layer this time
    ledger = Ledger({"e": len(before)})
    targets = ready(Vault(ledger.recorded), store, ["e"], {"e": item(path, "e")})
    with pytest.raises(re_.EmptyReprintError) as info:
        reembed(store, targets, ledger)
    assert info.value.reembed_rows["e"].status == "stopped-empty"
    assert {p.id: p.payload for p in points_of(store, "e")} == before and ledger.marks == []


def test_the_guard_runs_before_each_document(tmp_path):
    store = make_store()
    paths = {d: write_md(tmp_path / f"{d}.md", 1) for d in "ab"}
    seed(store, [item(p, d) for d, p in paths.items()])
    ledger = Ledger({d: 1 for d in "ab"})
    targets = ready(Vault(ledger.recorded), store, list("ab"),
                    {d: item(p, d) for d, p in paths.items()})
    calls = []
    reembed(store, targets, ledger, guard=lambda: calls.append(len(ledger.marks)))
    assert calls == [0, 1]


def test_a_refused_target_is_never_written(tmp_path):
    store = make_store()
    targets = [re_.Target("x", 1, 0, None, refusal="not recorded")]
    with pytest.raises(ValueError, match="refused"):
        reembed(store, targets, Ledger({"x": 1}))


def test_the_csv_has_one_row_per_doc_id(tmp_path):
    rows = [re_.Row("a", 3, 3, 2, 1, "reembedded"), re_.Row("b", 1, 1)]
    path = tmp_path / "r.csv"
    re_.write_csv(path, rows)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(re_.CSV_COLUMNS)
    assert lines[1].startswith("a,3,3,2,1,reembedded") and lines[2].startswith("b,1,1,,,not-reached")
    assert "file_sha256" in re_.CSV_COLUMNS


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
from data_orchestrator import cli  # noqa: E402


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    """The CLI around a local-mode store, the engine's fake embedder, a planning
    vault and a recording ledger; the locks and the contract check recorded."""
    import data_orchestrator.core as core
    import data_orchestrator.vault as vault_mod
    from data_orchestrator.sources import vault as vault_source

    monkeypatch.setenv("DATA_ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("DATA_ORCHESTRATOR_EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    store = make_store()
    env = type("Env", (), {})()
    env.store, env.items, env.calls = store, {}, []
    env.ledger = Ledger()
    env.vault = Vault({})
    env.vault.close = lambda: env.calls.append("close")
    env.vault.closed = 0
    monkeypatch.setattr(vault_mod, "connect", lambda: env.vault)
    monkeypatch.setattr(vault_mod, "require_contract_schema", lambda conn: env.calls.append("contract"))
    monkeypatch.setattr(vault_mod, "require_ledger_points",
                        lambda conn, st, coll: env.calls.append("ledger-points"))
    monkeypatch.setattr(vault_mod, "lock_ingestion",
                        lambda conn, coll, holder: env.calls.append(("lock", coll, holder)))
    monkeypatch.setattr(vault_mod, "check_ingestion_lock",
                        lambda conn, coll, holder: env.calls.append("guard"))
    monkeypatch.setattr(vault_mod, "insert_run_report",
                        lambda conn, rep: env.calls.append(("report", rep)))

    def make_ledger(conn, collection, corpus, embedding_model, embedding_version):
        env.ledger.recorded = dict(env.vault.recorded)
        return env.ledger

    monkeypatch.setattr(vault_mod, "VaultLedger", make_ledger)
    monkeypatch.setattr(vault_source, "iter_items", lambda *a, **k: selection(env.items)(*a, **k))
    monkeypatch.setattr(core, "build_store", lambda settings: store)
    monkeypatch.setattr(core, "build_embedder", lambda settings: FakeEmbedder())
    monkeypatch.setattr(cli, "build_store", lambda settings: store, raising=False)
    return env


def seeded(env, tmp_path, ids, paragraphs=4):
    paths = {d: write_md(tmp_path / f"{d}.md", paragraphs) for d in ids}
    seed(env.store, [item(p, d) for d, p in paths.items()])
    env.vault.recorded = {d: len(points_of(env.store, d)) for d in ids}
    env.vault.documents = {d: None for d in ids}
    env.items = {d: item(p, d) for d, p in paths.items()}
    return paths


def run_cli(*extra):
    return cli.main(["reembed", "--corpus", CORPUS, "--collection", COLLECTION, *extra])


def test_cli_dry_run_lists_what_it_would_do_and_writes_nothing(cli_env, tmp_path, capsys):
    seeded(cli_env, tmp_path, ["a", "b"])
    before = {p.id: p.payload for p in points_of(cli_env.store)}
    out_csv = tmp_path / "r.csv"
    assert run_cli("--doc-ids", "a,b", "--csv", str(out_csv)) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and "would re-embed 2 document(s)" in out
    assert {p.id: p.payload for p in points_of(cli_env.store)} == before
    assert not any(isinstance(c, tuple) and c[0] in ("lock", "report") for c in cli_env.calls)
    assert out_csv.read_text(encoding="utf-8").count("would-reembed") == 2


def test_cli_write_reembeds_takes_the_ingestion_lock_and_reports(cli_env, tmp_path, capsys):
    paths = seeded(cli_env, tmp_path, ["a", "b"], paragraphs=6)
    write_md(paths["a"], 2)
    cli_env.items["a"] = item(paths["a"], "a")  # the vault knows the re-print
    assert run_cli("--doc-ids", "a,b", "--write") == 0
    assert ("lock", COLLECTION, "reembed") in cli_env.calls
    assert cli_env.calls.index("contract") < cli_env.calls.index("guard")
    assert cli_env.calls.count("guard") == 2
    (rep,) = [c[1] for c in cli_env.calls if isinstance(c, tuple) and c[0] == "report"]
    assert rep["command"] == "reembed" and rep["outcome"] == "ok" and rep["totals"]["docs_new"] == 2
    assert {p.payload["ingestion_date"] for p in points_of(cli_env.store)} != {OLD}
    assert len({p.payload["ingestion_date"] for p in points_of(cli_env.store)}) == 1
    assert [d for d, _ in cli_env.ledger.marks] == ["a", "b"]
    (path,) = (tmp_path / "state").glob(f"reembed-{COLLECTION}-*.csv")
    assert path.read_text(encoding="utf-8").count("reembedded") == 2


def test_cli_refuses_before_any_write_and_names_every_bad_id(cli_env, tmp_path, capsys):
    seeded(cli_env, tmp_path, ["a"])
    before = {p.id: p.payload for p in points_of(cli_env.store)}
    assert run_cli("--doc-ids", "a,nope,also-nope", "--write") == 2
    err = capsys.readouterr().err
    assert "nope" in err and "also-nope" in err and "not recorded" in err
    assert {p.id: p.payload for p in points_of(cli_env.store)} == before
    assert cli_env.ledger.marks == []


def test_cli_a_stopped_run_writes_a_failed_report_and_exits_1(cli_env, tmp_path, capsys):
    seeded(cli_env, tmp_path, ["a", "b"])
    cli_env.ledger.fail_on = {"a"}
    assert run_cli("--doc-ids", "a,b", "--write") == 1
    (rep,) = [c[1] for c in cli_env.calls if isinstance(c, tuple) and c[0] == "report"]
    assert rep["command"] == "reembed" and rep["outcome"] == "failed" and "ReembedStopped" in rep["fatal"]
    assert "error: fatal: ReembedStopped" in capsys.readouterr().err
    (path,) = (tmp_path / "state").glob(f"reembed-{COLLECTION}-*.csv")
    text = path.read_text(encoding="utf-8")
    assert "not-recorded" in text and "not-reached" in text


def test_cli_the_cap_refuses_a_long_list(cli_env, monkeypatch, capsys):
    monkeypatch.setenv(policy.REEMBED_MAX_DOCS_ENV, "2")
    assert run_cli("--doc-ids", "a,b,c") == 2
    assert "DATA_ORCHESTRATOR_REEMBED_MAX_DOCS" in capsys.readouterr().err


def test_cli_a_hybrid_collection_is_refused_before_any_connection(cli_env, monkeypatch, capsys):
    import data_orchestrator.vault as vault_mod

    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("connected"))
    assert cli.main(["reembed", "--corpus", "company", "--collection", "company-e5b-v2",
                     "--doc-ids", "x"]) == 2
    assert "plan / embed / load" in capsys.readouterr().err


def test_cli_a_missing_collection_is_refused(cli_env, capsys):
    assert cli.main(["reembed", "--corpus", CORPUS, "--collection", "nope",
                     "--doc-ids", "a"]) == 2
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("extra,flag", [
    ([], "--doc-ids"),
    (["--doc-ids", "a", "--limit", "1"], "--limit"),
    (["--doc-ids", "a", "--doctypes", "A3"], "--doctypes"),
    (["--doc-ids", "a", "--include-title"], "--include-title"),
    (["--doc-ids", "a", "--years", "2020"], "--years"),
    (["--doc-ids", "a", "--no-resume"], "--no-resume"),
    (["--doc-ids", ","], "--doc-ids"),
])
def test_cli_usage_errors(cli_env, capsys, extra, flag):
    assert run_cli(*extra) == 2
    assert flag in capsys.readouterr().err


def test_doc_ids_is_still_a_sync_metadata_flag_elsewhere(capsys):
    assert cli.main(["vault", "--doc-ids", "a"]) == 2
    assert "only apply to" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------
def test_the_ocr_mode_reaches_the_engine(tmp_path, monkeypatch):
    import data_orchestrator.core as core

    store = make_store()
    path = write_md(tmp_path / "s.md", 2)
    seed(store, [item(path, "s")])
    ledger = Ledger({"s": len(points_of(store, "s"))})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    seen = []
    real = core.ingest_item

    def spy(*a, **k):
        seen.append(k["ocr"])
        return real(*a, **k)

    monkeypatch.setattr(core, "ingest_item", spy)
    reembed(store, targets, ledger, ocr="never")
    assert seen == ["never"]


@pytest.mark.parametrize("recorded", [0, None])
def test_an_empty_reprint_of_a_row_without_count_but_with_points_stops(tmp_path, recorded):
    store = make_store()
    path = write_pdf(tmp_path / "e.pdf", [PARA * 4])
    seed(store, [item(path, "e")])
    before = {p.id: p.payload for p in points_of(store, "e")}
    assert before
    write_pdf(path, [""])
    ledger = Ledger({"e": recorded})
    targets = ready(Vault(ledger.recorded), store, ["e"], {"e": item(path, "e")})
    with pytest.raises(re_.EmptyReprintError):
        reembed(store, targets, ledger)
    assert {p.id: p.payload for p in points_of(store, "e")} == before and ledger.marks == []


def test_an_empty_document_recorded_empty_without_points_is_recorded_again(tmp_path):
    store = make_store()
    path = write_pdf(tmp_path / "e.pdf", [""])
    ledger = Ledger({"e": 0})
    targets = ready(Vault(ledger.recorded), store, ["e"], {"e": item(path, "e")})
    _stats, rows = reembed(store, targets, ledger)
    assert rows["e"].status == "empty" and ledger.marks == [("e", 0)]


def test_the_stale_delete_refuses_when_the_new_points_are_not_all_there(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 3)
    seed(store, [item(path, "s")])
    before = {p.id for p in points_of(store, "s")}
    # The engine stored another string than the one asked for (or a point is missing):
    # nothing carries keep_date, so a plain delete would empty the document.
    with pytest.raises(re_.StaleCheckError, match="0 point"):
        re_.delete_stale_points(store, COLLECTION, "s", CORPUS, NEW, expected=len(before))
    assert {p.id for p in points_of(store, "s")} == before


def test_a_fatal_ledger_error_after_the_delete_says_not_recorded(tmp_path):
    from data_orchestrator.core import FatalRunError

    class Lost(FatalRunError):
        pass

    store = make_store()
    path = write_md(tmp_path / "s.md", 3)
    seed(store, [item(path, "s")])
    ledger = Ledger({"s": len(points_of(store, "s"))})

    def lost(*a, **k):
        raise Lost("vault session lost")

    ledger.mark = lost
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    with pytest.raises(Lost) as info:
        reembed(store, targets, ledger)
    row = info.value.reembed_rows["s"]
    assert row.status == "not-recorded" and "vault session lost" in row.note


def test_cli_an_interrupted_run_still_writes_its_csv(cli_env, tmp_path, monkeypatch):
    seeded(cli_env, tmp_path, ["a", "b"])
    cli_env.ledger.mark = lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run_cli("--doc-ids", "a,b", "--write")
    (path,) = (tmp_path / "state").glob(f"reembed-{COLLECTION}-*.csv")
    assert "a," in path.read_text(encoding="utf-8")


def test_a_written_document_stopped_by_the_check_does_not_read_not_reached(tmp_path, monkeypatch):
    store = make_store()
    path = write_md(tmp_path / "s.md", 3)
    seed(store, [item(path, "s")])
    ledger = Ledger({"s": len(points_of(store, "s"))})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})

    def check_fails(*a, **k):
        raise re_.StaleCheckError("count differs")

    with pytest.raises(re_.StaleCheckError) as info:
        reembed(store, targets, ledger, delete=check_fails)
    assert info.value.reembed_rows["s"].status == "written-unchecked"


def test_a_plain_ledger_error_after_the_delete_says_not_recorded(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 3)
    seed(store, [item(path, "s")])
    ledger = Ledger({"s": len(points_of(store, "s"))}, fail_on={"s"})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    with pytest.raises(re_.ReembedStopped) as info:
        reembed(store, targets, ledger)
    row = info.value.reembed_rows["s"]
    assert row.status == "not-recorded" and "ledger write failed" in row.note


def test_an_empty_reprint_of_a_null_row_without_points_is_recorded_empty(tmp_path):
    store = make_store()
    path = write_pdf(tmp_path / "e.pdf", [""])
    ledger = Ledger({"e": None})
    targets = ready(Vault(ledger.recorded), store, ["e"], {"e": item(path, "e")})
    _stats, rows = reembed(store, targets, ledger)
    assert rows["e"].status == "empty" and ledger.marks == [("e", 0)]


# ---------------------------------------------------------------------------
# Rule 8 of the 2026-12-23 review: the file must be the version the vault knows
# ---------------------------------------------------------------------------
def test_planning_refuses_a_file_whose_hash_is_not_the_vaults(tmp_path):
    """The vault knows the re-print (its sha256), the copy on this machine is still the
    old one: embedding it would stamp the new sha256 on the old text, and reconcile
    would then say ok."""
    store = make_store()
    path = write_md(tmp_path / "s.md", 3)
    seed(store, [item(path, "s")])
    old_sha = sha(path)
    reprint = write_md(tmp_path / "reprint.md", 2)  # what the vault hashed, not synced here
    new_sha = sha(reprint)
    targets = plan(Vault({"s": 3}), store, ["s"], {"s": item(path, "s", sha256=new_sha)})
    why = targets["s"].refusal
    assert "sha256" in why and old_sha in why and new_sha in why
    assert targets["s"].file_sha256 == old_sha


def test_the_vaults_hash_is_compared_without_case_or_spaces(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 1)
    seed(store, [item(path, "s")])
    targets = plan(Vault({"s": 1}), store, ["s"],
                   {"s": item(path, "s", sha256=f" {sha(path).upper()} ")})
    assert targets["s"].refusal == ""


def test_local_sha256_names_the_file_when_the_row_has_it(tmp_path):
    """A converted file (a PDF rendered from the fetched HTML) keeps the hash of what the
    authority served in ``sha256``; ``local_sha256`` is the hash of the file read."""
    store = make_store()
    path = write_md(tmp_path / "s.md", 1)
    seed(store, [item(path, "s")])
    served = "a" * 64
    ok = plan(Vault({"s": 1}), store, ["s"],
              {"s": item(path, "s", sha256=served, local_sha256=sha(path))})
    assert ok["s"].refusal == ""
    stale = plan(Vault({"s": 1}), store, ["s"],
                 {"s": item(path, "s", sha256=sha(path), local_sha256="b" * 64)})
    assert "local_sha256" in stale["s"].refusal and "b" * 64 in stale["s"].refusal


def test_a_converted_file_without_local_sha256_is_refused(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 1)
    seed(store, [item(path, "s")])
    targets = plan(Vault({"s": 1}), store, ["s"], {"s": item(path, "s", sha256="a" * 64)})
    assert "local_sha256" in targets["s"].refusal  # the refusal says what would let it through


def test_a_row_without_any_hash_is_not_compared_and_its_file_hash_is_kept(tmp_path):
    """No hash in the vault: nothing false can be stamped (the points carry none, and
    reconcile reports no-sha256 for them); the file's hash still reaches the CSV."""
    store = make_store()
    path = write_md(tmp_path / "s.md", 1)
    seed(store, [item(path, "s")])
    bare = SourceItem(doc_id="s", path=path, payload={"corpus": CORPUS, "source_code": "bis"})
    targets = plan(Vault({"s": 1}), store, ["s"], {"s": bare})
    assert targets["s"].refusal == "" and targets["s"].file_sha256 == sha(path)


def test_a_file_changed_after_planning_stops_the_run_before_it_is_written(tmp_path):
    store = make_store()
    paths = {d: write_md(tmp_path / f"{d}.md", 2) for d in "abc"}
    seed(store, [item(p, d) for d, p in paths.items()])
    before = {d: {p.id: p.payload for p in points_of(store, d)} for d in "bc"}
    ledger = Ledger({d: 2 for d in "abc"})
    targets = ready(Vault(ledger.recorded), store, list("abc"),
                    {d: item(p, d) for d, p in paths.items()})
    write_md(paths["b"], 1)  # replaced on disk between the plan and its write
    with pytest.raises(re_.FileChangedError, match="'b'") as info:
        reembed(store, targets, ledger)
    rows = info.value.reembed_rows
    assert [rows[d].status for d in "abc"] == ["reembedded", "stopped-file-changed", "not-reached"]
    assert sha(paths["b"]) in rows["b"].note
    assert {d: {p.id: p.payload for p in points_of(store, d)} for d in "bc"} == before
    assert [d for d, _ in ledger.marks] == ["a"]


def test_cli_a_copy_older_than_the_vault_is_refused_and_reconcile_keeps_seeing_it(
        cli_env, tmp_path, capsys):
    """The review's scenario end to end: before the fix, reembed --write exited 0 and
    stamped the vault's new sha256 on the old text."""
    paths = seeded(cli_env, tmp_path, ["a", "b"])
    file_sha = sha(paths["a"])
    cli_env.items["a"] = item(paths["a"], "a", sha256="c" * 64)  # the vault's re-print
    before = {p.id: p.payload for p in points_of(cli_env.store)}
    out_csv = tmp_path / "r.csv"
    assert run_cli("--doc-ids", "a,b", "--write", "--csv", str(out_csv)) == 2
    err = capsys.readouterr().err
    assert "a: " in err and "c" * 64 in err and file_sha in err
    assert {p.id: p.payload for p in points_of(cli_env.store)} == before
    assert cli_env.ledger.marks == []
    assert {p.payload["sha256"] for p in points_of(cli_env.store, "a")} == {file_sha}
    text = out_csv.read_text(encoding="utf-8")
    assert "refused" in text and file_sha in text


def test_cli_the_dry_run_writes_each_files_hash(cli_env, tmp_path):
    paths = seeded(cli_env, tmp_path, ["a"])
    out_csv = tmp_path / "r.csv"
    assert run_cli("--doc-ids", "a", "--csv", str(out_csv)) == 0
    assert sha(paths["a"]) in out_csv.read_text(encoding="utf-8")


# Review of the rule (2026-12-26)
def test_a_file_changed_while_it_is_written_keeps_its_old_points_and_is_not_recorded(
        tmp_path, monkeypatch):
    """The window between the last hash and the engine's read: the file is replaced
    during the write. The points may hold other text under the vault's hash, so no
    old point is deleted and the document is not recorded."""
    import data_orchestrator.core as core

    store = make_store()
    path = write_md(tmp_path / "s.md", 3)
    seed(store, [item(path, "s")])
    old = {p.id: p.payload for p in points_of(store, "s")}
    ledger = Ledger({"s": len(old)})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    real = core.ingest_item

    def swap_then_read(*a, **k):
        write_md(path, 1)
        return real(*a, **k)

    monkeypatch.setattr(core, "ingest_item", swap_then_read)
    with pytest.raises(re_.FileChangedError) as info:
        reembed(store, targets, ledger)
    row = info.value.reembed_rows["s"]
    assert row.status == "written-unchecked" and row.file_sha256 == sha(path)
    assert "no old point deleted" in row.note and ledger.marks == []
    # Same ids are overwritten by the upsert; no point of the document is deleted.
    assert set(old) <= {p.id for p in points_of(store, "s")}


def test_the_guard_cannot_slip_a_new_file_past_the_check(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 3)
    seed(store, [item(path, "s")])
    ledger = Ledger({"s": len(points_of(store, "s"))})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    old = {p.id for p in points_of(store, "s")}
    with pytest.raises(re_.FileChangedError) as info:
        reembed(store, targets, ledger, guard=lambda: write_md(path, 1))
    assert info.value.reembed_rows["s"].status == "written-unchecked"
    assert ledger.marks == [] and old <= {p.id for p in points_of(store, "s")}


def test_a_row_without_hash_whose_file_changes_after_planning_stops(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 2)
    seed(store, [item(path, "s")])
    before = {p.id: p.payload for p in points_of(store, "s")}
    bare = SourceItem(doc_id="s", path=path, payload={"corpus": CORPUS, "source_code": "bis"})
    ledger = Ledger({"s": len(before)})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": bare})
    planned = targets[0].file_sha256
    write_md(path, 1)
    with pytest.raises(re_.FileChangedError) as info:
        reembed(store, targets, ledger)
    row = info.value.reembed_rows["s"]
    assert row.status == "stopped-file-changed" and planned in row.note
    assert {p.id: p.payload for p in points_of(store, "s")} == before
    assert info.value.ingest_stats.docs_ingested == 0


def test_a_file_unreadable_at_write_time_stops_the_run(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 2)
    seed(store, [item(path, "s")])
    ledger = Ledger({"s": len(points_of(store, "s"))})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    path.unlink()
    with pytest.raises(re_.FileChangedError) as info:
        reembed(store, targets, ledger)
    row = info.value.reembed_rows["s"]
    assert row.status == "stopped-file-changed" and "unreadable" in row.note
    assert row.file_sha256 is None


def test_a_file_unreadable_at_planning_is_refused(tmp_path, monkeypatch):
    store = make_store()
    path = write_md(tmp_path / "s.md", 1)
    seed(store, [item(path, "s")])

    def denied(p):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(re_, "file_sha256", denied)
    targets = plan(Vault({"s": 1}), store, ["s"], {"s": item(path, "s")})
    assert "unreadable" in targets["s"].refusal


def test_a_blank_local_sha256_falls_back_to_sha256(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 1)
    seed(store, [item(path, "s")])
    ok = plan(Vault({"s": 1}), store, ["s"], {"s": item(path, "s", local_sha256="  ")})
    assert ok["s"].refusal == ""


def test_with_local_sha256_the_points_still_carry_the_vaults_sha256(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 2)
    seed(store, [item(path, "s")])
    served = "a" * 64
    ledger = Ledger({"s": len(points_of(store, "s"))})
    targets = ready(Vault(ledger.recorded), store, ["s"],
                    {"s": item(path, "s", sha256=served, local_sha256=sha(path))})
    reembed(store, targets, ledger)
    assert {p.payload["sha256"] for p in points_of(store, "s")} == {served}


def _vault_row(path, root, **extra):
    return {"doc_id": "s", "corpus": CORPUS, "source_code": "bis", "doc_type": "C1",
            "sha256": "a" * 64, "local_path": str(Path(path).relative_to(root)),
            "extra": extra or None}


def test_local_sha256_from_a_vault_row_survives_the_drop_list(tmp_path, monkeypatch):
    """The check reads ``local_sha256`` from the row, not from the payload the
    drop-list may have cut."""
    from data_orchestrator import payload as payload_mod

    monkeypatch.setenv("CB_CORPUS_ROOT", str(tmp_path))
    monkeypatch.setenv(payload_mod.DROP_EXTRA_KEYS_ENV, "local_sha256")
    path = write_md(tmp_path / "s.md", 1)
    it = vault_source.row_to_item(_vault_row(path, tmp_path, local_sha256=sha(path)), CORPUS)
    assert "local_sha256" not in it.payload and it.local_sha256 == sha(path)
    store = make_store()
    seed(store, [item(path, "s")])
    assert plan(Vault({"s": 1}), store, ["s"], {"s": it})["s"].refusal == ""
    monkeypatch.delenv(payload_mod.DROP_EXTRA_KEYS_ENV)
    stale = vault_source.row_to_item(_vault_row(path, tmp_path, local_sha256="b" * 64), CORPUS)
    assert "local_sha256" in plan(Vault({"s": 1}), store, ["s"], {"s": stale})["s"].refusal


def test_a_row_with_local_sha256_and_no_sha256_is_checked_and_stamps_nothing(tmp_path):
    store = make_store()
    path = write_md(tmp_path / "s.md", 2)
    seed(store, [item(path, "s")])
    bare = SourceItem(doc_id="s", path=path, payload={"corpus": CORPUS, "source_code": "bis"},
                      local_sha256="b" * 64)
    assert "local_sha256" in plan(Vault({"s": 1}), store, ["s"], {"s": bare})["s"].refusal
    good = SourceItem(doc_id="s", path=path, payload={"corpus": CORPUS, "source_code": "bis"},
                      local_sha256=sha(path))
    ledger = Ledger({"s": len(points_of(store, "s"))})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": good})
    reembed(store, targets, ledger)
    assert all("sha256" not in p.payload for p in points_of(store, "s"))


def test_cli_a_file_changed_after_planning_exits_1_with_its_csv_and_report(
        cli_env, tmp_path, monkeypatch, capsys):
    paths = seeded(cli_env, tmp_path, ["a", "b", "c"])
    real = re_.plan_targets

    def plan_then_change(*a, **k):
        targets = real(*a, **k)
        write_md(paths["b"], 1)
        return targets

    monkeypatch.setattr(re_, "plan_targets", plan_then_change)
    assert run_cli("--doc-ids", "a,b,c", "--write") == 1
    assert "FileChangedError" in capsys.readouterr().err
    (rep,) = [c[1] for c in cli_env.calls if isinstance(c, tuple) and c[0] == "report"]
    assert rep["outcome"] == "failed" and "FileChangedError" in rep["fatal"]
    assert rep["totals"]["docs_new"] == 1
    (path,) = (tmp_path / "state").glob(f"reembed-{COLLECTION}-*.csv")
    statuses = [line.split(",")[5] for line in path.read_text(encoding="utf-8").splitlines()[1:]]
    assert statuses == ["reembedded", "stopped-file-changed", "not-reached"]


def test_a_file_swapped_for_one_without_text_during_the_write_reads_as_a_change(
        tmp_path, monkeypatch):
    import data_orchestrator.core as core

    store = make_store()
    path = write_pdf(tmp_path / "e.pdf", [PARA * 4])
    seed(store, [item(path, "e")])
    before = {p.id: p.payload for p in points_of(store, "e")}
    ledger = Ledger({"e": len(before)})
    targets = ready(Vault(ledger.recorded), store, ["e"], {"e": item(path, "e")})
    real = core.ingest_item

    def swap_then_read(*a, **k):
        write_pdf(path, [""])
        return real(*a, **k)

    monkeypatch.setattr(core, "ingest_item", swap_then_read)
    with pytest.raises(re_.FileChangedError) as info:
        reembed(store, targets, ledger)
    row = info.value.reembed_rows["e"]
    assert row.status == "stopped-file-changed" and row.file_sha256 == sha(path)
    assert {p.id: p.payload for p in points_of(store, "e")} == before and ledger.marks == []


def test_a_rerun_after_a_change_during_the_write_repairs_the_document(tmp_path, monkeypatch):
    """The file grew during the write (more chunks); once it is back to the vault's
    version, the same list again leaves only the vault's version, recorded."""
    import data_orchestrator.core as core

    store = make_store()
    path = write_md(tmp_path / "s.md", 1)
    seed(store, [item(path, "s")])
    vault_text = path.read_bytes()
    ledger = Ledger({"s": len(points_of(store, "s"))})
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    real = core.ingest_item

    def grow_then_read(*a, **k):
        write_md(path, 6)
        return real(*a, **k)

    monkeypatch.setattr(core, "ingest_item", grow_then_read)
    with pytest.raises(re_.FileChangedError):
        reembed(store, targets, ledger)
    monkeypatch.setattr(core, "ingest_item", real)
    path.write_bytes(vault_text)
    targets = ready(Vault(ledger.recorded), store, ["s"], {"s": item(path, "s")})
    rerun = "2026-12-24T09:00:00+00:00"  # every CLI run has its own date
    _stats, rows = re_.run_reembed(targets, inner_ledger=ledger, store=store,
                                   collection=COLLECTION, corpus=CORPUS, ingestion_date=rerun,
                                   embedder=FakeEmbedder())
    pts = points_of(store, "s")
    assert rows["s"].status == "reembedded" and ledger.marks == [("s", len(pts))]
    assert {p.payload["ingestion_date"] for p in pts} == {rerun}


@pytest.mark.parametrize("value,refused", [("  ", False), ("", False), (123, True)])
def test_odd_local_sha256_values_read_from_a_vault_row(tmp_path, monkeypatch, value, refused):
    monkeypatch.setenv("CB_CORPUS_ROOT", str(tmp_path))
    path = write_md(tmp_path / "s.md", 1)
    row = _vault_row(path, tmp_path, local_sha256=value)
    row["sha256"] = sha(path)
    it = vault_source.row_to_item(row, CORPUS)
    store = make_store()
    seed(store, [item(path, "s")])
    why = plan(Vault({"s": 1}), store, ["s"], {"s": it})["s"].refusal
    assert bool(why) is refused
