"""The CLI of the company stages: ``plan``, ``embed``, ``load`` and ``vault --corpus company
--pipeline`` (argument plumbing, reports; fake vault, local Qdrant, fake encoders)."""
from __future__ import annotations

import json

import pytest
from rag_engine.embedding import FakeEmbedder, ModelSpec
from rag_engine.spool import read_spool
from rag_engine.store import QdrantStore

from data_orchestrator import cli, core, stages
from data_orchestrator.sources.vault import _SELECT_COLUMNS
from data_orchestrator.vault import COLLECTION_LOCK_CLASS, INGESTION_LOCK_CLASS

from .test_cli_args import _DispatchConn
from .test_stages import (PARTS, FakeSparse, FakeTokenizer, FormulaSparse, _filing,
                          _markdown_sha256, _row)

pytestmark = pytest.mark.filterwarnings(
    "ignore:Payload indexes have no effect in the local Qdrant:UserWarning")

MODEL = "intfloat/multilingual-e5-base"
SPEC = ModelSpec(name=MODEL, dim=8, passage_prefix="passage: ", query_prefix="query: ")


@pytest.fixture()
def env(monkeypatch, tmp_path):
    """A company corpus root with two filings, a state dir, the model settings, a fake vault
    (``conn``, ``reports``), a local Qdrant and fake encoders in place of the real ones."""
    import data_orchestrator.vault as vault_mod

    root = tmp_path / "corpus"
    root.mkdir()
    _filing(root, "d1", PARTS)
    _filing(root, "d2", PARTS[:3])
    monkeypatch.setenv("COMPANY_CORPUS_ROOT", str(root))
    monkeypatch.setenv("DATA_ORCHESTRATOR_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("DATA_ORCHESTRATOR_EMBEDDING_MODEL", MODEL)
    monkeypatch.setenv("DATA_ORCHESTRATOR_EMBEDDING_DIM", "8")
    rows = [tuple(r[c] for c in _SELECT_COLUMNS)
            for r in (_row(d, sha256=_markdown_sha256(root, d)) for d in ("d1", "d2"))]
    conn = _DispatchConn([], selection_rows=rows, selection_columns=_SELECT_COLUMNS)
    monkeypatch.setattr(vault_mod, "connect", lambda: conn)
    reports: list[dict] = []
    monkeypatch.setattr(vault_mod, "insert_run_report", lambda _c, rep: reports.append(rep))
    store = QdrantStore.local(tmp_path / "qdrant")
    monkeypatch.setattr(core, "build_store", lambda settings: store)
    built = []

    def tools(settings):
        built.append(settings)
        embedder = FakeEmbedder(SPEC)
        embedder.model_revision = e.revision   # what make_embedder requests for MODEL
        return embedder, FormulaSparse(), FakeTokenizer()

    monkeypatch.setattr(cli, "_embed_tools", tools)
    # The load host records its own settings' sparse parameters: the fake encoder's.
    monkeypatch.setattr(stages, "sparse_parameters", lambda settings: FakeSparse().parameters)

    class Env:
        pass

    e = Env()
    e.revision = stages.dense_model_revision(MODEL)
    e.root, e.conn, e.reports, e.store, e.tmp, e.built = root, conn, reports, store, tmp_path, built
    e.work = tmp_path / "work.jsonl"
    e.spool = tmp_path / "spool"
    return e


def _runs_jsonl(env):
    path = env.tmp / "state" / "runs.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _points(store, collection="company-e5b-v2"):
    points, _ = store.client.scroll(collection, limit=1000, with_payload=True)
    return points


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------
def test_plan_writes_the_work_list_and_a_report(env, capsys):
    rc = cli.main(["plan", "--corpus", "company", "--doctypes", "A1", "--years", "2016-2025",
                   "--out", str(env.work)])
    assert rc == 0, capsys.readouterr().err
    work = stages.read_work(env.work)
    assert [w.doc_id for w in work] == ["d1", "d2"]
    params = env.conn.selection_params
    assert (params["year_min"], params["year_max"]) == (2016, 2025)
    assert params["doctypes"] == ["A1"] and params["collection"] == "company-e5b-v2"
    (rep,) = env.reports
    assert rep["command"] == "plan" and rep["corpus"] == "company" and rep["outcome"] == "ok"
    assert rep["totals"]["docs_new"] == 2


def test_plan_defaults_to_the_company_corpus_and_its_section_doc_types(env):
    assert cli.main(["plan", "--out", str(env.work)]) == 0
    assert env.conn.selection_params["doctypes"] == ["A1"]
    assert env.conn.selection_params["corpus"] == "company"


def test_plan_names_and_counts_the_rows_it_refuses(env, capsys):
    bad = _row("d3")
    bad["extra"] = {k: v for k, v in bad["extra"].items() if k != "sections_path"}
    env.conn.selection_rows.append(tuple(bad[c] for c in _SELECT_COLUMNS))
    rc = cli.main(["plan", "--out", str(env.work)])
    err = capsys.readouterr().err
    rep = env.reports[0]
    # A refused row is a failure for the outcome (like a refused local_path): 1 of 3 > 10 %.
    assert rc == 3 and rep["outcome"] == "degraded"
    assert rep["totals"]["docs_failed"] == 0 and rep["totals"]["docs_new"] == 2
    assert [w.doc_id for w in stages.read_work(env.work)] == ["d1", "d2"]
    assert rep["docs_refused_plan"] == 1 and rep["refused_plan_doc_ids"] == ["d3"]
    assert "d3" in err and "sections_path" in err


@pytest.mark.parametrize("argv,message", [
    (["plan"], "--out"),
    (["plan", "--out", "w.jsonl", "--corpus", "central-bank"], "hybrid"),
    (["plan", "--out", "w.jsonl", "--doctypes", "A1,C1"], "C1"),
    (["plan", "--out", "w.jsonl", "--years", "2025-2016"], "--years"),
    (["plan", "--out", "w.jsonl", "--years", "20x6"], "--years"),
    (["plan", "--out", "w.jsonl", "--years", "2016-2025", "--year-min", "2010"], "--years"),
    (["plan", "--out", "w.jsonl", "--no-vault"], "--no-vault"),
    (["plan", "--out", "w.jsonl", "--count-only"], "--count-only"),
    (["embed", "--spool", "s"], "--work"),
    (["embed", "--work", "w.jsonl"], "--spool"),
    (["load", "--work", "w.jsonl"], "--spool"),
    (["load", "--work", "w.jsonl", "--spool", "s", "--no-resume"], "--no-resume"),
    (["vault", "--out", "w.jsonl"], "--out"),
    (["vault", "--spool", "s"], "--spool"),
    (["cb_corpus", "--keep-spool"], "--keep-spool"),
    (["vault", "--corpus", "central-bank", "--pipeline"], "hybrid"),
    (["embed", "--work", "w.jsonl", "--spool", "s", "--pipeline"], "--pipeline"),
    (["embed", "--work", "w.jsonl", "--spool", "s", "--limit", "3"], "--limit"),
    (["load", "--work", "w.jsonl", "--spool", "s", "--doctypes", "A1"], "--doctypes"),
    (["load", "--work", "w.jsonl", "--spool", "s", "--year-min", "2016"], "--year-min"),
    (["embed", "--work", "w.jsonl", "--spool", "s", "--collection", "c"], "--collection"),
    (["plan", "--out", "w.jsonl", "--source-codes", "sec"], "--source-codes"),
    (["plan", "--out", "w.jsonl", "--languages", "en"], "--languages"),
    (["plan", "--out", "w.jsonl", "--root", "r"], "--root"),
    (["vault", "--corpus", "company", "--pipeline", "--root", "r"], "--root"),
])
def test_stage_usage_errors_exit_2_before_any_work(monkeypatch, capsys, argv, message):
    import data_orchestrator.vault as vault_mod

    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("connected"))
    monkeypatch.setattr(cli, "_embed_tools", lambda s: pytest.fail("tools built"))
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:") and message in err


@pytest.mark.parametrize("argv", [["plan", "--out", "w.jsonl"],
                                  ["embed", "--work", "w.jsonl", "--spool", "s"],
                                  ["load", "--work", "w.jsonl", "--spool", "s"],
                                  ["vault", "--corpus", "company", "--pipeline"]],
                         ids=" ".join)
@pytest.mark.parametrize("key,value", [
    ("DATA_ORCHESTRATOR_COVERAGE_MAX_MISSING_LINES", "-1"),
    ("DATA_ORCHESTRATOR_COVERAGE_CHECK_DIGIT_LINES", "perhaps"),
    ("DATA_ORCHESTRATOR_KEEP_SPOOL", "keep"),
])
def test_a_bad_stage_setting_fails_before_any_work(monkeypatch, capsys, argv, key, value):
    import data_orchestrator.vault as vault_mod

    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("connected"))
    monkeypatch.setenv(key, value)
    assert cli.main(argv) == 2
    assert key in capsys.readouterr().err


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------
def _plan(env):
    assert cli.main(["plan", "--out", str(env.work)]) == 0
    env.reports.clear()


def test_embed_fills_the_spool_without_the_vault(env, monkeypatch, capsys):
    import data_orchestrator.vault as vault_mod

    _plan(env)
    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("embed connected to the vault"))
    monkeypatch.setattr(core, "build_store", lambda s: pytest.fail("embed built a store"))
    rc = cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)])
    assert rc == 0, capsys.readouterr().err
    assert sorted(p.name for p in env.spool.iterdir()) == ["d1.npz", "d2.npz"]
    (rep,) = _runs_jsonl(env)                       # no vault: the state dir's runs.jsonl
    assert rep["command"] == "embed" and rep["totals"]["docs_new"] == 2
    assert rep["totals"]["docs_refused_coverage"] == 0
    assert env.reports == []


def test_embed_reports_the_measured_bm25_term_count(env, capsys):
    _plan(env)
    assert cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)]) == 0
    out = capsys.readouterr().out
    (rep,) = _runs_jsonl(env)
    measure = rep["bm25_terms"]
    assert measure["chunks"] == rep["totals"]["chunks_written"] > 0
    assert measure["mean"] > 0 and measure["median"] > 0
    assert measure["avg_len"] == FakeSparse().parameters["avg_len"]
    assert "BM25 terms per chunk" in out and "RAG_ENGINE_SPARSE_AVG_LEN" in out


def test_embed_reads_the_corpus_root_from_root(env, monkeypatch, tmp_path):
    _plan(env)
    monkeypatch.delenv("COMPANY_CORPUS_ROOT")
    assert cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool),
                     "--root", str(env.root)]) == 0
    assert len(list(env.spool.iterdir())) == 2


def test_embed_reports_coverage_refusals_apart_and_by_name(env, monkeypatch, capsys):
    _plan(env)
    monkeypatch.setattr(stages, "production_chunking",
                        lambda: __import__("rag_engine.chunking", fromlist=["x"]).ChunkingOptions.v2())
    rc = cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)])
    err = capsys.readouterr().err
    (rep,) = _runs_jsonl(env)
    assert rep["totals"]["docs_refused_coverage"] == 2 and rep["totals"]["docs_failed"] == 0
    assert rep["refused_coverage_doc_ids"] == ["d1", "d2"]
    assert rep["outcome"] == "degraded" and rc == 3   # no filing embedded
    assert "coverage" in err and "d1" in err


def test_embed_writes_every_coverage_refusal_beside_the_spools(env, monkeypatch, capsys):
    _plan(env)
    monkeypatch.setenv("DATA_ORCHESTRATOR_REPORT_DOC_IDS", "1")
    monkeypatch.setattr(stages, "production_chunking",
                        lambda: __import__("rag_engine.chunking", fromlist=["x"]).ChunkingOptions.v2())
    rc = cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)])
    err = capsys.readouterr().err
    (rep,) = _runs_jsonl(env)
    assert rep["refused_coverage_doc_ids"] == ["d1"] and rc == 3   # cap, outcome unchanged
    path = env.spool / stages.COVERAGE_REFUSALS_FILE
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["doc_id"] for line in lines] == ["d1", "d2"]
    assert all(line["missing_lines"] for line in lines)
    assert str(path) in err


def test_embed_reports_the_stale_spools_it_removed(env, monkeypatch, capsys):
    _plan(env)
    assert cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)]) == 0
    monkeypatch.setattr(stages, "production_chunking",
                        lambda: __import__("rag_engine.chunking", fromlist=["x"]).ChunkingOptions.v2())
    capsys.readouterr()
    rc = cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)])
    captured = capsys.readouterr()
    first, second = _runs_jsonl(env)
    assert first["totals"]["spools_removed"] == 0
    assert second["totals"]["spools_removed"] == 2 and rc == 3     # outcome unchanged
    assert "spools removed   : 2" in captured.out
    assert "2 spool(s) removed" in captured.err
    assert not any(p.suffix == ".npz" for p in env.spool.iterdir())


def test_embed_names_a_refusal_it_could_not_write(env, monkeypatch, capsys):
    _plan(env)
    monkeypatch.setattr(stages, "production_chunking",
                        lambda: __import__("rag_engine.chunking", fromlist=["x"]).ChunkingOptions.v2())
    (env.spool / stages.COVERAGE_REFUSALS_FILE).mkdir(parents=True)
    rc = cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)])
    err = capsys.readouterr().err
    (rep,) = _runs_jsonl(env)
    assert rc == 3 and rep["outcome"] == "degraded"           # as without the write failure
    assert rep["totals"]["docs_refused_coverage"] == 2 and rep["totals"]["docs_failed"] == 0
    assert "could not be written" in err and "d1" in err


def test_a_fatal_embed_reports_the_statistics_so_far(env, monkeypatch, capsys):
    _plan(env)

    def progress(command, every):
        def on_progress(stats, item, status):
            if item.doc_id == "d2":
                raise RuntimeError("disk gone")
        return on_progress

    monkeypatch.setattr(cli, "_stage_progress", progress)
    rc = cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)])
    assert rc == 1 and "disk gone" in capsys.readouterr().err
    (rep,) = _runs_jsonl(env)
    assert rep["outcome"] == "failed"
    assert (rep["totals"]["docs_seen"], rep["totals"]["docs_new"]) == (2, 2)


@pytest.mark.parametrize("revision", [None, "main"])
def test_embed_refuses_a_dense_model_without_a_pinned_commit(env, capsys, revision):
    """A branch name or no revision must not define a collection: exit 2 before any filing,
    no spool, no report."""
    _plan(env)
    env.revision = revision
    rc = cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)])
    err = capsys.readouterr().err
    assert rc == 2 and "40-hex commit" in err and repr(revision) in err
    assert not env.spool.exists() or not any(env.spool.iterdir())
    assert not (env.tmp / "state" / "runs.jsonl").exists()


def test_the_pipeline_refuses_a_dense_model_the_engine_does_not_pin(env, monkeypatch, capsys):
    import data_orchestrator.vault as vault_mod

    monkeypatch.setenv("DATA_ORCHESTRATOR_EMBEDDING_MODEL", "some/other-model")
    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("connected"))
    rc = cli.main(["vault", "--corpus", "company", "--pipeline"])
    err = capsys.readouterr().err
    assert rc == 2 and "some/other-model" in err and "40-hex commit" in err
    assert env.built == []


def test_embed_refuses_a_work_list_of_another_corpus(env, capsys):
    _plan(env)
    rc = cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool),
                   "--corpus", "central-bank"])
    assert rc == 2


def test_embed_refuses_a_bad_work_file(env, capsys):
    env.work.write_text("not json\n", encoding="utf-8")
    assert cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)]) == 2
    assert "line 1" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------
def _embed(env):
    assert cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)]) == 0


def test_load_upserts_records_and_deletes_the_spools(env, capsys):
    _plan(env)
    _embed(env)
    rc = cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)])
    assert rc == 0, capsys.readouterr().err
    assert list(env.spool.iterdir()) == []
    assert {p.payload["doc_id"] for p in _points(env.store)} == {"d1", "d2"}
    # VaultLedger.mark: (doc_id, collection, corpus, source_code, model, version, chunks)
    marked = env.conn.ingestions
    assert [m[0] for m in marked] == ["d1", "d2"]
    assert marked[0][1:5] == ("company-e5b-v2", "company", "sec", MODEL)
    assert marked[0][5] == stages.embedding_version(stages.recorded_identity(env.store,
                                                                              "company-e5b-v2"))
    (rep,) = env.reports
    assert rep["command"] == "load" and rep["totals"]["docs_new"] == 2
    assert any("pg_try_advisory_lock_shared" in sql for sql, _ in env.conn.executed)
    assert [p for sql, p in env.conn.executed
            if "pg_try_advisory_lock(" in sql] == [(INGESTION_LOCK_CLASS, "company-e5b-v2")]


@pytest.mark.parametrize("command", ["load", "pipeline", "sync-metadata", "sync-metadata write"])
def test_every_command_that_creates_takes_the_placement_setting(env, monkeypatch, command):
    """DATA_ORCHESTRATOR_QDRANT_PLACEMENT reaches the store whatever creates the collection or
    its indexes."""
    from rag_engine.store import COMPANY_INDEXES

    from data_orchestrator import sync_metadata as sm

    _plan(env)
    _embed(env)
    monkeypatch.setenv("DATA_ORCHESTRATOR_QDRANT_PLACEMENT", "ram")
    layouts = []
    for name in ("ensure_collection", "ensure_payload_indexes"):
        real = getattr(env.store, name)
        monkeypatch.setattr(env.store, name, lambda *a, _real=real, **k: (
            layouts.append(k.get("layout")), _real(*a, **k))[1])
    if command == "load":
        assert cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)]) == 0
    elif command == "pipeline":
        assert cli.main(["vault", "--corpus", "company", "--pipeline"]) == 0
    elif command == "sync-metadata":
        env.store.ensure_collection("company-e5b-v2", 8, layout=sm.index_layout())
        assert cli.main(["sync-metadata", "--corpus", "company", "--create-indexes"]) == 0
    else:
        env.store.ensure_collection("company-e5b-v2", 8, layout=sm.index_layout())
        monkeypatch.setattr(sm, "ledger_rows", lambda *a, **k: [])
        sm.run_sync(None, env.store, collection="company-e5b-v2", corpus="company",
                    csv_path=env.tmp / "sync.csv", write=True, indexes=COMPANY_INDEXES)
    assert len(layouts) >= 2
    assert all(layout.quantization_always_ram and not layout.hnsw_on_disk
               and not layout.payload_indexes_on_disk for layout in layouts)


def test_load_without_the_spool_directory_is_a_usage_error(env, monkeypatch, capsys):
    """A mistyped --spool would otherwise count every filing as having no spool, exit 0."""
    import data_orchestrator.vault as vault_mod

    _plan(env)
    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("connected"))
    rc = cli.main(["load", "--work", str(env.work), "--spool", str(env.tmp / "sppol")])
    assert rc == 2 and "sppol" in capsys.readouterr().err


def test_load_refuses_a_work_list_planned_for_another_collection(env, monkeypatch, capsys):
    """The README pilot with --collection forgotten on load: the filings are in the default
    collection already, so each would be skipped and its spool deleted, unread, exit 0."""
    import data_orchestrator.vault as vault_mod

    pilot = "company-e5b-v2-pilot"
    assert cli.main(["plan", "--collection", pilot, "--out", str(env.work)]) == 0
    _embed(env)
    connect = vault_mod.connect
    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("connected"))
    capsys.readouterr()
    rc = cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)])
    err = capsys.readouterr().err
    assert rc == 2 and pilot in err and "'company-e5b-v2'" in err and "--collection" in err
    assert len(list(env.spool.iterdir())) == 2
    monkeypatch.setattr(vault_mod, "connect", connect)
    assert cli.main(["load", "--work", str(env.work), "--spool", str(env.spool),
                     "--collection", pilot]) == 0
    assert {p.payload["doc_id"] for p in _points(env.store, pilot)} == {"d1", "d2"}


def test_load_takes_a_work_list_that_names_no_collection_and_says_so(env, capsys):
    """A work list written before plan recorded the collection still loads."""
    _plan(env)
    lines = [json.loads(line) for line in env.work.read_text(encoding="utf-8").splitlines()]
    assert [line.pop("collection") for line in lines] == ["company-e5b-v2"] * 2
    env.work.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    _embed(env)
    capsys.readouterr()
    assert cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)]) == 0
    err = capsys.readouterr().err
    assert "does not name the collection it was planned for" in err and "company-e5b-v2" in err
    assert {p.payload["doc_id"] for p in _points(env.store)} == {"d1", "d2"}


def _another_qdrant(env, monkeypatch):
    """The ledger holds the two filings; the store of the run is another, empty Qdrant."""
    env.conn.recorded, env.conn.recorded_in = 2, "company-e5b-v2"
    other = QdrantStore.local(env.tmp / "other-qdrant")
    monkeypatch.setattr(core, "build_store", lambda settings: other)
    return other


def test_load_into_a_qdrant_without_the_recorded_points_stops(env, monkeypatch, capsys):
    """The filings of the ledger would be skipped and their spools deleted, the others written
    into the wrong Qdrant and recorded as done."""
    _plan(env)
    _embed(env)
    other = _another_qdrant(env, monkeypatch)
    rc = cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)])
    assert rc == 1 and "MissingPointsError" in capsys.readouterr().err
    assert other.client.get_collections().collections == []
    assert env.conn.ingestions == [] and len(list(env.spool.iterdir())) == 2
    assert [(r["command"], r["outcome"]) for r in env.reports] == [("load", "failed")]


def test_the_pipeline_into_a_qdrant_without_the_recorded_points_stops(env, monkeypatch, capsys):
    other = _another_qdrant(env, monkeypatch)
    assert cli.main(["vault", "--corpus", "company", "--pipeline"]) == 1
    assert "MissingPointsError" in capsys.readouterr().err
    assert env.built == []                                      # before the model is loaded
    assert other.client.get_collections().collections == [] and env.conn.ingestions == []


def test_a_second_load_finds_the_points_of_the_first(env):
    _plan(env)
    _embed(env)
    first = env.tmp / "first.jsonl"
    stages.write_work(first, stages.read_work(env.work)[:1])
    assert cli.main(["load", "--work", str(first), "--spool", str(env.spool)]) == 0
    env.conn.recorded, env.conn.recorded_in = 1, "company-e5b-v2"
    assert cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)]) == 0
    assert {p.payload["doc_id"] for p in _points(env.store)} == {"d1", "d2"}


def test_load_reports_a_spool_it_could_not_delete(env, monkeypatch, capsys):
    from pathlib import Path

    _plan(env)
    _embed(env)
    real = Path.unlink

    def unlink(self, *a, **k):
        if self.name == "d1.npz":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", unlink)
    rc = cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)])
    err = capsys.readouterr().err
    assert rc == 0 and "d1" in err and "not deleted" in err
    (rep,) = env.reports
    assert rep["totals"]["spools_not_removed"] == 1
    assert rep["spools_not_removed_doc_ids"] == ["d1"]


def test_load_keep_spool_flag(env):
    _plan(env)
    _embed(env)
    assert cli.main(["load", "--work", str(env.work), "--spool", str(env.spool),
                     "--keep-spool"]) == 0
    assert len(list(env.spool.iterdir())) == 2


def test_load_keep_spool_setting(env, monkeypatch):
    _plan(env)
    _embed(env)
    monkeypatch.setenv("DATA_ORCHESTRATOR_KEEP_SPOOL", "true")
    assert cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)]) == 0
    assert len(list(env.spool.iterdir())) == 2


def test_a_load_failure_is_counted_and_the_spool_kept(env, capsys):
    _plan(env)
    _embed(env)
    bad = env.spool / "d1.npz"
    bad.write_bytes(bad.read_bytes()[:64])
    rc = cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)])
    err = capsys.readouterr().err
    assert rc == 3                                       # 1 failed of 2: above 10 %
    assert bad.exists() and "d1" in err and "unreadable" in err
    assert [m[0] for m in env.conn.ingestions] == ["d2"]
    rep = env.reports[0]
    assert rep["totals"]["docs_failed"] == 1 and rep["failed_doc_ids"] == ["d1"]


def test_a_collection_of_other_settings_refuses_every_spool_by_name(env, capsys):
    from qdrant_client import models
    from rag_engine.store import CollectionLayout

    _plan(env)
    _embed(env)
    env.store.ensure_collection("company-e5b-v2", 8, layout=CollectionLayout())
    stages.record_identity(env.store, "company-e5b-v2", stages.CollectionIdentity(
        model=MODEL, model_revision="b" * 40, chunking="v2", sparse_parameters=None))
    env.store.client.upsert("company-e5b-v2", [models.PointStruct(   # not empty: fixed
        id=1, vector={"dense": [0.1] * 8, "bm25": models.SparseVector(indices=[1], values=[1.0])},
        payload={"doc_id": "other"})])
    rc = cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)])
    err = capsys.readouterr().err
    assert rc == 3 and "identity" in err                 # every spool refused, named
    assert env.conn.ingestions == []
    assert len(list(env.spool.iterdir())) == 2


def test_the_ledger_records_the_collection_s_identity_not_the_load_host_s(env, monkeypatch):
    """The load host's settings differ from what the collection records (here the BM25
    revision): the spools that match the collection are loaded, and rag_ingestions gets the
    embedding_version of the recorded identity, the vectors' truth."""
    _plan(env)
    _embed(env)
    first = env.tmp / "first.jsonl"
    stages.write_work(first, stages.read_work(env.work)[:1])
    assert cli.main(["load", "--work", str(first), "--spool", str(env.spool)]) == 0
    recorded = stages.recorded_identity(env.store, "company-e5b-v2")
    other = {**FakeSparse().parameters, "revision": "e" * 40}
    monkeypatch.setattr(stages, "sparse_parameters", lambda settings: other)
    assert cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)]) == 0
    versions = [m[5] for m in env.conn.ingestions]
    assert [m[0] for m in env.conn.ingestions] == ["d1", "d2"]
    assert versions == [stages.embedding_version(recorded)] * 2
    assert versions[0].endswith("@fffffff")


# ---------------------------------------------------------------------------
# vault --corpus company --pipeline, and the plain vault run
# ---------------------------------------------------------------------------
def test_the_pipeline_chains_the_three_stages(env, capsys):
    rc = cli.main(["vault", "--corpus", "company", "--pipeline", "--years", "2016-2025"])
    assert rc == 0, capsys.readouterr().err
    assert [r["command"] for r in env.reports] == ["plan", "embed", "load"]
    assert {p.payload["doc_id"] for p in _points(env.store)} == {"d1", "d2"}
    assert [m[0] for m in env.conn.ingestions] == ["d1", "d2"]
    work_files = list((env.tmp / "state" / "work").iterdir())
    assert len(work_files) == 1 and work_files[0].name.startswith("company-e5b-v2-")
    spool = env.tmp / "state" / "spool" / "company-e5b-v2"
    assert spool.is_dir() and list(spool.iterdir()) == []
    assert len(env.built) == 1


def _counting_sessions(env, monkeypatch):
    import data_orchestrator.vault as vault_mod

    sessions = []

    def connect():
        env.conn.closed = False
        env.conn.lock_held = 1
        env.conn.pid = 4242 + len(sessions)            # each session its own server pid
        sessions.append(env.conn)
        return env.conn

    monkeypatch.setattr(vault_mod, "connect", connect)
    return sessions


def test_the_pipeline_keeps_its_vault_session_for_load_while_it_holds_the_locks(
        env, monkeypatch, capsys):
    """Closing it would free the ingestion lock for another run before load takes it again."""
    sessions = _counting_sessions(env, monkeypatch)
    rc = cli.main(["vault", "--corpus", "company", "--pipeline"])
    assert rc == 0, capsys.readouterr().err
    assert len(sessions) == 1
    exclusive = [p for sql, p in env.conn.executed if "pg_try_advisory_lock(" in sql]
    assert [p[0] for p in exclusive] == [INGESTION_LOCK_CLASS]   # taken once, never let go
    assert not any("pg_terminate_backend" in sql for sql, _ in env.conn.executed)
    assert [r["command"] for r in env.reports] == ["plan", "embed", "load"]
    assert [m[0] for m in env.conn.ingestions] == ["d1", "d2"]


def test_the_pipeline_opens_a_new_vault_session_before_load(env, monkeypatch, capsys):
    """The first session was lost during embed: a new one takes both locks again, and is
    allowed to end the run's own previous session (its pid) if that one still holds them."""
    import data_orchestrator.vault as vault_mod

    sessions = _counting_sessions(env, monkeypatch)
    real_run_pipeline = stages.run_pipeline
    seen = {}

    def lose_the_session_before_load(*args, reconnect, **kwargs):
        def lost_then_reconnect():
            env.conn.lock_held = 0                  # the first session no longer holds them
            return reconnect()
        return real_run_pipeline(*args, reconnect=lost_then_reconnect, **kwargs)

    real_lock = vault_mod.lock_ingestion

    def lock_ingestion(conn, collection, **kwargs):
        seen.setdefault("previous", []).append(kwargs.get("previous_session"))
        return real_lock(conn, collection, **kwargs)

    monkeypatch.setattr(stages, "run_pipeline", lose_the_session_before_load)
    monkeypatch.setattr(vault_mod, "lock_ingestion", lock_ingestion)
    rc = cli.main(["vault", "--corpus", "company", "--pipeline"])
    assert rc == 0, capsys.readouterr().err
    assert len(sessions) == 2                       # plan + embed, then load
    locks = [sql for sql, _ in env.conn.executed if "pg_try_advisory_lock_shared" in sql]
    assert len(locks) == 2                          # the lock taken again on the new session
    exclusive = [p for sql, p in env.conn.executed if "pg_try_advisory_lock(" in sql]
    assert [p[0] for p in exclusive] == [INGESTION_LOCK_CLASS] * 2  # and the ingestion lock
    # The first session's identity, not the new one's (4243): the takeover targets it.
    assert seen["previous"] == [None, (4242, "start-4242")]
    assert [r["command"] for r in env.reports] == ["plan", "embed", "load"]
    assert [m[0] for m in env.conn.ingestions] == ["d1", "d2"]


@pytest.mark.parametrize("options", [[], ["--collection", "company-e5b-v2-pilot", "--keep-spool"]],
                         ids=["defaults", "options"])
def test_the_pipeline_refused_before_load_names_the_kept_spools_and_the_load_to_run(
        env, monkeypatch, capsys, options):
    """The first session was lost during embed and another run took the ingestion lock: nothing
    embedded is lost, and the command the refusal gives loads it."""
    import shlex

    _counting_sessions(env, monkeypatch)
    real_run_pipeline = stages.run_pipeline

    def another_run_takes_the_lock(*args, reconnect, **kwargs):
        def lost_then_refused():
            env.conn.lock_held, env.conn.lock_free = 0, False
            return reconnect()
        return real_run_pipeline(*args, reconnect=lost_then_refused, **kwargs)

    monkeypatch.setattr(stages, "run_pipeline", another_run_takes_the_lock)
    spool = env.tmp / "my spool"
    rc = cli.main(["vault", "--corpus", "company", "--pipeline", "--out", str(env.work),
                   "--spool", str(spool), *options])
    err = capsys.readouterr().err
    assert rc == 1 and "error: fatal (embed): CollectionBusyError:" in err
    assert "holds collection" in err and "spools are kept" in err
    assert sorted(p.name for p in spool.iterdir()) == ["d1.npz", "d2.npz"]
    assert env.conn.ingestions == []
    # Also in the row of the vault's runs table, which keeps the start of the message only.
    assert "spools are kept" in env.reports[-1]["fatal"]
    command = err.split("data-orchestrator ", 1)[1].split("`", 1)[0]
    env.conn.lock_held, env.conn.lock_free = 1, True          # the other run ended
    assert cli.main(shlex.split(command)) == 0, capsys.readouterr().err
    assert [m[0] for m in env.conn.ingestions] == ["d1", "d2"]
    assert len(list(spool.iterdir())) == (2 if options else 0)


def test_the_pipeline_takes_out_and_spool(env):
    assert cli.main(["vault", "--corpus", "company", "--pipeline", "--out", str(env.work),
                     "--spool", str(env.spool), "--keep-spool"]) == 0
    assert [w.doc_id for w in stages.read_work(env.work)] == ["d1", "d2"]
    assert len(list(env.spool.iterdir())) == 2


def test_the_plain_company_vault_run_points_to_the_stages(monkeypatch, tmp_path, capsys):
    import data_orchestrator.vault as vault_mod

    monkeypatch.setenv("COMPANY_CORPUS_ROOT", str(tmp_path))
    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("connected"))
    assert cli.main(["vault", "--corpus", "company"]) == 2
    err = capsys.readouterr().err
    for word in ("plan", "embed", "load", "--pipeline"):
        assert word in err


def test_a_spooled_filing_is_skipped_by_a_second_embed(env, capsys):
    _plan(env)
    _embed(env)
    before = {p.name: p.stat().st_mtime_ns for p in env.spool.iterdir()}
    assert cli.main(["embed", "--work", str(env.work), "--spool", str(env.spool)]) == 0
    assert {p.name: p.stat().st_mtime_ns for p in env.spool.iterdir()} == before
    rep = _runs_jsonl(env)[-1]
    assert rep["totals"]["docs_skipped"] == 2 and rep["totals"]["docs_new"] == 0
    _points_read, meta = read_spool(env.spool / "d1.npz")
    assert meta["model"] == MODEL


def _guard_checks(conn, guard):
    """The (lock class, mode) pairs one call of ``guard`` checks on ``conn``."""
    before = len(conn.executed)
    guard()
    return [(p[0], p[2]) for sql, p in conn.executed[before:] if "FROM pg_locks" in sql]


_BOTH_LOCKS = [(COLLECTION_LOCK_CLASS, "ShareLock"), (INGESTION_LOCK_CLASS, "ExclusiveLock")]


def test_the_load_guard_checks_both_locks(env, monkeypatch, capsys):
    seen = {}
    real = stages.load_work

    def load_work(*args, guard=None, **kwargs):
        seen["guard"] = guard
        return real(*args, guard=guard, **kwargs)

    _plan(env)
    _embed(env)
    monkeypatch.setattr(stages, "load_work", load_work)
    rc = cli.main(["load", "--work", str(env.work), "--spool", str(env.spool)])
    assert rc == 0, capsys.readouterr().err
    assert _guard_checks(env.conn, seen["guard"]) == _BOTH_LOCKS


def test_the_pipeline_guards_check_both_locks(env, monkeypatch, capsys):
    seen = {}
    real = stages.run_pipeline

    def run_pipeline(*args, guard=None, reconnect=None, **kwargs):
        seen["guard"] = guard

        def reconnect_and_keep():
            ledger, load_guard = reconnect()
            seen["load_guard"] = load_guard
            return ledger, load_guard
        return real(*args, guard=guard, reconnect=reconnect_and_keep, **kwargs)

    monkeypatch.setattr(stages, "run_pipeline", run_pipeline)
    rc = cli.main(["vault", "--corpus", "company", "--pipeline"])
    assert rc == 0, capsys.readouterr().err
    assert _guard_checks(env.conn, seen["guard"]) == _BOTH_LOCKS
    assert _guard_checks(env.conn, seen["load_guard"]) == _BOTH_LOCKS


def test_a_bad_takeover_wait_is_a_usage_error_before_any_work(env, monkeypatch, capsys):
    import data_orchestrator.vault as vault_mod

    monkeypatch.setenv("DATA_ORCHESTRATOR_PG_TAKEOVER_WAIT_S", "0")
    monkeypatch.setattr(vault_mod, "connect", lambda: pytest.fail("connected"))
    assert cli.main(["vault", "--corpus", "company", "--pipeline"]) == 2
    assert "DATA_ORCHESTRATOR_PG_TAKEOVER_WAIT_S" in capsys.readouterr().err
