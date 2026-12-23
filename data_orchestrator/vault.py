"""Vault (Postgres) plumbing: connection + the rag_ingestions-backed ledger.

The vault owns the schema (its ingestion service runs the DDL train); this
module only reads/writes through the documented contract. Write protocol:
``VaultLedger.mark`` is called by ``run_ingest`` strictly AFTER the document's
Qdrant points landed — a crash in between leaves the vault under-claiming,
which the next resume pass heals (deterministic point ids overwrite in place).
"""
from __future__ import annotations

import json
import os

import psycopg2
from rag_engine.store import QdrantAuthError

from .config import load_dotenv
from .core import FatalRunError

# The vault's identity of a document is (corpus, doc_id) since the documents
# contract (vault 12ffd11): two corpora may both have a doc_id. rag_ingestions
# is keyed (corpus, doc_id, collection), its foreign key is (corpus, doc_id).
RESUME_SQL = "SELECT doc_id FROM rag_ingestions WHERE collection = %s AND corpus = %s"

# The `runs` columns this writer fills, in INSERT order. Single source of
# truth: the SQL below is built from it, and `insert_run_report` sweeps every
# report key that is NOT in it into `extra` (JSONB). Mirrors the vault
# ingester's `KNOWN_FIELDS` (`vault/ingestion/ingest_runs.py`). `corpus`
# (vault `runs.corpus`, issue #18) is the resolved `--corpus`, the same value
# as `rag_ingestions.corpus`.
_RUN_COLUMNS = (
    "run_id", "tool", "command", "started_at", "finished_at",
    "outcome", "exit_code", "totals", "sources", "corpus",
)

# Columns whose report value must be JSON-encoded before it hits the driver.
_JSON_COLUMNS = frozenset({"totals", "sources"})

INSERT_RUN_SQL = """
INSERT INTO runs ({columns}, extra)
VALUES ({placeholders}, %s)
ON CONFLICT (run_id) DO NOTHING
""".format(
    columns=", ".join(_RUN_COLUMNS),
    placeholders=", ".join(["%s"] * len(_RUN_COLUMNS)),
)

UPSERT_INGESTION_SQL = """
INSERT INTO rag_ingestions (
    doc_id, collection, corpus, source_code,
    embedding_model, embedding_version, chunk_count
) VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (corpus, doc_id, collection) DO UPDATE SET
    source_code = EXCLUDED.source_code,
    embedding_model = EXCLUDED.embedding_model,
    embedding_version = EXCLUDED.embedding_version,
    chunk_count = EXCLUDED.chunk_count,
    ingested_at = now();
"""


# TCP keepalives of the vault connection (libpq ``keepalives_idle``,
# ``keepalives_interval``, ``keepalives_count``): a run holds its session, and
# the collection lock with it, for hours while it mostly talks to Qdrant; a
# peer that went away (a laptop asleep, a dropped tailnet link) is then
# noticed by the operating system within idle + interval x count seconds
# instead of never. Environment variable -> (libpq parameter, default).
KEEPALIVE_ENV = {
    "DATA_ORCHESTRATOR_PG_KEEPALIVES_IDLE": ("keepalives_idle", 30),
    "DATA_ORCHESTRATOR_PG_KEEPALIVES_INTERVAL": ("keepalives_interval", 10),
    "DATA_ORCHESTRATOR_PG_KEEPALIVES_COUNT": ("keepalives_count", 3),
}


# Keepalives only probe an IDLE connection. A request sent into a dead link
# (a partition: data sent and never acknowledged) waits instead for TCP's
# retransmissions, about 15 minutes on Linux, and a lock check or a ledger
# write would hang that long. libpq's ``tcp_user_timeout`` bounds it: the
# connection is closed once data stays unacknowledged that many milliseconds.
# libpq applies it only where the system has TCP_USER_TIMEOUT (Linux); on
# macOS it is accepted and has no effect, and the keepalives and the
# system's own retransmission limit apply. 0 leaves the system default.
# A server-side statement_timeout cannot help here: on a dead link the
# server never receives the statement.
TCP_USER_TIMEOUT_ENV = "DATA_ORCHESTRATOR_PG_TCP_USER_TIMEOUT_MS"
DEFAULT_TCP_USER_TIMEOUT_MS = 30000


def keepalive_options(environ=None) -> dict:
    """The connection parameters :func:`connect` passes to libpq for a dead
    peer: the keepalives (always on) and ``tcp_user_timeout``.

    A keepalive value is a whole number of seconds (or probes) >= 1, the
    timeout a whole number of milliseconds >= 0, else ``ValueError`` naming
    the variable; unset is the default.
    """
    environ = os.environ if environ is None else environ
    options = {"keepalives": 1}
    for env, (param, default) in KEEPALIVE_ENV.items():
        raw = environ.get(env)
        if raw is None:
            options[param] = default
            continue
        text = raw.strip()
        if not (text.isascii() and text.isdigit() and int(text) >= 1):
            raise ValueError(f"{env}={raw!r} is not a whole number >= 1")
        options[param] = int(text)
    raw = environ.get(TCP_USER_TIMEOUT_ENV)
    if raw is None:
        options["tcp_user_timeout"] = DEFAULT_TCP_USER_TIMEOUT_MS
    else:
        text = raw.strip()
        if not (text.isascii() and text.isdigit()):
            raise ValueError(f"{TCP_USER_TIMEOUT_ENV}={raw!r} is not a whole number of "
                             "milliseconds >= 0")
        options["tcp_user_timeout"] = int(text)
    return options


def connect():
    """Connect to the vault Postgres (DATABASE_URL from .env / environment),
    with TCP keepalives on (:func:`keepalive_options`).

    Runs ``config.load_dotenv()`` first (a no-op once loaded): a library
    caller whose ``DATA_ORCHESTRATOR_DOTENV`` names a missing file gets
    ``FileNotFoundError`` here.
    """
    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set (.env or environment). Set it, or run "
            "with --no-vault to use the local file ledger without vault state."
        )
    return psycopg2.connect(url, application_name=application_name(), **keepalive_options())


def application_name() -> str:
    """``data-orchestrator@<host>``: how this machine's sessions read in
    ``pg_stat_activity`` (and in a refusal naming the holder of a lock)."""
    import socket

    return f"data-orchestrator@{socket.gethostname()}"[:63]


# ---------------------------------------------------------------------------
# Preflight: the vault is on the documents contract
# ---------------------------------------------------------------------------
#: The ``documents`` columns the contract added (vault 12ffd11 or later).
CONTRACT_DOCUMENT_COLUMNS: tuple[str, ...] = (
    "date_precision", "date_kind", "entity_scheme", "entity_value",
)
#: The key of ``rag_ingestions`` since the contract, as sorted column names.
RAG_INGESTIONS_KEY: tuple[str, ...] = ("collection", "corpus", "doc_id")

# Both tables as the run's search path finds them (to_regclass), as its
# queries do. The key: a unique index that ON CONFLICT can infer, i.e. not
# partial (indpred), immediate, valid, on exactly these key columns.
CONTRACT_SCHEMA_SQL = (
    "SELECT ARRAY(SELECT a.attname::text FROM pg_attribute a\n"
    "             WHERE a.attrelid = to_regclass('documents') AND a.attnum > 0\n"
    "               AND NOT a.attisdropped AND a.attname = ANY (%(columns)s) ORDER BY 1),\n"
    "       EXISTS (SELECT 1 FROM pg_index i\n"
    "               WHERE i.indrelid = to_regclass('rag_ingestions') AND i.indisunique\n"
    "                 AND i.indpred IS NULL AND i.indimmediate AND i.indisvalid\n"
    "                 AND i.indnkeyatts = %(key_len)s\n"
    "                 AND ARRAY(SELECT a.attname::text FROM pg_attribute a\n"
    "                           WHERE a.attrelid = i.indrelid\n"
    "                             AND a.attnum = ANY ((i.indkey::int2[])[0:i.indnkeyatts - 1])\n"
    "                           ORDER BY 1) = %(key)s::text[])"
)


def require_contract_schema(conn) -> None:
    """Raise :class:`VaultSchemaTooOld` unless the vault behind ``conn`` is on
    the documents contract: ``documents`` has the four contract columns and
    ``rag_ingestions`` a unique key ``(corpus, doc_id, collection)``. One read
    of the catalog, before any Qdrant write (vault source, sync-metadata, a
    disk source with the vault ledger); the transaction it opens is ended.
    """
    with conn.cursor() as cur:
        cur.execute(CONTRACT_SCHEMA_SQL, {"columns": list(CONTRACT_DOCUMENT_COLUMNS),
                                          "key": list(RAG_INGESTIONS_KEY),
                                          "key_len": len(RAG_INGESTIONS_KEY)})
        columns, keyed = cur.fetchone()
    conn.rollback()
    missing = [c for c in CONTRACT_DOCUMENT_COLUMNS if c not in set(columns or ())]
    problems = []
    if missing:
        problems.append(f"documents has no column {', '.join(missing)}")
    if not keyed:
        problems.append("rag_ingestions has no key (corpus, doc_id, collection)")
    if problems:
        raise VaultSchemaTooOld(
            f"{'; '.join(problems)}: this vault predates the documents contract (vault "
            "12ffd11 or later). Deploy the vault and run its ingestion once first (README, "
            "'Deploying with the documents contract'); nothing was written")


def insert_run_report(conn, report: dict) -> None:
    """Write one run-report row to the vault's ``runs`` table.

    Best-effort by contract: the caller (cli._build_report's consumers)
    tolerates a raising insert with a warning rather than letting it mask
    the run's own outcome.

    Report keys outside ``_RUN_COLUMNS`` (notably ``fatal``, set by
    ``cli._fatal_report``, and the vault source's ``unsupported_by_source``)
    are swept into ``extra``; an empty sweep writes SQL
    NULL rather than ``'{}'``, so ``extra IS NULL`` means the same thing here
    as in the vault ingester.

    A report missing one of ``_RUN_COLUMNS`` (e.g. no ``totals``/``sources``
    on an early failure) writes SQL NULL for that column, same as an absent
    key does in the vault ingester — it never raises ``KeyError``.
    """
    extra = {k: v for k, v in report.items() if k not in _RUN_COLUMNS}

    def _param(c):
        v = report.get(c)
        return json.dumps(v) if c in _JSON_COLUMNS and v is not None else v

    params = tuple(_param(c) for c in _RUN_COLUMNS)
    with conn.cursor() as cur:
        cur.execute(INSERT_RUN_SQL, params + (
            json.dumps(extra, default=str) if extra else None,
        ))
    conn.commit()


#: SQLSTATE invalid_column_reference: Postgres's answer to an ON CONFLICT
#: naming columns no unique index covers.
ON_CONFLICT_WITHOUT_KEY = "42P10"


class VaultLedger:
    """``Ledger``-compatible resume/record state backed by ``rag_ingestions``,
    for one corpus and one collection: a document is ``(corpus, doc_id)``."""

    def __init__(self, conn, collection: str, corpus: str,
                 embedding_model: str, embedding_version: str):
        self._conn = conn
        self.collection = collection
        self.corpus = corpus
        self.embedding_model = embedding_model
        self.embedding_version = embedding_version
        with conn.cursor() as cur:
            cur.execute(RESUME_SQL, (collection, corpus))
            self._done = {row[0] for row in cur.fetchall()}

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._done

    def __len__(self) -> int:
        return len(self._done)

    def forget(self, doc_id: str) -> None:
        """Drop ``doc_id`` from the resume set: its ``rag_ingestions`` row was
        deleted (``reembed``), so the run writes it again. The vault is not
        touched."""
        self._done.discard(doc_id)

    def mark(self, doc_id: str, chunks: int, payload: dict | None = None) -> None:
        payload = payload or {}
        source_code = payload.get("source_code")
        try:
            with self._conn.cursor() as cur:
                cur.execute(UPSERT_INGESTION_SQL, (
                    doc_id, self.collection, self.corpus, source_code,
                    self.embedding_model, self.embedding_version, chunks,
                ))
            self._conn.commit()
        except Exception as exc:
            if getattr(self._conn, "closed", 0):
                # The session itself is gone (and the collection lock with
                # it): every later document would fail the same way.
                raise VaultSessionLost(
                    f"the vault session was lost while recording document {doc_id!r} "
                    f"({type(exc).__name__}: {str(exc).strip()}); its points are written, "
                    "the next run writes them again") from exc
            if getattr(exc, "pgcode", None) == ON_CONFLICT_WITHOUT_KEY:
                # No unique key (corpus, doc_id, collection): a vault before the
                # documents contract. Every document would fail the same way.
                self._conn.rollback()
                raise VaultSchemaTooOld(
                    "rag_ingestions has no key (corpus, doc_id, collection): this vault "
                    "predates the documents contract (vault 12ffd11 or later). Deploy the vault "
                    f"and run its ingestion first; document {doc_id!r} has its points written, "
                    "the next run writes them again") from exc
            # A raising execute (e.g. an FK violation for a doc_id unknown to
            # `documents`) leaves this shared connection in aborted-transaction
            # state: every later statement on it would raise
            # InFailedSqlTransaction until the abort is cleared, silently
            # blocking convergence for every document processed after this
            # one. Roll back so the connection is healthy again, then
            # propagate — run_ingest's per-document isolation still counts
            # this one as a docs_error and moves on cleanly.
            self._conn.rollback()
            raise
        self._done.add(doc_id)


# ---------------------------------------------------------------------------
# The ledger names a collection, not the Qdrant that holds it
# ---------------------------------------------------------------------------
#: The documents of every corpus recorded in a collection with at least one point (an empty
#: document is recorded with ``chunk_count`` 0: it says nothing of what Qdrant holds).
RECORDED_WITH_POINTS_SQL = ("SELECT count(*) FROM rag_ingestions "
                            "WHERE collection = %s AND chunk_count > 0")


class MissingPointsError(FatalRunError):
    """``rag_ingestions`` records documents with points in a collection of which this Qdrant
    holds no point: another instance, or a lost volume. Nothing is written."""


def require_ledger_points(conn, store, collection: str) -> None:
    """Raise :class:`MissingPointsError` when the ledger records documents with points in
    ``collection`` and the Qdrant of ``store`` holds none of its points. Called before the
    first write: a run there would create the collection, skip what the ledger records and
    record the new documents, which the right Qdrant would then never be offered. A
    collection with no such record (a first run) passes, without a request to Qdrant."""
    with conn.cursor() as cur:
        cur.execute(RECORDED_WITH_POINTS_SQL, (collection,))
        (recorded,) = cur.fetchone()
    conn.rollback()
    if not recorded or _holds_points(store, collection):
        return
    raise MissingPointsError(
        f"rag_ingestions records {recorded} document(s) with points in collection "
        f"{collection!r}, and the Qdrant at {getattr(store, 'host', None)}:"
        f"{getattr(store, 'port', None)} holds no point of it: check QDRANT_HOST and "
        "QDRANT_PORT. To build a lost collection again, delete its rag_ingestions rows first "
        "(README, 'The write protocol'); nothing was written")


def _holds_points(store, collection: str) -> bool:
    """Whether ``collection`` exists and holds a point. A failure to answer is raised (a
    refused key as the engine's ``QdrantAuthError``), never read as an absent collection."""
    try:
        return store.count(collection) > 0
    except QdrantAuthError:
        raise
    except Exception:  # noqa: BLE001 — a missing collection is an error of count
        if store.client.collection_exists(collection):
            raise
        return False


# ---------------------------------------------------------------------------
# Collection lock: no sync-metadata alongside an ingestion of the same
# collection (rag-engine's set_payload must not run beside an ingestion of the
# same document: a batch written after the correction puts the old metadata
# back). A Postgres session-level advisory lock on (COLLECTION_LOCK_CLASS,
# hashtext(collection)), held by the vault connection of the run and released
# when it closes (or when the process dies). Ingestion runs and sync-metadata
# dry runs take it SHARED, so this lock never makes them exclude each other
# (the ingestion lock below does, between ingestions); sync-metadata --write
# takes it EXCLUSIVE.
# Diagnosis: SELECT * FROM pg_locks WHERE locktype = 'advisory' AND classid = 7468;
#
# Ingestion lock: every run that writes points of a collection (an ingestion
# in vault mode, ``load``, ``vault --pipeline``) also takes a second advisory
# lock, (INGESTION_LOCK_CLASS, hashtext(collection)), EXCLUSIVE, on the same
# session: two such runs (two overlapping cron runs, a manual run beside the
# nightly one) never embed the same backlog at once, while an ingestion and a
# sync-metadata dry run still run side by side (the collection lock stays
# shared). Diagnosis: ... AND classid = 7469;
# ---------------------------------------------------------------------------
COLLECTION_LOCK_CLASS = 7468
INGESTION_LOCK_CLASS = 7469

_LOCK_SQL = {
    False: "SELECT pg_try_advisory_lock_shared(%s, hashtext(%s))",
    True: "SELECT pg_try_advisory_lock(%s, hashtext(%s))",
}


class CollectionBusyError(RuntimeError):
    """The collection lock is held by a run that excludes this one."""


class VaultSchemaTooOld(FatalRunError):
    """The vault predates the documents contract: ``rag_ingestions`` has no
    key ``(corpus, doc_id, collection)``. The run stops; deploy the vault."""


class VaultSessionLost(FatalRunError):
    """The vault session of the run is gone, or no longer holds the collection
    lock (``pg_terminate_backend``, a dropped network link, a server restart):
    another run may now take the lock. The run stops; it is resumable."""


_HOLDS_SQL = (
    "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND granted "
    "AND pid = pg_backend_pid() AND classid = %s "
    "AND objid = (hashtext(%s)::bigint & 4294967295)::oid AND objsubid = 2 AND mode = %s"
)


def check_collection_lock(conn, collection: str, *, exclusive: bool, holder: str,
                          lock_class: int = COLLECTION_LOCK_CLASS) -> None:
    """Check, on the run's own session, that it is alive and still holds the
    collection lock taken by :func:`lock_collection`; raise
    :class:`VaultSessionLost` otherwise. One small query; the transaction it
    opens is ended at once (the lock is a session lock, it stays)."""
    mode = "ExclusiveLock" if exclusive else "ShareLock"
    try:
        with conn.cursor() as cur:
            cur.execute(_HOLDS_SQL, (lock_class, collection, mode))
            (held,) = cur.fetchone()
        conn.rollback()
    except Exception as exc:  # noqa: BLE001 — any failure of this query means the session is unusable
        raise VaultSessionLost(
            f"{holder}: the vault session holding the lock of collection {collection!r} "
            f"is gone ({type(exc).__name__}: {str(exc).strip()}); the run stops here and "
            "can be run again") from exc
    if not held:
        raise VaultSessionLost(
            f"{holder}: the vault session no longer holds the lock of collection "
            f"{collection!r}; the run stops here and can be run again")


def lock_collection(conn, collection: str, *, exclusive: bool, holder: str,
                    lock_class: int = COLLECTION_LOCK_CLASS, other: str | None = None) -> None:
    """Take the collection lock on ``conn`` without waiting, or raise
    :class:`CollectionBusyError`. ``holder`` names the run asking, for the message;
    ``lock_class`` and ``other`` (who holds it, for the message) serve
    :func:`lock_ingestion`.

    The lock lives as long as the session: ``conn.close()`` releases it, a
    commit or a rollback does not.
    """
    with conn.cursor() as cur:
        cur.execute(_LOCK_SQL[exclusive], (lock_class, collection))
        (acquired,) = cur.fetchone()
    conn.commit()
    if acquired:
        return
    if other is None:
        other = ("an ingestion (or another sync-metadata run)" if exclusive
                 else "a sync-metadata --write run")
    holders, pids = _describe_holders(conn, collection, lock_class)
    raise CollectionBusyError(
        f"{holder}: {other} holds collection {collection!r} (vault advisory lock "
        f"{lock_class}{'; ' + holders if holders else ''}); wait for it to end, then "
        "run again. If no such run is alive any more (a machine asleep, a lost network: the "
        "server keeps a dead session, and its lock, until its own TCP keepalive ends it), "
        "check that its process is gone, then end the session with the vault's admin role: "
        + (" ".join(f"SELECT pg_terminate_backend({pid});" for pid in pids)
           or "SELECT pg_terminate_backend(<pid>);"))


#: Seconds :func:`lock_ingestion` waits for the run's own previous session to
#: end once it asked the server to end it (``lock_ingestion``'s ``previous_session``).
TAKEOVER_WAIT_ENV = "DATA_ORCHESTRATOR_PG_TAKEOVER_WAIT_S"
DEFAULT_TAKEOVER_WAIT_S = 10


def takeover_wait_s(environ=None) -> float:
    """``DATA_ORCHESTRATOR_PG_TAKEOVER_WAIT_S``: a number of seconds > 0, else
    ``ValueError`` naming the variable; unset is 10."""
    environ = os.environ if environ is None else environ
    raw = environ.get(TAKEOVER_WAIT_ENV)
    if raw is None:
        return float(DEFAULT_TAKEOVER_WAIT_S)
    try:
        value = float(raw.strip())
    except ValueError:
        value = 0.0
    if not value > 0 or value == float("inf"):
        raise ValueError(f"{TAKEOVER_WAIT_ENV}={raw!r} is not a number of seconds > 0")
    return value


def session_identity(conn) -> tuple:
    """``(pid, backend_start)`` of ``conn``'s server session: the pid alone may
    be given to another session once this one is gone."""
    with conn.cursor() as cur:
        cur.execute("SELECT pid, backend_start FROM pg_stat_activity WHERE pid = pg_backend_pid()")
        (pid, started) = cur.fetchone()
    conn.rollback()
    return (pid, started)


_TERMINATE_SQL = ("SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                  "WHERE pid = %s AND backend_start = %s")
_ALIVE_SQL = "SELECT count(*) FROM pg_stat_activity WHERE pid = %s AND backend_start = %s"


def _end_previous_session(conn, previous: tuple, *, holder: str, collection: str) -> None:
    """Ask the server to end session ``previous`` (``(pid, backend_start)``) and
    wait, at most :func:`takeover_wait_s` seconds, until it is gone. A session
    already gone is fine; a refusal (another role's session) or a session that
    stays raises :class:`CollectionBusyError`."""
    import time

    pid = previous[0]
    wait = takeover_wait_s()

    def refusal(why: str) -> CollectionBusyError:
        return CollectionBusyError(
            f"{holder}: this run's previous vault session (pid {pid}) still holds collection "
            f"{collection!r} (vault advisory lock {INGESTION_LOCK_CLASS}) and could not be "
            f"ended ({why}); end it with the vault's admin role, SELECT "
            f"pg_terminate_backend({pid});, then run load on the kept spools")

    try:
        with conn.cursor() as cur:
            cur.execute(_TERMINATE_SQL, previous)
            row = cur.fetchone()
        conn.rollback()
    except psycopg2.Error as exc:
        conn.rollback()
        raise refusal(f"the server refused: {type(exc).__name__}: {str(exc).strip()}") from exc
    if row is None or not row[0]:
        return  # already gone between the holders query and now: its lock is free
    deadline = time.monotonic() + wait
    while True:
        with conn.cursor() as cur:
            cur.execute(_ALIVE_SQL, previous)
            (alive,) = cur.fetchone()
        conn.rollback()
        if not alive:
            return
        if time.monotonic() >= deadline:
            raise refusal(f"it did not end within {wait:g} s")
        time.sleep(0.1)


def lock_ingestion(conn, collection: str, *, holder: str,
                   previous_session: tuple | None = None) -> None:
    """Take, on ``conn``, what a run writing points of ``collection`` holds:
    the collection lock SHARED (no sync-metadata --write beside it), then the
    ingestion lock EXCLUSIVE (no second ingestion of the collection), without
    waiting; :class:`CollectionBusyError` names the run holding either. Both
    are session locks, released when ``conn`` closes.

    ``previous_session``: ``(pid, backend_start)`` (:func:`session_identity`)
    of the session this run held them on before it lost it (a Mac asleep, a
    dropped link: the server keeps a dead session, and its locks, until its own
    keepalive ends it). When that very session (pid and start, so never a later
    session given the same pid) holds the ingestion lock, it is ended
    (``pg_terminate_backend``, allowed for the same role) and the lock taken;
    any other holder is refused as usual."""
    lock_collection(conn, collection, exclusive=False, holder=holder)
    try:
        lock_collection(conn, collection, exclusive=True, holder=holder,
                        lock_class=INGESTION_LOCK_CLASS, other="another ingestion")
        return
    except CollectionBusyError:
        if previous_session is None or not any(
                (row[0], row[5]) == tuple(previous_session)
                for row in lock_holders(conn, collection, INGESTION_LOCK_CLASS)):
            raise
    _end_previous_session(conn, tuple(previous_session), holder=holder, collection=collection)
    lock_collection(conn, collection, exclusive=True, holder=holder,
                    lock_class=INGESTION_LOCK_CLASS, other="another ingestion")


def check_ingestion_lock(conn, collection: str, *, holder: str) -> None:
    """:func:`check_collection_lock` for both locks of :func:`lock_ingestion`."""
    check_collection_lock(conn, collection, exclusive=False, holder=holder)
    check_collection_lock(conn, collection, exclusive=True, holder=holder,
                          lock_class=INGESTION_LOCK_CLASS)


_HOLDERS_SQL = (
    "SELECT l.pid, l.mode, a.usename, a.application_name, host(a.client_addr), a.backend_start "
    "FROM pg_locks l LEFT JOIN pg_stat_activity a ON a.pid = l.pid "
    "WHERE l.locktype = 'advisory' AND l.granted AND l.classid = %s "
    "AND l.objid = (hashtext(%s)::bigint & 4294967295)::oid AND l.objsubid = 2 "
    "AND l.database = (SELECT oid FROM pg_database WHERE datname = current_database()) "
    "AND l.pid <> pg_backend_pid() ORDER BY l.pid"
)


def lock_holders(conn, collection: str, lock_class: int = COLLECTION_LOCK_CLASS) -> list[tuple]:
    """The other sessions of this database holding the collection lock:
    ``(pid, mode, user, application, client address, session start)``. A role
    that may not read another role's session details gets ``None`` for them
    (``pg_stat_activity`` hides them); ``[]`` when the query itself fails."""
    try:
        with conn.cursor() as cur:
            cur.execute(_HOLDERS_SQL, (lock_class, collection))
            rows = list(cur.fetchall())
        conn.rollback()
        return rows
    except Exception:  # noqa: BLE001 — a description only: never mask the refusal
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001
            pass
        return []


def _describe_holders(conn, collection: str,
                      lock_class: int = COLLECTION_LOCK_CLASS) -> tuple[str, list]:
    """The holders of the lock, as text for a refusal, and their pids."""
    rows = lock_holders(conn, collection, lock_class)
    try:
        return _holder_text(rows), [row[0] for row in rows]
    except Exception:  # noqa: BLE001 — a description only: never mask the refusal
        return "", []


def _holder_text(rows) -> str:
    """A role without ``pg_read_all_stats`` sees another role's user and
    application, but not its client address nor its start (NULL)."""
    parts = []
    for pid, mode, user, app, client, started in rows:
        details = [mode]
        if user is not None:
            details.append(f"user {user}")
        if app:
            details.append(f"application {app}")
        if started is None:
            details.append("its client and start are not visible to this role")
        else:
            when = started.isoformat(timespec="seconds") if hasattr(started, "isoformat") else started
            details.append(f"client {client or 'local socket'}, session started {when}")
        parts.append(f"held by pid {pid} ({', '.join(details)})")
    return "; ".join(parts)
