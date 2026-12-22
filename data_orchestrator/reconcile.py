"""``reconcile``: a read-only audit of one collection against ``rag_ingestions`` and the vault.

``rag_ingestions`` says which documents a collection holds; nothing keeps it,
Qdrant and the vault's ``documents`` in step afterwards (README, "What Qdrant
does not follow yet"). This module reads the three and classes every document
of one corpus (:data:`CLASSES`): in step, recorded empty, deleted in the vault,
recorded with no point, points under another corpus, points whose sha256
disagree or differ from the vault's, a point count that is not the recorded
one, or points the ledger does not record (orphans).

**It writes nothing**, neither to Qdrant nor to the vault: the only output is
its CSV and its summary. The cleanup (``--write``) waits for a decision on who
may delete ledger rows and points (memory-dev, reconcile plan, phase 2).

What it reads, unless the ledger has no row for ``corpus`` and no orphan of it
could be listed either (:func:`require_corpus_to_audit`):

1. the ledger rows of ``(collection, corpus)`` left-joined with their
   ``documents`` row, and the ``doc_id`` s the collection's ledger records
   under other corpora; the read transaction then ends;
2. **one full scroll of the collection**, payload ``doc_id``, ``corpus`` and
   ``sha256`` only, never a vector: orphans cannot be found any other way;
3. the ``documents`` rows of the in-scope orphans.

A dry run beside an ingestion may show a transient ``orphan-live`` or
``count-mismatch`` (the points of a document being written, not recorded yet).
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from qdrant_client import models
from rag_engine.store import MissingIndexError, QdrantAuthError

from .sync_metadata import SyncError
from .sync_metadata import _qdrant_error as _sync_qdrant_error

#: Points read per scroll request (``--page-size``).
DEFAULT_PAGE_SIZE = 1024
#: Points between two progress lines of the scan.
PROGRESS_POINTS = 100_000

# Classes, one per document.
OK = "ok"
EMPTY = "empty"
MISSING_IN_VAULT = "missing-in-vault"
MISSING_IN_QDRANT = "missing-in-qdrant"
CORPUS_MISMATCH = "corpus-mismatch"
SHA_DISAGREE = "sha-disagree"
CHANGED_IN_VAULT = "changed-in-vault"
COUNT_MISMATCH = "count-mismatch"
NO_SHA = "no-sha"
ORPHAN_DELETED = "orphan-deleted"
ORPHAN_UNKNOWN = "orphan-unknown"
ORPHAN_LIVE = "orphan-live"
CLASSES = (OK, EMPTY, MISSING_IN_VAULT, MISSING_IN_QDRANT, CORPUS_MISMATCH, SHA_DISAGREE,
           CHANGED_IN_VAULT, COUNT_MISMATCH, NO_SHA, ORPHAN_DELETED, ORPHAN_UNKNOWN,
           ORPHAN_LIVE)
#: The classes that are drift: any of them makes the command exit 3.
DRIFT_CLASSES = frozenset(CLASSES) - {OK, EMPTY, NO_SHA}
#: The classes with no CSV row.
QUIET_CLASSES = frozenset({OK, EMPTY})

CSV_COLUMNS = ("doc_id", "class", "ledger_chunk_count", "points", "points_sha256",
               "vault_sha256", "points_corpus", "note")

LEDGER_SQL = (
    "SELECT r.doc_id, r.chunk_count, d.doc_id AS vault_doc_id, d.deleted_at, d.sha256\n"
    "FROM rag_ingestions r\n"
    "LEFT JOIN documents d ON d.corpus = r.corpus AND d.doc_id = r.doc_id\n"
    "WHERE r.collection = %(collection)s AND r.corpus = %(corpus)s\n"
    "ORDER BY r.doc_id"
)
OTHER_CORPUS_SQL = ("SELECT DISTINCT doc_id FROM rag_ingestions WHERE collection = %(collection)s "
                    "AND corpus <> %(corpus)s")
RECORDED_CORPORA_SQL = ("SELECT corpus, count(*) FROM rag_ingestions "
                        "WHERE collection = %(collection)s GROUP BY corpus ORDER BY corpus")
ORPHAN_SQL = ("SELECT doc_id, deleted_at FROM documents WHERE corpus = %(corpus)s "
              "AND doc_id = ANY(%(doc_ids)s)")


class UnrecordedCorpusError(SyncError):
    """The collection holds points, ``rag_ingestions`` records none of its documents
    under the audited corpus, and none of the points is an orphan of that corpus."""


@dataclass(frozen=True)
class LedgerRow:
    doc_id: str
    chunk_count: int | None
    vault_exists: bool
    deleted: bool
    vault_sha256: str | None


@dataclass
class PointInfo:
    """What the points of one ``doc_id`` carry: how many, which sha256 and
    which corpus values (``None`` for a point without the key)."""
    count: int
    sha256: set
    corpora: set


@dataclass(frozen=True)
class VaultDoc:
    exists: bool
    deleted: bool


@dataclass(frozen=True)
class Finding:
    doc_id: str
    cls: str
    ledger: LedgerRow | None
    points: PointInfo | None
    note: str = ""


@dataclass
class ReconcileStats:
    classes: dict = field(default_factory=lambda: {c: 0 for c in CLASSES})
    ledger_rows: int = 0
    points_scanned: int = 0
    #: Points without a ``doc_id`` key.
    no_doc_id: int = 0
    #: Points of ``doc_id`` s out of scope: another corpus's.
    other_corpus_points: int = 0
    csv_rows: int = 0

    @property
    def drift(self) -> int:
        return sum(n for c, n in self.classes.items() if c in DRIFT_CLASSES)


# ---------------------------------------------------------------------------
# Classification (pure)
# ---------------------------------------------------------------------------
def _in_scope(info: PointInfo, corpus: str) -> bool:
    return bool(info.corpora & {corpus, None})


def orphan_candidates(ledger: Sequence[LedgerRow], points: Mapping[str, PointInfo], *,
                      corpus: str, other_corpus_ids: set) -> list[str]:
    """The ``doc_id`` s with points that no ledger row of the collection records
    and whose points carry ``corpus`` or no corpus: their ``documents`` row is
    looked up."""
    recorded = {r.doc_id for r in ledger}
    return sorted(d for d, info in points.items()
                  if d not in recorded and d not in other_corpus_ids and _in_scope(info, corpus))


def _ledger_class(row: LedgerRow, info: PointInfo | None, corpus: str) -> tuple[str, str]:
    if not row.vault_exists or row.deleted:
        return MISSING_IN_VAULT, ("deleted in the vault (deleted_at set)" if row.vault_exists
                                  else "no documents row")
    if info is None:
        if row.chunk_count == 0:
            return EMPTY, ""
        return MISSING_IN_QDRANT, "recorded with points, none in the collection"
    if info.corpora != {corpus}:
        return CORPUS_MISMATCH, "points carry another corpus, or none"
    shas = info.sha256 - {None}
    if len(shas) > 1:
        return SHA_DISAGREE, f"{len(shas)} sha256 values on the points"
    count_ok = row.chunk_count is not None and info.count == row.chunk_count
    if None in info.sha256 or not shas or row.vault_sha256 is None:
        if not count_ok:
            return COUNT_MISMATCH, "no sha256 to compare"
        return NO_SHA, "no sha256 on the points or in the vault: not compared"
    if shas != {row.vault_sha256}:
        return CHANGED_IN_VAULT, "the vault's sha256 is not the one the points carry"
    if not count_ok:
        return COUNT_MISMATCH, ("chunk_count is NULL" if row.chunk_count is None else "")
    return OK, ""


def classify(ledger: Sequence[LedgerRow], points: Mapping[str, PointInfo], *, corpus: str,
             other_corpus_ids: set, orphan_vault: Mapping[str, VaultDoc]) -> list[Finding]:
    """One :class:`Finding` per ledger row and per in-scope orphan, sorted by ``doc_id``."""
    findings = []
    for row in ledger:
        info = points.get(row.doc_id)
        cls, note = _ledger_class(row, info, corpus)
        findings.append(Finding(row.doc_id, cls, row, info, note))
    for doc_id in orphan_candidates(ledger, points, corpus=corpus,
                                    other_corpus_ids=other_corpus_ids):
        vault = orphan_vault.get(doc_id)
        if vault is None or not vault.exists:
            cls, note = ORPHAN_UNKNOWN, "no ledger row and no documents row"
        elif vault.deleted:
            cls, note = ORPHAN_DELETED, "no ledger row, deleted in the vault"
        else:
            cls, note = ORPHAN_LIVE, "no ledger row, live in the vault"
        findings.append(Finding(doc_id, cls, None, points[doc_id], note))
    return sorted(findings, key=lambda f: f.doc_id)


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------
def ledger_rows(conn, corpus: str, collection: str) -> list[LedgerRow]:
    with conn.cursor() as cur:
        cur.execute(LEDGER_SQL, {"collection": collection, "corpus": corpus})
        rows = cur.fetchall()
    return [LedgerRow(doc_id=doc_id, chunk_count=chunk_count, vault_exists=vault_id is not None,
                      deleted=deleted_at is not None, vault_sha256=sha256 or None)
            for doc_id, chunk_count, vault_id, deleted_at, sha256 in rows]


def other_corpus_ids(conn, corpus: str, collection: str) -> set[str]:
    with conn.cursor() as cur:
        cur.execute(OTHER_CORPUS_SQL, {"collection": collection, "corpus": corpus})
        return {doc_id for (doc_id,) in cur.fetchall()}


def _has_orphans(store, collection: str, *, corpus: str, other_corpus_ids: set,
                 page_size: int) -> bool:
    """Whether :func:`orphan_candidates` would find a document when the ledger has no
    row for ``corpus``: a point in scope (it carries ``corpus`` or no corpus) whose
    ``doc_id`` is not recorded under another one. Reads the points in scope only, and
    stops at the first such point."""
    scope = models.Filter(should=[
        # "" is no corpus, as for scan_points; IsEmpty is an absent or null key.
        models.FieldCondition(key="corpus", match=models.MatchAny(any=[corpus, ""])),
        models.IsEmptyCondition(is_empty=models.PayloadField(key="corpus")),
    ])
    offset = None
    while True:
        try:
            points, offset = store.client.scroll(
                collection_name=collection, scroll_filter=scope, limit=page_size, offset=offset,
                with_payload=["doc_id"], with_vectors=False,
            )
        except Exception as exc:
            _qdrant_error(exc, collection)
            raise
        for point in points:
            doc_id = (point.payload or {}).get("doc_id")
            if doc_id and doc_id not in other_corpus_ids:
                return True
        if offset is None:
            return False


def require_corpus_to_audit(conn, store, *, corpus: str, collection: str,
                            page_size: int = DEFAULT_PAGE_SIZE) -> None:
    """Raise :class:`UnrecordedCorpusError` when ``collection`` holds points, the ledger
    has no row of it for ``corpus`` and none of the points is an orphan of ``corpus``
    (``--corpus`` forgotten, most often): every point would be left out as another
    corpus's, and the audit would end with no drift. Points of ``corpus`` the ledger
    does not record (a lost ledger, a ``--no-vault`` run) pass: the audit lists them.
    So does an empty collection."""
    from .vault import _holds_points

    with conn.cursor() as cur:
        cur.execute(RECORDED_CORPORA_SQL, {"collection": collection})
        recorded = dict(cur.fetchall())
    others = other_corpus_ids(conn, corpus, collection) if corpus not in recorded else set()
    conn.rollback()
    if (corpus in recorded or not _holds_points(store, collection)
            or _has_orphans(store, collection, corpus=corpus, other_corpus_ids=others,
                            page_size=page_size)):
        return
    if recorded:
        found = ("it records " + ", ".join(f"{c} ({n})" for c, n in recorded.items())
                 + " (documents): run again with --corpus "
                 + (next(iter(recorded)) if len(recorded) == 1 else "set to one of them"))
    else:
        found = ("it records no document of this collection under any corpus: check --corpus "
                 "and --collection, and that DATABASE_URL and QDRANT_HOST / QDRANT_PORT go "
                 "together")
    raise UnrecordedCorpusError(
        f"collection {collection!r} holds points, none of them an orphan of corpus {corpus!r}, "
        f"and rag_ingestions has no row of it for that corpus; {found}. Nothing was audited, no "
        "CSV was written")


def orphan_rows(conn, corpus: str, doc_ids: Sequence[str]) -> dict[str, VaultDoc]:
    if not doc_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(ORPHAN_SQL, {"corpus": corpus, "doc_ids": list(doc_ids)})
        rows = cur.fetchall()
    return {doc_id: VaultDoc(exists=True, deleted=deleted_at is not None)
            for doc_id, deleted_at in rows}


def _qdrant_error(exc: BaseException, collection: str) -> None:
    """A refused key is rag-engine's ``QdrantAuthError``, a strict-mode refusal its
    ``MissingIndexError`` (as for sync-metadata); a missing collection (HTTP 404
    from a server, the ``ValueError`` of local mode) a :class:`SyncError`."""
    if isinstance(exc, (QdrantAuthError, MissingIndexError)):
        return
    _sync_qdrant_error(exc, collection)
    status = getattr(exc, "status_code", None)
    if status == 404 or (isinstance(exc, ValueError) and "not found" in str(exc).lower()):
        raise SyncError(f"collection {collection!r} does not exist in this Qdrant") from exc


def scan_points(store, collection: str, *, page_size: int = DEFAULT_PAGE_SIZE,
                on_progress: Callable[[int], None] | None = None
                ) -> tuple[dict[str, PointInfo], int]:
    """Every point of ``collection``, grouped by ``doc_id``: ``({doc_id: PointInfo},
    points without doc_id)``. Payload ``doc_id``, ``corpus``, ``sha256`` only."""
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError(f"page_size must be an integer >= 1, got {page_size!r}")
    found: dict[str, PointInfo] = {}
    no_doc_id = 0
    seen = 0
    offset = None
    while True:
        try:
            points, offset = store.client.scroll(
                collection_name=collection, limit=page_size, offset=offset,
                with_payload=["doc_id", "corpus", "sha256"], with_vectors=False,
            )
        except Exception as exc:
            _qdrant_error(exc, collection)
            raise
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("doc_id")
            if not doc_id:
                no_doc_id += 1
                continue
            info = found.get(doc_id)
            if info is None:
                info = found[doc_id] = PointInfo(0, set(), set())
            info.count += 1
            info.sha256.add(payload.get("sha256") or None)
            info.corpora.add(payload.get("corpus") or None)
        before, seen = seen, seen + len(points)
        if on_progress is not None and seen // PROGRESS_POINTS > before // PROGRESS_POINTS:
            on_progress(seen)
        if offset is None:
            return found, no_doc_id


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def _cell(values: Iterable) -> str:
    return ";".join(sorted("" if v is None else str(v) for v in values))


def _csv_row(f: Finding) -> dict:
    return {
        "doc_id": f.doc_id, "class": f.cls,
        "ledger_chunk_count": "" if f.ledger is None or f.ledger.chunk_count is None
        else str(f.ledger.chunk_count),
        "points": str(f.points.count if f.points else 0),
        "points_sha256": _cell(f.points.sha256) if f.points else "",
        "vault_sha256": (f.ledger.vault_sha256 or "") if f.ledger else "",
        "points_corpus": _cell(f.points.corpora) if f.points else "",
        "note": f.note,
    }


def run_reconcile(conn, store, *, corpus: str, collection: str, csv_path: Path,
                  page_size: int = DEFAULT_PAGE_SIZE,
                  on_progress: Callable[[int], None] | None = None) -> ReconcileStats:
    """Audit ``collection`` for ``corpus``; write the CSV of what drifted to
    ``csv_path``. Reads only. Raises ``vault.MissingPointsError`` when the
    ledger records documents with points and this Qdrant holds none of the
    collection (another instance, a lost volume): an audit there would class
    every document ``missing-in-qdrant``. Raises :class:`UnrecordedCorpusError`,
    before the CSV is created, when a collection that holds points has neither a
    ledger row nor an orphan of ``corpus``."""
    from . import vault as vault_mod

    require_corpus_to_audit(conn, store, corpus=corpus, collection=collection,
                            page_size=page_size)
    # The CSV is opened first: a path that cannot be written fails before the scan.
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        fh.flush()
        return _audit(conn, store, vault_mod, writer, corpus=corpus, collection=collection,
                      page_size=page_size, on_progress=on_progress)


def _audit(conn, store, vault_mod, writer, *, corpus, collection, page_size, on_progress):
    vault_mod.require_ledger_points(conn, store, collection)
    ledger = ledger_rows(conn, corpus, collection)
    others = other_corpus_ids(conn, corpus, collection)
    conn.rollback()  # no transaction stays open during the scan
    points, no_doc_id = scan_points(store, collection, page_size=page_size,
                                    on_progress=on_progress)
    orphans = orphan_rows(conn, corpus, orphan_candidates(ledger, points, corpus=corpus,
                                                          other_corpus_ids=others))
    conn.rollback()
    findings = classify(ledger, points, corpus=corpus, other_corpus_ids=others,
                        orphan_vault=orphans)

    stats = ReconcileStats(ledger_rows=len(ledger), no_doc_id=no_doc_id)
    stats.points_scanned = no_doc_id + sum(i.count for i in points.values())
    in_scope = {f.doc_id for f in findings}
    stats.other_corpus_points = sum(i.count for d, i in points.items() if d not in in_scope)
    for f in findings:
        stats.classes[f.cls] += 1
        if f.cls not in QUIET_CLASSES:
            writer.writerow(_csv_row(f))
            stats.csv_rows += 1
    return stats


def print_summary(stats: ReconcileStats, *, elapsed: float | None = None,
                  csv_path: Path | None = None, out=None) -> None:
    import sys

    out = out or sys.stdout
    print("─" * 60, file=out)
    print("Done (read-only audit: nothing was written).", file=out)
    print(f"  ledger rows        : {stats.ledger_rows}", file=out)
    for cls in CLASSES:
        print(f"  {cls:<19}: {stats.classes[cls]}", file=out)
    print(f"  points scanned     : {stats.points_scanned}", file=out)
    print(f"  points no doc_id   : {stats.no_doc_id}", file=out)
    print(f"  points elsewhere   : {stats.other_corpus_points} (other corpora)", file=out)
    if elapsed is not None:
        print(f"  time               : {elapsed:.1f}s", file=out)
    if csv_path is not None:
        print(f"  CSV                : {csv_path} ({stats.csv_rows} row(s))", file=out)


def default_csv_path(state_dir: Path, collection: str) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return state_dir / f"reconcile-{collection}-{stamp}.csv"
