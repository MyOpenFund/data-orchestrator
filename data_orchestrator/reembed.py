"""``reembed``: embed named documents of a single-vector collection again.

A document recorded in ``rag_ingestions`` is never offered again, and
``rag_engine.ingest.ingest_document`` only upserts (README, "What Qdrant does
not follow yet"): a file re-printed in place keeps its old points, and a
re-print that cuts into fewer chunks, or whose chunks start on other pages,
keeps old points beside the new ones. This module re-embeds a list of doc_ids:
each one goes through the normal ingestion (``core.run_ingest``) again.

The engine returns no point ids (``IngestResult``) and an id is
``point_id(doc_id, page, chunk_number)``: after the upsert the new points
cannot be told from the old ones by id, only by ``ingestion_date``, which the
engine writes, the same, on every point of one call.

So each document is upserted with the run's own ``ingestion_date`` first;
then the points of that document carrying another ``ingestion_date`` (an
earlier ingestion's) are deleted, and the document is recorded. No ledger row
is deleted and the document is never without points; a run stopped anywhere
is finished by running the same list again.

The file must be the version the vault knows. Every point is stamped with the
vault row's ``sha256``, and ``reconcile`` compares that stamp with the vault:
embedding a copy older (or newer) than the vault's version would put the
vault's hash on other text, and hide the drift from ``reconcile``. So the file
is hashed three times: when the run is planned (a file whose hash is not the
vault's is refused), right before it is written, and right after, before any
old point of it is deleted (a file that changed stops the run). The hash compared is the row's ``local_sha256`` extra when it has
one (the hash of the file at ``local_path``, for a converted file), else its
``sha256`` (the bytes the authority served, which is the file read when it is
stored as fetched). A row with neither is not compared: no hash is stamped.
``local_sha256`` proves the file is the one the vault describes, not that it
was converted from the bytes ``sha256`` names: keeping both in step is the
producer's part.

Dry run by default.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from qdrant_client import models

from .core import FatalRunError, SourceItem


def parse_doc_ids(value: str) -> list[str]:
    """``--doc-ids``: a comma list, or ``@FILE`` with one doc_id per line (blank
    lines and ``#`` comments ignored). Duplicates are kept once, in their first
    place. ``ValueError`` for an empty list, an unreadable file, or a line of
    the file holding a comma."""
    text = value.strip()
    if text.startswith("@"):
        path = Path(text[1:]).expanduser()
        if not text[1:].strip():
            raise ValueError("--doc-ids @FILE names no file")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError(f"--doc-ids: cannot read {path}: {exc.strerror or exc}") from exc
        ids = []
        for number, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "," in line:
                raise ValueError(f"--doc-ids {path}:{number}: one doc_id per line, got {line!r}")
            ids.append(line)
    else:
        ids = [part.strip() for part in text.split(",") if part.strip()]
    if not ids:
        raise ValueError("--doc-ids names no doc_id")
    return list(dict.fromkeys(ids))


# ---------------------------------------------------------------------------
# Planning: every check before any write
# ---------------------------------------------------------------------------
LEDGER_SQL = ("SELECT doc_id, chunk_count FROM rag_ingestions WHERE collection = %(collection)s "
              "AND corpus = %(corpus)s AND doc_id = ANY(%(doc_ids)s)")
OTHER_CORPUS_SQL = ("SELECT DISTINCT doc_id FROM rag_ingestions WHERE collection = %(collection)s "
                    "AND corpus <> %(corpus)s AND doc_id = ANY(%(doc_ids)s)")
DOCUMENTS_SQL = ("SELECT doc_id, deleted_at FROM documents WHERE corpus = %(corpus)s "
                 "AND doc_id = ANY(%(doc_ids)s)")

#: Points read per scroll request.
PAGE_SIZE = 1024


class ReembedRefused(ValueError):
    """The run is refused before any write (exit 2), for a reason it names."""


class ReembedStopped(FatalRunError):
    """The first failure of a ``--write`` run: it ends there, the documents before
    it re-embedded, the ones after it untouched."""


class StaleCheckError(FatalRunError):
    """Before deleting a document's old points: its points with the run's
    ``ingestion_date`` are not as many as the chunks just written (the engine
    stored another date string, or a point is missing). Nothing is deleted."""


class FileChangedError(FatalRunError):
    """A document's file no longer hashes to the vault's hash (it changed, or cannot
    be read, since the run was planned). Found right before the write: the run
    stops, that document and the ones after it untouched. Found right after it:
    the run stops before any old point of it is deleted, and it is not recorded
    (``written-unchecked``)."""


class EmptyReprintError(FatalRunError):
    """A document recorded with chunks gave none this time (no text): the run
    stops before anything of it is deleted; its old points and row stay."""


@dataclass
class Target:
    doc_id: str
    chunk_count: int | None
    points_before: int
    item: SourceItem | None = None
    refusal: str = ""
    file_sha256: str | None = None


#: The block size the file is read in to hash it.
HASH_BLOCK = 1 << 20


def file_sha256(path) -> str:
    """The sha256 (lowercase hex) of the file at ``path``, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def vault_file_hash(item: SourceItem) -> tuple[str, str] | None:
    """``(key, hash)``: the vault's hash of the file at ``item.path``: the row's
    ``local_sha256`` when set (``SourceItem.local_sha256``, read from the row
    before the drop-list; else the payload's), else ``sha256``; ``None`` when
    neither is. Compared without case or surrounding spaces."""
    payload = item.payload or {}
    for key, value in (("local_sha256", item.local_sha256),
                       ("local_sha256", payload.get("local_sha256")),
                       ("sha256", payload.get("sha256"))):
        if value is not None and str(value).strip():
            return key, str(value).strip().lower()
    return None


def hash_mismatch(item: SourceItem, found: str) -> str:
    """Why the file (hash ``found``) is not the version the vault knows, or ``""``."""
    expected = vault_file_hash(item)
    if expected is None or found == expected[1]:
        return ""
    key, value = expected
    why = f"file {item.path} hashes to {found}, the vault's {key} is {value}: "
    if key == "sha256":
        why += ("a file converted from what was fetched (its sha256 is the fetched "
                "bytes') needs its own hash in the local_sha256 extra; otherwise ")
    return why + ("this copy and the vault's version differ (sync the corpus or the "
                  "vault, then run again)")


def _query(conn, sql: str, params: dict) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def _point_corpora(store, collection: str, doc_ids: Sequence[str]) -> dict[str, list]:
    """{doc_id: [the corpus value of each point]} (``None`` for a point without it)."""
    found: dict[str, list] = {}
    selector = models.Filter(must=[models.FieldCondition(
        key="doc_id", match=models.MatchAny(any=list(doc_ids)))])
    offset = None
    while True:
        points, offset = store.client.scroll(
            collection_name=collection, scroll_filter=selector, limit=PAGE_SIZE,
            offset=offset, with_payload=["doc_id", "corpus"], with_vectors=False)
        for point in points:
            payload = point.payload or {}
            found.setdefault(payload.get("doc_id"), []).append(payload.get("corpus") or None)
        if offset is None:
            return found


def plan_targets(conn, store, *, corpus: str, collection: str, doc_ids: Sequence[str],
                 iter_items=None, supported_mimes=None) -> list[Target]:
    """One :class:`Target` per doc_id, in order, ``refusal`` set when it cannot be
    re-embedded (nothing is written here). Raises :class:`ReembedRefused` for a
    collection that does not exist. ``iter_items`` is
    ``sources.vault.iter_items`` (injectable)."""
    if iter_items is None:
        from .sources.vault import iter_items
    if not store.client.collection_exists(collection):
        raise ReembedRefused(f"collection {collection!r} does not exist in this Qdrant "
                             "(reembed never creates one)")
    params = {"collection": collection, "corpus": corpus, "doc_ids": list(doc_ids)}
    recorded = dict(_query(conn, LEDGER_SQL, params))
    elsewhere = {row[0] for row in _query(conn, OTHER_CORPUS_SQL, params)}
    documents = dict(_query(conn, DOCUMENTS_SQL, params))
    refused_paths: list[str] = []
    items = {item.doc_id: item for item in iter_items(
        conn, corpus, collection, refused=refused_paths, doc_ids=list(doc_ids), recorded=True,
        supported_mimes=supported_mimes)}
    conn.rollback()
    corpora = _point_corpora(store, collection, doc_ids)

    targets = []
    for doc_id in doc_ids:
        on_points = corpora.get(doc_id, [])
        target = Target(doc_id, recorded.get(doc_id), len(on_points), items.get(doc_id))
        if doc_id not in recorded:
            target.refusal = (f"recorded in {collection!r} under another corpus only"
                              if doc_id in elsewhere else
                              f"not recorded in {collection!r} for corpus {corpus!r}")
        elif doc_id in elsewhere:
            target.refusal = f"also recorded in {collection!r} under another corpus"
        elif doc_id not in documents:
            target.refusal = "no documents row"
        elif documents[doc_id] is not None:
            target.refusal = "deleted in the vault (deleted_at set)"
        elif doc_id in refused_paths:
            target.refusal = "local_path refused by the documents contract"
        elif target.item is None:
            target.refusal = "not selectable: a type the engine cannot read, or no local_path"
        elif not Path(target.item.path).is_file():
            target.refusal = f"file missing: {target.item.path}"
        elif any(c != corpus for c in on_points):
            target.refusal = "its doc_id has points of another corpus, or without corpus"
        else:
            try:
                target.file_sha256 = file_sha256(target.item.path)
            except OSError as exc:
                target.refusal = f"file unreadable: {target.item.path}: {exc.strerror or exc}"
            else:
                target.refusal = hash_mismatch(target.item, target.file_sha256)
        targets.append(target)
    return targets


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def delete_stale_points(store, collection: str, doc_id: str, corpus: str,
                        keep_date: str, *, expected: int) -> int:
    """Delete the points of ``doc_id`` and ``corpus`` whose ``ingestion_date`` is not
    ``keep_date`` (an earlier ingestion's); returns how many. Read by a filter on
    both keys, deleted by id. Raises :class:`StaleCheckError`, deleting nothing,
    when the points carrying ``keep_date`` are not ``expected`` (the chunks the
    ingestion just wrote)."""
    selector = models.Filter(must=[
        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
        models.FieldCondition(key="corpus", match=models.MatchValue(value=corpus)),
    ])
    stale = []
    kept = 0
    offset = None
    while True:
        points, offset = store.client.scroll(
            collection_name=collection, scroll_filter=selector, limit=PAGE_SIZE,
            offset=offset, with_payload=["ingestion_date"], with_vectors=False)
        for p in points:
            if (p.payload or {}).get("ingestion_date") == keep_date:
                kept += 1
            else:
                stale.append(p.id)
        if offset is None:
            break
    if kept != expected:
        raise StaleCheckError(
            f"document {doc_id!r}: {kept} point(s) carry this run's ingestion_date "
            f"{keep_date!r}, {expected} chunk(s) were written: no old point deleted")
    if stale:
        store.client.delete(collection_name=collection,
                            points_selector=models.PointIdsList(points=stale), wait=True)
    return len(stale)


@dataclass
class Row:
    doc_id: str
    ledger_chunk_count: int | None
    points_before: int
    chunks_after: int | None = None
    stale_deleted: int | None = None
    status: str = "not-reached"
    note: str = ""
    file_sha256: str | None = None


class ReembedLedger:
    """The ledger ``core.run_ingest`` records with during a ``reembed`` run. No
    document is "already done" (every one is written again). ``mark`` deletes
    the document's points of an earlier ingestion, then records it through the
    real ledger: after the upsert, before the record, so ``rag_ingestions ⊆
    Qdrant`` holds at every point."""

    def __init__(self, inner, store, *, collection: str, corpus: str, ingestion_date: str,
                 rows: dict, items: dict, delete=delete_stale_points):
        self._items = items
        self._inner = inner
        self._store = store
        self._collection = collection
        self._corpus = corpus
        self._date = ingestion_date
        self._rows = rows
        self._delete = delete

    def __contains__(self, doc_id: str) -> bool:
        return False

    def __len__(self) -> int:
        return 0

    def mark(self, doc_id: str, chunks: int, payload=None) -> None:
        row = self._rows[doc_id]
        row.chunks_after = chunks
        # The file the engine just read must still be the one checked before
        # the write: else the points may hold other text under the vault's hash.
        # Checked first, so a file swapped for one without text reads as a change.
        found, why = _file_check(self._items[doc_id], row.file_sha256)
        if why:
            row.file_sha256 = found
            if chunks == 0:
                row.status = "stopped-file-changed"
                row.note = f"nothing written: {why}"
            else:
                row.status = "written-unchecked"
                row.note = (f"written, no old point deleted, not recorded (until a rerun the "
                            f"collection may serve the changed text under the vault's hash): "
                            f"{why}")
            raise FileChangedError(f"document {doc_id!r}: {why}; the run stops here (no old "
                                   "point deleted, not recorded)")
        # No chunk this time, while the document had some (by its ledger row or
        # by its points, a row recorded 0 or NULL can still have points):
        # deleting the "stale" points would remove it. Stop instead.
        if chunks == 0 and (row.points_before > 0 or (row.ledger_chunk_count or 0) > 0):
            row.status = "stopped-empty"
            raise EmptyReprintError(
                f"document {doc_id!r} gave no chunk this time (it had "
                f"{row.ledger_chunk_count} recorded, {row.points_before} point(s)): the run "
                "stops, its old points and ledger row are kept")
        # Written, not checked yet: what the row says if the check or an
        # interrupt stops the run here (progress_stop overwrites it on success).
        row.status = "written-unchecked"
        row.stale_deleted = self._delete(self._store, self._collection, doc_id, self._corpus,
                                         self._date, expected=chunks)
        try:
            self._inner.mark(doc_id, chunks, payload=payload)
        except Exception as exc:
            row.status = "not-recorded"
            row.note = f"written, old points deleted, ledger row not written: {exc}"
            raise


CSV_COLUMNS = ("doc_id", "ledger_chunk_count", "points_before", "chunks_after",
               "stale_deleted", "status", "note", "file_sha256")


def write_csv(path: Path, rows: Sequence[Row]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: "" if getattr(r, k) is None else getattr(r, k)
                             for k in CSV_COLUMNS})


def default_csv_path(state_dir: Path, collection: str) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return Path(state_dir) / f"reembed-{collection}-{stamp}.csv"


def progress_stop(rows: dict, on_progress=None):
    """``run_ingest``'s ``on_progress``: records each document's status and ends
    the run (:class:`ReembedStopped`) on any status but ``ingested`` /
    ``empty``."""
    def progress(stats, item, status):
        row = rows[item.doc_id]
        if status in ("ingested", "empty"):
            row.status = "reembedded" if status == "ingested" else "empty"
        else:
            detail = stats.errors[-1][1] if status == "error" and stats.errors else status
            if row.status != "not-recorded":  # keep what mark said
                row.status = "failed"
                row.note = detail
            if on_progress is not None:
                on_progress(stats, item, status)
            raise ReembedStopped(f"document {item.doc_id!r}: {detail}; the run stops here "
                                 "(the documents after it are untouched)")
        if on_progress is not None:
            on_progress(stats, item, status)
    return progress


def _file_check(item: SourceItem, before: str | None) -> tuple[str | None, str]:
    """``(hash, why)``: the file hashed now, and why it may not be (or stay) written:
    unreadable, not the vault's version, or changed since it hashed to ``before``;
    ``why`` is ``""`` when it may."""
    try:
        found = file_sha256(item.path)
    except OSError as exc:
        return None, f"file unreadable: {item.path}: {exc.strerror or exc}"
    if before is not None and found != before:
        return found, f"file {item.path} hashes to {found}, {before} when checked before"
    return found, hash_mismatch(item, found)


def checked_items(targets: Sequence[Target], rows: dict):
    """The targets' items, each one's file hashed again right before it is handed
    to the ingestion: one that changed since planning, or cannot be read, raises
    :class:`FileChangedError` there (its row ``stopped-file-changed``)."""
    for t in targets:
        found, why = _file_check(t.item, t.file_sha256)
        row = rows[t.doc_id]
        row.file_sha256 = found
        if why:
            row.status = "stopped-file-changed"
            row.note = why
            raise FileChangedError(f"document {t.doc_id!r}: {why}; the run stops here (it "
                                   "and the documents after it are untouched)")
        yield t.item


def run_reembed(targets: Sequence[Target], *, inner_ledger, store, collection: str, corpus: str,
                ingestion_date: str, settings=None, embedder=None, guard=None, check_store=None,
                on_target=None, on_progress=None, delete=delete_stale_points,
                ocr: str = "auto"):
    """Re-embed ``targets`` (all accepted by :func:`plan_targets`) through
    ``core.run_ingest``; returns ``(stats, rows)``, ``rows`` a ``{doc_id: Row}``.
    ``inner_ledger`` is the real ledger (``vault.VaultLedger``). An exception
    that ends the run carries ``ingest_stats`` (``core.run_ingest``) and
    ``reembed_rows``."""
    from .core import run_ingest

    refused = [t.doc_id for t in targets if t.refusal or t.item is None]
    if refused:
        raise ValueError(f"refused doc_ids cannot be re-embedded: {', '.join(refused[:10])}")
    rows = {t.doc_id: Row(t.doc_id, t.chunk_count, t.points_before,
                          file_sha256=t.file_sha256) for t in targets}
    ledger = ReembedLedger(inner_ledger, store, collection=collection, corpus=corpus,
                           ingestion_date=ingestion_date, rows=rows,
                           items={t.doc_id: t.item for t in targets}, delete=delete)
    try:
        stats = run_ingest(
            checked_items(targets, rows), collection=collection, ledger=ledger, store=store,
            ocr=ocr,
            embedder=embedder, settings=settings, guard=guard, check_store=check_store,
            on_target=on_target, on_progress=progress_stop(rows, on_progress),
            ingestion_date=ingestion_date)
    except BaseException as exc:  # a KeyboardInterrupt too: the caller writes the CSV
        exc.reembed_rows = rows
        raise
    return stats, rows
