"""The plan, embed and load stages of the company filings (Markdown cut by section).

A company filing (doc type ``A1``, company-corpus 0.6.0) is a Markdown file and a sidecar
listing its sections. It goes into the hybrid collection (``company-e5b-v2``: named dense and
sparse BM25 vectors) in three resumable stages, so that the compute can run on a host that
reaches neither the vault nor Qdrant:

1. :func:`plan_work` selects from the vault what the collection has not ingested (the vault
   source's anti-join, Markdown only, by doc type and year) and gives the work list
   (:class:`WorkItem`, written as JSON Lines by :func:`write_work`). Paths are relative to the
   corpus data root, so the list travels with the files.
2. :func:`embed_work` chunks each filing section by section, runs the coverage gate, embeds it
   (dense and sparse) and writes **one spool file per filing**
   (``rag_engine.spool.write_spool``). It needs the Markdown, the sidecars and the work list
   only: no vault, no Qdrant. A filing whose spool exists and reads cleanly, for the same model,
   chunking and sparse parameters and the same payload (:func:`payload_differences`), is skipped;
   a spool that fails to read (a killed process) or was made with another of these is rewritten.
   A filing the coverage gate refuses
   (``rag_engine.coverage.CoverageError``) gets no spool and is counted apart
   (``docs_refused_coverage``), named.
3. :func:`load_work` upserts each spool (``rag_engine.spool.load_spool``), then records the
   filing in the ledger, then deletes the spool (unless ``keep_spool``). Any exception from the
   load means **not loaded**: no ledger record, the spool is kept, the next run loads it again
   (point ids are deterministic: idempotent). A filing already in the ledger is skipped.

**One spool per doc_id** (``<spool_dir>/<doc_id>.npz``) is a hard contract of ``load_spool``: a
second spool of a doc_id replaces the first, and a spool with no point deletes the filing's
points from the collection.

**The collection records what its vectors depend on** (:class:`CollectionIdentity`: the dense
model and revision, the chunking profile, the BM25 parameters), in the Qdrant collection's own
metadata under :data:`IDENTITY_METADATA_KEY`. The first load records it, from the load host's
settings, once a spool matches it; every spool is then loaded only if its identity is the
recorded one (``load_spool(expected=...)``): a spool encoded with other BM25 parameters
(``RAG_ENGINE_SPARSE_AVG_LEN`` set differently on the embedding host, say) is refused, never
mixed in. A collection that holds points but records no identity is refused whole.

:func:`run_pipeline` chains the three on one host (``vault --corpus company --pipeline``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_engine.chunking import ChunkingOptions
from rag_engine.config import Settings
from rag_engine.coverage import CoverageError
from rag_engine.schema import DERIVED_KEYS, RESERVED_KEYS
from rag_engine.sections import Section, section_points
from rag_engine.spool import SpoolError, load_spool, read_spool, write_spool
from rag_engine.store import CollectionLayout, QdrantAuthError

from .core import FatalRunError, prepare_collection, source_label
from .payload import row_to_payload
from .routing import (
    EMBEDDING_VERSION,
    BadLocalPath,
    check_local_path,
    is_skipped_section,
    join_local_path,
    skipped_exhibit_types,
)

# ---------------------------------------------------------------------------
# Settings (each a documented parameter: README, .env.example)
# ---------------------------------------------------------------------------
#: Lines of a section the chunks may lose before the coverage gate refuses the filing.
MAX_MISSING_LINES_ENV = "DATA_ORCHESTRATOR_COVERAGE_MAX_MISSING_LINES"
DEFAULT_MAX_MISSING_LINES = 0
#: Whether lines of digits only (numeric table rows, page numbers) are checked too.
CHECK_DIGIT_LINES_ENV = "DATA_ORCHESTRATOR_COVERAGE_CHECK_DIGIT_LINES"
DEFAULT_CHECK_DIGIT_LINES = True
#: Whether load keeps a spool once it is loaded and recorded (``--keep-spool`` too).
KEEP_SPOOL_ENV = "DATA_ORCHESTRATOR_KEEP_SPOOL"
DEFAULT_KEEP_SPOOL = False

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


@dataclass(frozen=True)
class StageSettings:
    """The settings of the company stages (:func:`stage_settings`)."""

    max_missing_lines: int = DEFAULT_MAX_MISSING_LINES
    check_digit_lines: bool = DEFAULT_CHECK_DIGIT_LINES
    keep_spool: bool = DEFAULT_KEEP_SPOOL
    skipped_exhibit_types: tuple[str, ...] = ()


def _flag(environ: Mapping[str, str], name: str, default: bool) -> bool:
    raw = environ.get(name)
    if raw is None or not raw.strip():
        return default
    text = raw.strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"{name}={raw!r} is not true or false (1/0, true/false, yes/no, on/off)")


def stage_settings(environ: Mapping[str, str] | None = None) -> StageSettings:
    """The settings of the stages, read from ``environ`` (default: the process environment).

    - ``DATA_ORCHESTRATOR_COVERAGE_MAX_MISSING_LINES``: a whole number >= 0, default 0 (the
      ``coverage_max_missing_lines`` of the spec: any missing line refuses the filing);
    - ``DATA_ORCHESTRATOR_COVERAGE_CHECK_DIGIT_LINES``: true/false, default true (lines of
      digits without a letter are checked too);
    - ``DATA_ORCHESTRATOR_KEEP_SPOOL``: true/false, default false;
    - ``DATA_ORCHESTRATOR_SKIP_EXHIBIT_TYPES`` (``routing.skipped_exhibit_types``).

    Unset or blank is the default. Raises ``ValueError`` naming the variable on a bad value
    (the CLI: exit 2, before any work).
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(MAX_MISSING_LINES_ENV)
    if raw is None or not raw.strip():
        max_missing = DEFAULT_MAX_MISSING_LINES
    else:
        text = raw.strip()
        if not (text.isascii() and text.isdigit()):
            raise ValueError(f"{MAX_MISSING_LINES_ENV}={raw!r} is not a whole number >= 0")
        max_missing = int(text)
    return StageSettings(
        max_missing_lines=max_missing,
        check_digit_lines=_flag(environ, CHECK_DIGIT_LINES_ENV, DEFAULT_CHECK_DIGIT_LINES),
        keep_spool=_flag(environ, KEEP_SPOOL_ENV, DEFAULT_KEEP_SPOOL),
        skipped_exhibit_types=skipped_exhibit_types(environ),
    )


#: The label of :func:`production_chunking`: the v2 profile and its one override. It is what
#: the identity, the spools and ``rag_ingestions.embedding_version`` record as the chunking.
#: The label of the production cut, recorded by the identity, the spools and the ledger. It names
#: every choice that changes the cut away from the engine's plain ``v2``: a new cut gets a new label,
#: so spools or collections of two cuts never mix (rag-engine 0.3.1 added the years row repeated
#: alone; tests/test_stages.py pins every field of the cut under this label).
PRODUCTION_CHUNKING = "v2+min_words=0+year_row_alone"


def production_chunking() -> ChunkingOptions:
    """The chunking profile of the company filings: v2 (rag-engine 0.3.1, years row repeated
    alone when a table head does not fit) with ``min_chunk_word_count=0``, labelled
    :data:`PRODUCTION_CHUNKING` (the label changes nothing in the cut).

    Plain v2 drops every chunk under 15 words, so a short Item ("Item 4. Mine Safety
    Disclosures — Not applicable.") gives no chunk and the coverage gate refuses the whole
    10-K: every real filing would be refused (ruling, Task 19).
    """
    return dataclasses.replace(ChunkingOptions.v2(), min_chunk_word_count=0,
                               version=PRODUCTION_CHUNKING)


# ---------------------------------------------------------------------------
# Identity of a collection
# ---------------------------------------------------------------------------
#: The key of the Qdrant collection metadata holding its :class:`CollectionIdentity`.
IDENTITY_METADATA_KEY = "data_orchestrator_identity"
_COMMIT = re.compile(r"[0-9a-f]{40}")


class CollectionIdentityError(FatalRunError):
    """The collection does not record, or does not record the same, model, chunking and
    sparse parameters as this run: nothing is written."""


class UnpinnedModelError(ValueError):
    """The dense model's revision is not a commit (a branch name, or none): it cannot define a
    collection. A configuration error: the CLI exits 2 before any work."""


def is_commit(revision: Any) -> bool:
    """Whether ``revision`` is a full git commit sha (40 lowercase hex digits)."""
    return isinstance(revision, str) and _COMMIT.fullmatch(revision) is not None


def _unpinned(model: str, revision: Any) -> UnpinnedModelError:
    return UnpinnedModelError(
        f"dense model {model!r}: revision {revision!r} is not a 40-hex commit; a branch name or "
        "no revision must not define a collection (the engine pins the models of "
        "rag_engine.embedding.ONNX_MODELS; use one of them)")


def embedder_revision(embedder) -> str:
    """The revision ``embedder`` was loaded at (its ``model_revision``, the one the engine
    requested), checked to be a commit; :class:`UnpinnedModelError` otherwise."""
    revision = getattr(embedder, "model_revision", None)
    if not is_commit(revision):
        raise _unpinned(getattr(embedder, "model_name", "?"), revision)
    return revision


@dataclass(frozen=True)
class CollectionIdentity:
    """What the vectors of a collection depend on; the ``expected`` of ``load_spool``."""

    model: str
    model_revision: str | None
    chunking: str
    sparse_parameters: dict | None

    def as_dict(self) -> dict:
        return {"model": self.model, "model_revision": self.model_revision,
                "chunking": self.chunking, "sparse_parameters": self.sparse_parameters}

    @classmethod
    def from_dict(cls, data: Mapping) -> CollectionIdentity:
        return cls(model=data["model"], model_revision=data["model_revision"],
                   chunking=data["chunking"], sparse_parameters=data.get("sparse_parameters"))

    def differences(self, other: CollectionIdentity) -> list[str]:
        """``key: mine != other`` for each key that differs (a sparse parameter by name)."""
        out = []
        for key in ("model", "model_revision", "chunking"):
            if getattr(self, key) != getattr(other, key):
                out.append(f"{key}: {getattr(self, key)!r} != {getattr(other, key)!r}")
        mine, theirs = self.sparse_parameters or {}, other.sparse_parameters or {}
        if (self.sparse_parameters is None) != (other.sparse_parameters is None):
            out.append(f"sparse_parameters: {self.sparse_parameters!r} != {other.sparse_parameters!r}")
        else:
            for key in sorted(set(mine) | set(theirs)):
                if mine.get(key) != theirs.get(key):
                    out.append(f"sparse_parameters.{key}: {mine.get(key)!r} != {theirs.get(key)!r}")
        return out


def dense_model_revision(model_name: str) -> str | None:
    """The revision ``rag_engine.embedding.make_embedder`` requests for ``model_name`` on the
    torch backend, so the ``model_revision`` of the embedder an embed host loads, known here
    without loading it: the commit ``ONNX_MODELS`` pins for the model (compared without case)
    when the entry's files are in the model's own repository, else ``None`` (the Hub default
    branch: such a model cannot define a collection, :func:`require_pinned`)."""
    from rag_engine.embedding import ONNX_MODELS

    for name, known in ONNX_MODELS.items():
        if name.lower() == model_name.lower():
            if known.hf is None or known.hf.lower() == model_name.lower():
                return known.revision
            return None
    return None


def require_pinned(identity: CollectionIdentity) -> CollectionIdentity:
    """``identity`` when its dense revision is a commit; :class:`UnpinnedModelError` else."""
    if not is_commit(identity.model_revision):
        raise _unpinned(identity.model, identity.model_revision)
    return identity


def sparse_parameters(settings: Settings) -> dict:
    """The parameters ``FastembedBm25.from_settings(settings).parameters`` reports, read from
    the settings without loading fastembed (the load host needs no encoder)."""
    return {
        "model": settings.sparse_model,
        "revision": settings.sparse_model_revision,
        "language": settings.sparse_language,
        "k": float(settings.sparse_k),
        "b": float(settings.sparse_b),
        "avg_len": float(settings.sparse_avg_len),
        "token_max_length": int(settings.sparse_token_max_length),
    }


def settings_identity(settings: Settings, options: ChunkingOptions | None = None) -> CollectionIdentity:
    """The identity a run with ``settings`` (and the production chunking) writes: the dense
    revision is :func:`dense_model_revision` (``None`` for a model the engine does not pin;
    :func:`require_pinned` refuses it where an identity would be recorded)."""
    options = options or production_chunking()
    return CollectionIdentity(model=settings.model_name,
                              model_revision=dense_model_revision(settings.model_name),
                              chunking=options.version,
                              sparse_parameters=sparse_parameters(settings))


def model_cache_dir(settings: Settings) -> str:
    """Where the pinned model files are cached: ``RAG_ENGINE_MODEL_CACHE``
    (``settings.model_cache``), else fastembed's default (``FASTEMBED_CACHE_PATH``, else
    ``<temporary directory>/fastembed_cache``), the directory the BM25 encoder uses too."""
    import tempfile

    if settings.model_cache:
        return settings.model_cache
    return os.environ.get("FASTEMBED_CACHE_PATH") or os.path.join(tempfile.gettempdir(),
                                                                  "fastembed_cache")


def sparse_label(parameters: Mapping | None) -> str | None:
    """``<model>@<revision>`` of the sparse encoder (the ledger's ``sparse``)."""
    if not parameters:
        return None
    return f"{parameters['model']}@{parameters['revision']}"


def embedding_version(identity: CollectionIdentity) -> str:
    """The ``rag_ingestions.embedding_version`` of a filing loaded with ``identity``:
    ``e5-prefixes-v1+chunking-<version>+<sparse model>@<revision, 7 digits>``."""
    version = f"{EMBEDDING_VERSION}+chunking-{identity.chunking}"
    if identity.sparse_parameters:
        params = identity.sparse_parameters
        version += f"+{params['model']}@{str(params['revision'])[:7]}"
    return version


def recorded_identity(store, collection: str) -> CollectionIdentity | None:
    """The identity ``collection`` records, ``None`` when it records none (or does not exist)."""
    client = store.client
    if not client.collection_exists(collection):
        return None
    metadata = client.get_collection(collection).config.metadata or {}
    data = metadata.get(IDENTITY_METADATA_KEY)
    if not data:
        return None
    return CollectionIdentity.from_dict(data)


def record_identity(store, collection: str, identity: CollectionIdentity) -> None:
    """Record ``identity`` in the metadata of ``collection`` (other keys are kept).
    :class:`CollectionIdentityError` when its dense revision is not a commit."""
    try:
        require_pinned(identity)
    except UnpinnedModelError as exc:
        raise CollectionIdentityError(f"collection {collection!r}: not recorded: {exc}") from exc
    store.client.update_collection(collection, metadata={IDENTITY_METADATA_KEY: identity.as_dict()})


def target_identity(store, collection: str, identity: CollectionIdentity) -> CollectionIdentity:
    """The identity the spools of ``collection`` must have: the recorded one once the
    collection holds points; ``identity`` (this run's) when the collection does not exist or
    is empty, whatever it records (a first load that failed after recording leaves an empty
    collection with an identity: corrected settings may record theirs). A collection that
    holds points but records no identity raises :class:`CollectionIdentityError`."""
    if not store.client.collection_exists(collection):
        return identity
    recorded = recorded_identity(store, collection)
    count = store.count(collection)
    if recorded is None and count:
        raise CollectionIdentityError(
            f"collection {collection!r} holds {count} point(s) but no recorded identity "
            f"(model, chunking, sparse parameters; metadata key {IDENTITY_METADATA_KEY!r}): "
            "its vectors cannot be checked against the spools; use another --collection")
    return recorded if recorded is not None and count else identity


def check_identity(store, collection: str, identity: CollectionIdentity) -> None:
    """Raise :class:`CollectionIdentityError` when ``collection`` holds points and records
    another identity than ``identity`` (:func:`target_identity`). No collection, or an empty
    one, passes."""
    recorded = target_identity(store, collection, identity)
    if recorded == identity:
        return
    raise CollectionIdentityError(
        f"collection {collection!r} records other vector parameters than this run's settings "
        f"({'; '.join(recorded.differences(identity))}, recorded != this run): set the same "
        "settings (RAG_ENGINE_MODEL, RAG_ENGINE_SPARSE_*) or use another --collection")


# ---------------------------------------------------------------------------
# Work list
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WorkItem:
    """One filing to embed and load.

    ``local_path`` (the ``.md``) and ``sections_path`` (its sidecar) are relative to the corpus
    data root; ``payload`` is the metadata every point carries (the vault row's, as the vault
    source builds it); ``title`` is the chunks' title (:func:`filing_title`); ``collection`` is
    the one the filing was selected for (``None``: a work list written before this field).
    """

    doc_id: str
    local_path: str
    sections_path: str
    payload: dict
    title: str
    collection: str | None = None

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: Mapping) -> WorkItem:
        missing = [f.name for f in dataclasses.fields(cls)
                   if f.name not in data and f.default is dataclasses.MISSING]
        if missing:
            raise ValueError(f"missing {', '.join(missing)}")
        item = cls(**{f.name: data[f.name] for f in dataclasses.fields(cls) if f.name in data})
        for name in ("doc_id", "local_path", "sections_path", "title"):
            if not isinstance(getattr(item, name), str) or not getattr(item, name).strip():
                raise ValueError(f"{name} must be a non-blank string")
        if item.collection is not None and not (isinstance(item.collection, str)
                                                and item.collection.strip()):
            raise ValueError("collection must be a non-blank string, or absent")
        if not isinstance(item.payload, dict):
            raise ValueError("payload must be an object")
        return item


def filing_title(company: str, form: str, period_of_report: str | None,
                 filed: str | None) -> str:
    """The title of a filing's chunks, the MCP format (ruling R40), ISO dates:
    ``<company> <form> for the period ended <period>, filed <filed>``; a missing date leaves its
    clause out (``<company> <form>, filed <filed>`` without a period)."""
    title = f"{company} {form}"
    if period_of_report:
        title += f" for the period ended {period_of_report}"
    if filed:
        title += f", filed {filed}"
    return title


def filing_title_of(payload: Mapping) -> str:
    """:func:`filing_title` from the payload fields of a company filing: ``company``,
    ``sec_form``, ``period_of_report`` and ``date`` (the filing date). ``ValueError`` naming the
    field when ``company`` or ``sec_form`` is missing or blank."""
    values = {}
    for key in ("company", "sec_form"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"no {key} in the payload: the filing has no title")
        values[key] = value.strip()
    period = payload.get("period_of_report") or None
    filed = payload.get("date") or None
    return filing_title(values["company"], values["sec_form"], period, filed)


def row_to_work_item(row: Mapping, corpus: str, collection: str | None = None) -> WorkItem:
    """The work item of one vault selection row, selected for ``collection``; ``ValueError``
    (``BadLocalPath`` included) saying why when it cannot be planned."""
    local_path = (row.get("local_path") or "").rstrip(" \t\r\n")
    check_local_path(corpus, local_path)
    extra = row.get("extra") or {}
    sections_path = extra.get("sections_path")
    if not isinstance(sections_path, str) or not sections_path.strip():
        raise ValueError("no sections_path (the sidecar) in the row's extra")
    check_local_path(corpus, sections_path, field="sections_path")
    payload, _dropped = row_to_payload(row)
    return WorkItem(doc_id=row["doc_id"], local_path=local_path, sections_path=sections_path,
                    payload=payload, title=filing_title_of(payload), collection=collection)


#: The vault selection of the stages: the Markdown filings only.
MARKDOWN_MIMES: tuple[str, ...] = ("text/markdown",)


def plan_work(conn, *, corpus: str, collection: str, doc_types: Sequence[str],
              year_min: int | None, year_max: int | None, limit: int | None,
              refused: list | None = None) -> list[WorkItem]:
    """The filings of ``corpus`` that ``collection`` has not ingested, as work items.

    The vault source's selection (``sources.vault.build_selection_sql``: the anti-join against
    ``rag_ingestions`` for ``collection``), restricted to ``doc_types``, the year window and the
    Markdown rows (``text/markdown``), in ``doc_id`` order; at most ``limit`` items. A row that
    cannot be planned (a ``local_path`` or ``sections_path`` the documents contract refuses, no
    ``sections_path``, no ``company`` or ``sec_form``) is left out and appended to ``refused``
    as ``(doc_id, reason)``.
    """
    from .sources.vault import build_selection_sql

    sql, params = build_selection_sql(corpus, collection, supported_mimes=MARKDOWN_MIMES,
                                      doctypes=list(doc_types), year_min=year_min,
                                      year_max=year_max)
    refused = [] if refused is None else refused
    work: list[WorkItem] = []
    with conn.cursor() as cur:
        cur.execute(sql, params)
        columns = [d[0] for d in cur.description]
        for raw in cur:
            row = dict(zip(columns, raw))
            try:
                work.append(row_to_work_item(row, corpus, collection))
            except (ValueError, BadLocalPath) as exc:
                refused.append((row["doc_id"], str(exc)))
                continue
            if limit is not None and len(work) >= limit:
                break
    return work


def write_work(path: str | os.PathLike, items: Iterable[WorkItem]) -> int:
    """Write the work list as JSON Lines (one item a line), atomically; returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(item.to_json() + "\n")
            n += 1
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return n


def read_work(path: str | os.PathLike) -> list[WorkItem]:
    """The work list of ``path``; ``ValueError`` naming the line of a bad entry."""
    items = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                items.append(WorkItem.from_dict(json.loads(line)))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"work list {path}, line {number}: {exc}") from exc
    return items


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
@dataclass
class StageStats:
    """What a stage did, filing by filing.

    ``docs_done``: spooled (embed) or loaded and recorded (load), with at least one chunk;
    ``docs_empty``: the same with no chunk (every section skipped or empty); ``docs_skipped``:
    already spooled (embed) or already in the ledger (load); ``docs_failed``: an error, named
    in ``errors``; ``docs_refused_coverage``: refused by the coverage gate (embed), named in
    ``refused_coverage``, never a failure of the stage; ``docs_no_spool`` (load): no spool to
    load (not embedded, or refused by the gate); ``spools_rewritten`` (embed): an unreadable
    or stale spool written again; ``spools_removed`` (embed): a spool that did not match,
    removed because its filing failed or was refused by the gate (load must not pick it up).
    ``coverage_lines`` / ``coverage_missing``: the coverage
    result summed over the filings spooled or loaded.
    """

    docs_seen: int = 0
    docs_done: int = 0
    docs_empty: int = 0
    docs_skipped: int = 0
    docs_failed: int = 0
    docs_refused_coverage: int = 0
    docs_no_spool: int = 0
    spools_rewritten: int = 0
    spools_removed: int = 0
    chunks: int = 0
    coverage_lines: int = 0
    coverage_missing: int = 0
    errors: list = field(default_factory=list)
    refused_coverage: list = field(default_factory=list)
    #: embed: the file every refusal of this run was written to, whole
    #: (:data:`COVERAGE_REFUSALS_FILE`); ``None`` without a refusal.
    refused_coverage_file: str | None = None
    #: embed: ``(doc_id, error)`` of a refusal that could not be written to that file
    #: (reported, never a failure: the refusal is counted all the same).
    refusals_not_written: list = field(default_factory=list)
    by_source: dict = field(default_factory=dict)
    #: embed: ``{BM25 terms of a chunk: chunks}`` over the spools written or kept
    #: (:func:`bm25_term_count`), the measure ``RAG_ENGINE_SPARSE_AVG_LEN`` is set from.
    bm25_terms: dict = field(default_factory=dict)
    #: load: ``(doc_id, error)`` of a spool that could not be deleted once its filing was
    #: loaded and recorded (reported, never a failure: the filing is in).
    spools_not_removed: list = field(default_factory=list)

    @property
    def bm25_chunks(self) -> int:
        """The chunks whose BM25 term count was measured."""
        return sum(self.bm25_terms.values())

    @property
    def bm25_terms_mean(self) -> float | None:
        """The mean BM25 term count of a chunk (``None`` before any chunk)."""
        n = self.bm25_chunks
        return sum(t * c for t, c in self.bm25_terms.items()) / n if n else None

    @property
    def bm25_terms_median(self) -> float | None:
        """The median BM25 term count of a chunk (the mean of the two middle ones for an even
        count; ``None`` before any chunk)."""
        n = self.bm25_chunks
        if not n:
            return None
        wanted = sorted({(n - 1) // 2, n // 2})
        found, seen = [], 0
        for terms in sorted(self.bm25_terms):
            seen += self.bm25_terms[terms]
            while wanted and wanted[0] < seen:
                found.append(terms)
                wanted.pop(0)
        return found[0] if len(found) == 1 else (found[0] + found[1]) / 2

    def measure_bm25(self, points, parameters: Mapping | None) -> None:
        """Add the BM25 term count of each of ``points``' sparse vectors (those it can read)."""
        for vector in points.sparse:
            terms = bm25_term_count(vector.indices, vector.values, parameters)
            if terms is not None:
                self.bm25_terms[terms] = self.bm25_terms.get(terms, 0) + 1

    def bump(self, payload: Mapping, *, new: int = 0, failed: int = 0) -> None:
        """Per-source counters, the shape of the run report's ``sources[]``."""
        entry = self.by_source.setdefault(source_label(dict(payload)),
                                          {"docs_seen": 0, "docs_new": 0, "docs_failed": 0})
        entry["docs_seen"] += 1
        entry["docs_new"] += new
        entry["docs_failed"] += failed


def bm25_term_count(indices: Sequence[int], values: Sequence[float],
                    parameters: Mapping | None) -> int | None:
    """The number of BM25 terms ``|d|`` of the passage a sparse vector was encoded from.

    fastembed's ``Qdrant/bm25`` gives each distinct term ``v = f (k + 1) / (f + D)``, with
    ``D = k (1 - b + b |d| / avg_len)`` and ``|d|`` the sum of the ``f``. So
    ``f = v D / (k + 1 - v)``; with ``S`` the sum of ``v / (k + 1 - v)``, ``|d| = D S`` gives
    ``|d| = k (1 - b) S / (1 - k b S / avg_len)``, read from the vector and the encoder's
    ``parameters`` (``k``, ``b``, ``avg_len``) alone. ``None`` when that cannot be read: no
    parameters, ``b`` of 1 (the length then cancels out), or weights no BM25 passage has."""
    if not parameters:
        return None
    try:
        k, b, avg_len = (float(parameters[key]) for key in ("k", "b", "avg_len"))
    except (KeyError, TypeError, ValueError):
        return None
    if not (k > 0 and 0 <= b < 1 and avg_len > 0):
        return None
    if len(indices) == 0:
        return 0
    total = 0.0
    for value in values:
        value = float(value)
        if not 0 < value < k + 1:
            return None
        total += value / (k + 1 - value)
    denominator = 1 - k * b * total / avg_len
    if denominator <= 0:
        return None
    return round(k * (1 - b) * total / denominator)


def _attach(exc: BaseException, stats: StageStats) -> None:
    try:
        exc.stage_stats = stats
    except Exception:  # noqa: BLE001 — never mask the failure itself
        pass


def interrupted_stage_stats(exc: BaseException) -> StageStats | None:
    """The statistics a stage accumulated before ``exc`` ended it, or ``None``."""
    stats = getattr(exc, "stage_stats", None)
    return stats if isinstance(stats, StageStats) else None


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------
_SAFE_DOC_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def spool_path(spool_dir: str | os.PathLike, doc_id: str) -> Path:
    """``<spool_dir>/<doc_id>.npz``: one spool per doc_id. ``ValueError`` for a doc_id that is
    not a plain file name (letters, digits, ``.``, ``_``, ``-``; not starting with a dot)."""
    if not isinstance(doc_id, str) or not _SAFE_DOC_ID.fullmatch(doc_id):
        raise ValueError(f"doc_id {doc_id!r} is not a plain file name: no spool can be named after it")
    return Path(spool_dir) / f"{doc_id}.npz"


#: The sidecar schema this module reads (company-corpus docs/FILINGS_MARKDOWN.md).
SIDECAR_SCHEMA = 1


def _source_urls(path: Path, data: Mapping) -> dict[str, str | None]:
    """``name -> url`` of the sidecar's ``sources`` inventory; an empty url (a part of a split
    complete submission, which has no URL of its own) is ``None``."""
    raw = data.get("sources") or []
    if not isinstance(raw, list):
        raise ValueError(f"sidecar {path}: sources is not a list")
    urls: dict[str, str | None] = {}
    for source in raw:
        if not isinstance(source, dict) or not isinstance(source.get("name"), str):
            raise ValueError(f"sidecar {path}: a source has no name")
        url = source.get("url")
        urls.setdefault(source["name"], url.strip() if isinstance(url, str) and url.strip()
                        else None)
    return urls


def _section_url(path: Path, raw: Mapping, urls: Mapping[str, str | None]) -> str | None:
    name = raw.get("source")
    if name is None:
        return None
    if name not in urls:
        raise ValueError(f"sidecar {path}: section {raw.get('name')!r} names the source {name!r}, "
                         "which is not in its sources")
    return urls[name]


def read_sections(path: Path, sha256: str | None = None) -> list[Section]:
    """The sections of a sidecar (``<doc_id>.sections.json``, schema 1); ``ValueError`` naming
    the file when it is not one, or when its bytes do not hash to ``sha256`` (the row's
    ``sections_sha256``, when it has one): a stale sidecar can tile the Markdown all the same.

    Each section's ``url`` is the ``url`` of its ``source`` in the sidecar's ``sources``
    inventory (``rag_engine.sections.Section.url``: the ``source_url`` of its points, spec
    5.9), so an exhibit cites its own document and an Item the primary document. A section
    without ``source``, or whose source has an empty url (a part of a split complete
    submission, before ~2001), has none: its points keep the row's ``source_url``. A
    ``source`` missing from ``sources`` is a ``ValueError``."""
    raw_bytes = path.read_bytes()
    if sha256 is not None:
        found = hashlib.sha256(raw_bytes).hexdigest()
        if found != str(sha256).lower():
            raise ValueError(f"sidecar {path}: its sha256 is {found}, the work item names {sha256} "
                             "(redone since plan? plan again)")
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"sidecar {path} is not JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != SIDECAR_SCHEMA:
        schema = data.get("schema") if isinstance(data, dict) else None
        raise ValueError(f"sidecar {path} has schema {schema!r}, expected {SIDECAR_SCHEMA}")
    raw = data.get("sections")
    if not isinstance(raw, list):
        raise ValueError(f"sidecar {path} has no list of sections")
    urls = _source_urls(path, data)
    try:
        return [Section(name=s["name"], kind=s["kind"], start=s["start"], end=s["end"],
                        url=_section_url(path, s, urls)) for s in raw]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"sidecar {path}: a section lacks name, kind, start or end ({exc})") from exc


class MarkdownChangedError(ValueError):
    """The Markdown read does not hash to the work item's ``sha256``."""


def _read_markdown(path: Path, sha256: str | None = None) -> str:
    """The Markdown at ``path``, decoded as is (the offsets of the sidecar count the file's own
    newlines). Given a ``sha256`` (the work item's), the bytes read must hash to it, else
    :class:`MarkdownChangedError` (a ``ValueError``): a copy converted again after plan, or a
    stale one, would give points whose payload ``sha256`` is not the hash of their text."""
    data = path.read_bytes()
    if sha256 is not None:
        found = hashlib.sha256(data).hexdigest()
        if found != str(sha256).lower():
            raise MarkdownChangedError(
                f"{path}: the Markdown's sha256 is {found}, the work item names {sha256} "
                "(converted again since plan? plan again)")
    return data.decode("utf-8")


#: The file, in the spool directory, that receives every coverage refusal of embed in full,
#: one JSON line each, appended run after run (the run report names a bounded few).
COVERAGE_REFUSALS_FILE = "coverage-refusals.jsonl"


def _write_coverage_refusal(spool_dir: Path, doc_id: str, exc: CoverageError,
                            run_started_at: str) -> None:
    """Append one refusal, whole: the doc_id, the section and every line the chunks lost, as
    rag-engine's ``CoverageError`` reports them (read defensively: ``missing``, ``section``)."""
    missing = [str(line) for line in (getattr(exc, "missing", None) or [])]
    record = {"run_started_at": run_started_at, "doc_id": doc_id,
              "section": getattr(exc, "section", None), "missing": len(missing),
              "missing_lines": missing, "message": str(exc)}
    with open(spool_dir / COVERAGE_REFUSALS_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _skip_predicate(skip: Sequence[str]) -> Callable[[Section], bool]:
    skip = tuple(skip)
    return lambda section: section.kind == "exhibit" and is_skipped_section(section.name, skip)


#: The payload keys never compared between a work item and its spool: the ones the engine
#: writes or derives itself, and ``source_url`` (a section's points carry its own document's).
_NOT_COMPARED = frozenset({*RESERVED_KEYS, *DERIVED_KEYS, "source_url"})


def payload_differences(item: WorkItem, points) -> list[str]:
    """The keys whose value on a point of the item's spool is not the item's, sorted: the row
    was corrected in the vault after the filing was embedded (a date, a name, the
    ``sha256`` of the Markdown, the ``sections_sha256`` of the sidecar, a key added or withdrawn).
    Neither the order of the keys nor a null in place of an absent key is a difference."""
    def compared(payload: Mapping) -> dict:
        return {k: v for k, v in payload.items() if v is not None and k not in _NOT_COMPARED}

    wanted = compared(item.payload)
    differ: set[str] = set()
    for payload in points.payloads:
        stored = compared(payload)
        if stored != wanted:
            differ.update(k for k in {*stored, *wanted} if stored.get(k) != wanted.get(k))
    return sorted(differ)


def _matching_spool(path: Path, expected: Mapping, item: WorkItem):
    """The points of the spool at ``path`` when it reads, its meta has ``expected``'s values
    and its points carry the item's payload (:func:`payload_differences`); else ``None``. A
    spool with no point carries no payload to compare: it does not match (rewriting it is
    cheap: nothing to encode)."""
    try:
        points, meta = read_spool(path)
    except SpoolError:
        return None
    if not all(meta.get(key) == value for key, value in expected.items()):
        return None
    if not points.payloads or payload_differences(item, points):
        return None
    return points


def _remove_stale_spool(path: Path, doc_id: str, stats: StageStats) -> str:
    """Remove the spool of a filing that failed or was refused (it did not match), counted in
    ``stats.spools_removed``; ``""``. An ``OSError`` is not counted and never ends the run: it
    is printed on stderr and returned as a note for the filing's error."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        note = f" (its stale spool {path} was not removed: {type(exc).__name__}: {exc}; " \
               "delete it by hand before load)"
        print(f"warning: {doc_id}:{note}", file=sys.stderr)
        return note
    stats.spools_removed += 1
    return ""


def embed_work(
    items: Iterable[WorkItem],
    *,
    corpus_root: str | os.PathLike,
    spool_dir: str | os.PathLike,
    embedder,
    sparse,
    options: ChunkingOptions,
    tokenizer,
    skip: Sequence[str],
    max_missing_lines: int = DEFAULT_MAX_MISSING_LINES,
    check_digit_lines: bool = DEFAULT_CHECK_DIGIT_LINES,
    layout: CollectionLayout | None = None,
    ingestion_date: str | None = None,
    on_progress: Callable[[StageStats, WorkItem, str], None] | None = None,
) -> StageStats:
    """Chunk, check and embed each filing of ``items`` into its spool; no vault, no Qdrant.

    ``rag_engine.sections.section_points`` with the filing's Markdown and sidecar (under
    ``corpus_root``), ``title=item.title``, the item's payload, ``options`` (the production
    profile: :func:`production_chunking`), the coverage settings, and the exhibit types
    ``skip`` left out (``routing.is_skipped_section``, exhibit sections only); then
    ``write_spool`` to :func:`spool_path` with the model, the revision it was loaded at
    (:func:`embedder_revision`: a commit, else :class:`UnpinnedModelError` before any
    filing), ``options.version`` and ``sparse.parameters``. ``layout`` is the spool's target layout (default the hybrid
    ``CollectionLayout()``). Per filing:

    - a spool that reads cleanly with the same identity (doc_id, model, revision, chunking,
      sparse parameters) and the item's payload on its points (:func:`payload_differences`: a
      filing converted again, or whose row was corrected, is embedded again) is kept
      (``docs_skipped``), with no encoder call;
    - an unreadable or stale spool is written again (``spools_rewritten``);
    - a ``CoverageError`` counts in ``docs_refused_coverage`` (named in ``refused_coverage``),
      writes no spool and removes a stale one (``spools_removed``); it is written whole (doc_id, section, every
      lost line) to :data:`COVERAGE_REFUSALS_FILE` in ``spool_dir`` (``refused_coverage_file``;
      a write that fails is named in ``refusals_not_written`` and the run goes on);
    - any other error (a missing file, a sidecar that does not tile the Markdown, a path the
      contract refuses, a Markdown or a sidecar whose bytes do not hash to the item's ``sha256``
      or ``sections_sha256``) counts in ``docs_failed``, named in ``errors``, and removes the
      filing's stale spool (``spools_removed``); the run goes on.

    Only a spool that did not match is ever removed: a kept one is skipped before any file of
    the filing is read. A removal that fails (``OSError``) is named in the filing's entry and on
    stderr, not counted, and the run goes on.

    An exception that ends the run carries the statistics so far
    (:func:`interrupted_stage_stats`).
    """
    revision = embedder_revision(embedder)   # before any work: UnpinnedModelError
    layout = layout or CollectionLayout()
    corpus_root = Path(corpus_root)
    spool_dir = Path(spool_dir)
    spool_dir.mkdir(parents=True, exist_ok=True)
    stats = StageStats()
    identity = {
        "model": embedder.model_name,
        "model_revision": revision,
        "chunking": options.version,
        "sparse_parameters": None if sparse is None else sparse.parameters,
    }
    skip_section = _skip_predicate(skip)
    run_started_at = datetime.now(timezone.utc).isoformat()

    def progress(item, status):
        if on_progress:
            on_progress(stats, item, status)

    try:
        for item in items:
            stats.docs_seen += 1
            corpus = item.payload.get("corpus") or "?"
            try:
                path = spool_path(spool_dir, item.doc_id)
            except ValueError as exc:
                stats.docs_failed += 1
                stats.errors.append((item.doc_id, f"ValueError: {exc}"))
                stats.bump(item.payload, failed=1)
                progress(item, "error")
                continue
            existed = path.exists()
            kept = (_matching_spool(path, {**identity, "doc_id": item.doc_id}, item)
                    if existed else None)
            if kept is not None:
                stats.measure_bm25(kept, identity["sparse_parameters"])
                stats.docs_skipped += 1
                stats.bump(item.payload)
                progress(item, "skip")
                continue
            try:
                markdown_path = join_local_path(corpus_root, item.local_path, corpus)
                sidecar_path = join_local_path(corpus_root, item.sections_path, corpus,
                                               field="sections_path")
                sections = read_sections(sidecar_path, item.payload.get("sections_sha256"))
                markdown = _read_markdown(markdown_path, item.payload.get("sha256"))
                points = section_points(
                    markdown, sections, item.doc_id, item.payload, title=item.title,
                    filename=markdown_path.name, embedder=embedder, sparse=sparse,
                    options=options, tokenizer=tokenizer, skip_section=skip_section,
                    max_missing_lines=max_missing_lines, check_digit_lines=check_digit_lines,
                    ingestion_date=ingestion_date)
                write_spool(path, points, doc_id=item.doc_id, model=identity["model"],
                            model_revision=identity["model_revision"],
                            chunking=identity["chunking"],
                            sparse_parameters=identity["sparse_parameters"], layout=layout,
                            dim=embedder.dim)
            except CoverageError as exc:
                stats.docs_refused_coverage += 1
                message = str(exc)
                if existed:   # a stale spool must not be loaded instead
                    message += _remove_stale_spool(path, item.doc_id, stats)
                stats.refused_coverage.append((item.doc_id, message))
                try:   # a report only: failing to write it changes no count or outcome
                    _write_coverage_refusal(spool_dir, item.doc_id, exc, run_started_at)
                    stats.refused_coverage_file = str(spool_dir / COVERAGE_REFUSALS_FILE)
                except Exception as write_exc:  # noqa: BLE001
                    stats.refusals_not_written.append(
                        (item.doc_id, f"{type(write_exc).__name__}: {write_exc}"))
                stats.bump(item.payload)
                progress(item, "refused-coverage")
                continue
            except Exception as exc:  # noqa: BLE001 — isolate one bad filing
                message = f"{type(exc).__name__}: {exc}"
                if existed:   # it did not match: a stale spool must not be loaded instead
                    message += _remove_stale_spool(path, item.doc_id, stats)
                stats.docs_failed += 1
                stats.errors.append((item.doc_id, message))
                stats.bump(item.payload, failed=1)
                progress(item, "error")
                continue
            if existed:
                stats.spools_rewritten += 1
            n = len(points.ids)
            stats.chunks += n
            stats.coverage_lines += int(points.coverage.get("lines", 0))
            stats.coverage_missing += int(points.coverage.get("missing", 0))
            stats.measure_bm25(points, identity["sparse_parameters"])
            if n == 0:
                stats.docs_empty += 1
                stats.bump(item.payload)
                progress(item, "empty")
            else:
                stats.docs_done += 1
                stats.bump(item.payload, new=1)
                progress(item, "spooled")
    except Exception as exc:
        _attach(exc, stats)
        raise
    return stats


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------
def _coverage_record(coverage: Mapping) -> dict:
    return {key: coverage[key] for key in ("lines", "missing", "chunks", "skipped_sections",
                                           "empty_sections") if key in coverage}


def load_work(
    items: Iterable[WorkItem],
    *,
    spool_dir: str | os.PathLike,
    store,
    collection: str,
    layout: CollectionLayout,
    ledger,
    identity: CollectionIdentity,
    dim: int,
    keep_spool: bool = DEFAULT_KEEP_SPOOL,
    batch_size: int | None = None,
    guard: Callable[[], None] | None = None,
    on_progress: Callable[[StageStats, WorkItem, str], None] | None = None,
) -> StageStats:
    """Upsert the spool of each filing of ``items`` into ``collection``, then record it.

    First ``core.prepare_collection(store, collection, dim, layout=layout)`` (the hybrid
    collection and the company payload indexes, created or checked). Every spool must match
    :func:`target_identity`: the collection's recorded identity once it holds points, else
    ``identity`` (this host's settings), which is recorded right before the first spool that
    matches it is loaded (replacing what an empty collection recorded); a collection that holds
    points but records no identity raises :class:`CollectionIdentityError` before anything is
    written, and so does an identity whose dense revision is not a commit, when it would be
    recorded. The ``ledger`` should carry the ``embedding_version`` of the same
    :func:`target_identity` (the CLI builds it so).

    Per filing: already in ``ledger`` -> ``docs_skipped`` (its leftover spool removed unless
    ``keep_spool``); no spool -> ``docs_no_spool``; else ``guard()`` (the vault lock), then
    the points' payload checked against the item's (:func:`payload_differences`; a
    :class:`SpoolError` ``identity`` when they differ), then
    ``load_spool(expected={doc_id, model, model_revision, chunking, sparse_parameters})``, then
    ``ledger.mark(doc_id, chunks, payload={"source_code", "coverage", "chunking", "sparse"})``,
    then the spool is deleted unless ``keep_spool``. **Any exception before the mark means not
    loaded**: no record, the spool kept, counted in ``docs_failed`` and named. A
    :class:`~data_orchestrator.core.FatalRunError` (the vault session lost) or a refused Qdrant
    key ends the run instead, with the statistics so far on the exception
    (:func:`interrupted_stage_stats`).
    """
    spool_dir = Path(spool_dir)
    stats = StageStats()
    try:
        prepare_collection(store, collection, dim, layout=layout)
        target = target_identity(store, collection, identity)
        recorded = target if recorded_identity(store, collection) == target else None
        for item in items:
            stats.docs_seen += 1
            if item.doc_id in ledger:
                stats.docs_skipped += 1
                stats.bump(item.payload)
                if not keep_spool:
                    _remove_spool(spool_dir, item.doc_id, stats)
                if on_progress:
                    on_progress(stats, item, "skip-resume")
                continue
            try:
                path = spool_path(spool_dir, item.doc_id)
            except ValueError as exc:
                stats.docs_failed += 1
                stats.errors.append((item.doc_id, f"ValueError: {exc}"))
                stats.bump(item.payload, failed=1)
                continue
            if not path.exists():
                stats.docs_no_spool += 1
                stats.bump(item.payload)
                if on_progress:
                    on_progress(stats, item, "no-spool")
                continue
            if guard is not None:
                guard()
            expected = {**target.as_dict(), "doc_id": item.doc_id}
            try:
                points, meta = read_spool(path)
                wrong = [key for key, value in expected.items() if meta.get(key) != value]
                if wrong:
                    raise SpoolError(path, "identity", "; ".join(
                        f"{key} is {meta.get(key)!r} in the spool, the collection records "
                        f"{expected[key]!r}" for key in wrong))
                # The points must carry the work item's payload: a spool embedded before the
                # filing was converted again, or its row corrected, would load the old text or
                # metadata and be recorded done. A spool with no point carries no payload: it
                # cannot be checked (loading it only removes the filing's points).
                sha256 = item.payload.get("sha256")
                stale = sorted({str(p.get("sha256")) for p in points.payloads
                                if p.get("sha256") != sha256}) if sha256 is not None else []
                if stale:
                    raise SpoolError(path, "identity", (
                        f"sha256 is {', '.join(stale)} in the spool's points, the work item "
                        f"names {sha256} (converted again since embed? embed again)"))
                if differ := payload_differences(item, points):
                    raise SpoolError(path, "identity", (
                        f"{', '.join(differ)} differ between the spool's points and the work "
                        "item (corrected in the vault since embed? embed again)"))
                if recorded is None:
                    record_identity(store, collection, target)
                    recorded = target
                n = load_spool(path, store=store, collection=collection, layout=layout,
                               batch_size=batch_size, expected=expected)
                ledger.mark(item.doc_id, n, payload={
                    "source_code": item.payload.get("source_code"),
                    "coverage": _coverage_record(points.coverage),
                    "chunking": meta.get("chunking"),
                    "sparse": sparse_label(meta.get("sparse_parameters")),
                })
            except FatalRunError:
                stats.bump(item.payload)  # seen; neither new nor failed
                raise
            except QdrantAuthError as exc:
                fatal = QdrantAuthError(f"{exc} (while loading filing {item.doc_id!r}, after "
                                        f"{stats.docs_done} filing(s) loaded in this run)")
                stats.bump(item.payload)
                raise fatal from exc
            except Exception as exc:  # noqa: BLE001 — not loaded: no record, spool kept
                stats.docs_failed += 1
                stats.errors.append((item.doc_id, f"{type(exc).__name__}: {exc}"))
                stats.bump(item.payload, failed=1)
                if on_progress:
                    on_progress(stats, item, "error")
                continue
            if not keep_spool:   # loaded and recorded: a spool left behind is only reported
                _remove_spool(spool_dir, item.doc_id, stats)
            stats.chunks += n
            stats.coverage_lines += int(points.coverage.get("lines", 0))
            stats.coverage_missing += int(points.coverage.get("missing", 0))
            if n == 0:
                stats.docs_empty += 1
                stats.bump(item.payload)
                status = "empty"
            else:
                stats.docs_done += 1
                stats.bump(item.payload, new=1)
                status = "loaded"
            if on_progress:
                on_progress(stats, item, status)
    except Exception as exc:
        _attach(exc, stats)
        raise
    return stats


def _remove_spool(spool_dir: Path, doc_id: str, stats: StageStats) -> None:
    """Delete the spool of a filing already loaded and recorded; an ``OSError`` is recorded
    in ``stats.spools_not_removed``, never raised (the next run skips the filing by the ledger
    and tries again)."""
    try:
        spool_path(spool_dir, doc_id).unlink(missing_ok=True)
    except ValueError:
        pass
    except OSError as exc:
        stats.spools_not_removed.append((doc_id, f"{type(exc).__name__}: {exc}"))


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------
@dataclass
class PipelineResult:
    work: list
    refused: list
    embed: StageStats
    load: StageStats


def run_pipeline(conn, *, corpus: str, collection: str, doc_types: Sequence[str],
                 year_min: int | None, year_max: int | None, limit: int | None,
                 work_path: str | os.PathLike, spool_dir: str | os.PathLike,
                 corpus_root: str | os.PathLike, embedder, sparse, options: ChunkingOptions,
                 tokenizer, skip: Sequence[str], store, layout: CollectionLayout, ledger,
                 identity: CollectionIdentity, dim: int,
                 max_missing_lines: int = DEFAULT_MAX_MISSING_LINES,
                 check_digit_lines: bool = DEFAULT_CHECK_DIGIT_LINES,
                 keep_spool: bool = DEFAULT_KEEP_SPOOL, batch_size: int | None = None,
                 guard: Callable[[], None] | None = None, ingestion_date: str | None = None,
                 refused: list | None = None,
                 reconnect: Callable[[], tuple[Any, Callable[[], None] | None]] | None = None,
                 on_stage: Callable[[str, Any], None] | None = None,
                 on_progress=None) -> PipelineResult:
    """:func:`plan_work`, :func:`write_work` to ``work_path``, :func:`embed_work` and
    :func:`load_work` of what :func:`read_work` reads back, on one host: the same work file,
    spools, points and ledger records as the three stages run one after the other.

    Before anything is embedded, the collection's recorded identity is checked against
    ``identity`` (:func:`check_identity`): a run whose settings differ from the collection's
    stops there instead of embedding spools every load would refuse. ``on_stage(name, value)``
    is called after each stage (``"plan"`` with the work list, ``"embed"`` and ``"load"`` with
    their statistics); ``refused`` receives plan's ``(doc_id, reason)`` refusals, as they are
    met (before ``on_stage("plan", ...)``).

    ``reconnect()``, when given, is called once embed is done, before ``on_stage("embed")``
    and before load: it returns ``(ledger, guard)`` on a fresh vault session (the one ``conn``
    belongs to may not outlive hours of embedding), which load then uses instead of
    ``ledger`` and ``guard``.
    """
    require_pinned(identity)
    if embedder_revision(embedder) != identity.model_revision:
        raise CollectionIdentityError(
            f"the embedder is loaded at another revision than this run's identity (model_revision: "
            f"{embedder_revision(embedder)!r} != {identity.model_revision!r}): nothing embedded")
    check_identity(store, collection, identity)
    refused = [] if refused is None else refused
    work = plan_work(conn, corpus=corpus, collection=collection, doc_types=doc_types,
                     year_min=year_min, year_max=year_max, limit=limit, refused=refused)
    write_work(work_path, work)
    if on_stage:
        on_stage("plan", work)
    embed_stats = embed_work(read_work(work_path), corpus_root=corpus_root, spool_dir=spool_dir,
                             embedder=embedder, sparse=sparse, options=options,
                             tokenizer=tokenizer, skip=skip, max_missing_lines=max_missing_lines,
                             check_digit_lines=check_digit_lines, layout=layout,
                             ingestion_date=ingestion_date, on_progress=on_progress)
    if reconnect is not None:
        ledger, guard = reconnect()
    if on_stage:
        on_stage("embed", embed_stats)
    load_stats = load_work(read_work(work_path), spool_dir=spool_dir, store=store,
                           collection=collection, layout=layout, ledger=ledger,
                           identity=identity, dim=dim, keep_spool=keep_spool,
                           batch_size=batch_size, guard=guard, on_progress=on_progress)
    if on_stage:
        on_stage("load", load_stats)
    return PipelineResult(work=work, refused=refused, embed=embed_stats, load=load_stats)
