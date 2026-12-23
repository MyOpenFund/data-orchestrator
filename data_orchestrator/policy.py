"""Run-outcome policy: when a finished run is ``ok`` and when it is ``degraded``.

Doctrine (shared with central-bank-corpus ``runreport.py``): a run that did no
useful work must never exit 0. On top of that shared rule, the orchestrator
degrades a run whose failure ratio is above a configurable threshold (issue
#17, decided 2026-11-10): before it, a run failing 97 % of what it touched
still reported ``ok``.

- ``degraded`` / exit 3 iff
  (a) ``docs_ingested == 0 and docs_failed > 0``, or
  (b) ``docs_failed / docs_attempted > ratio``, with
      ``docs_attempted = docs_ingested + docs_empty + docs_failed``
      (resume skips are not attempts);
- otherwise ``ok`` / exit 0. A fatal exception is ``failed`` / exit 1
  (``cli._fatal_report``). Documents of unsupported types are never selected,
  so they never count here. Documents skipped, never read, count as failed
  (``cli._build_report``): those the vault source skips for a ``local_path``
  the documents contract refuses (``docs_bad_local_path``), and those the
  cb_corpus disk source skips for a manifest row the contract refuses
  (``docs_refused_contract``).

The run report names the doc_ids of those skipped documents, up to
:func:`report_doc_ids` of each kind (``bad_local_path_doc_ids``,
``refused_contract_doc_ids``); the counts are always whole.
"""
from __future__ import annotations

import os
import re

DEGRADED_RATIO_ENV = "DATA_ORCHESTRATOR_DEGRADED_FAILURE_RATIO"
# Default threshold (decided 2026-11-10, configurable through
# DEGRADED_RATIO_ENV): above 10 % failures the run is degraded.
# 0 = any failure degrades; 1 = rule (b) off.
DEFAULT_DEGRADED_FAILURE_RATIO = 0.10
# Plain decimal only: "0", "0.25", ".5". float() alone would also take
# "0_1", "1e-1", "inf" or "nan", none of which an operator means as a ratio.
_DECIMAL = re.compile(r"\d+(\.\d+)?|\.\d+", re.ASCII)

REPORT_DOC_IDS_ENV = "DATA_ORCHESTRATOR_REPORT_DOC_IDS"
# Default (configurable through REPORT_DOC_IDS_ENV): how many doc_ids of the
# documents skipped, never read, a run report names per kind. A bound only, so
# that a corpus refused whole does not write tens of thousands of ids into one
# runs row; the counts beside them are always whole.
DEFAULT_REPORT_DOC_IDS = 20


REEMBED_MAX_DOCS_ENV = "DATA_ORCHESTRATOR_REEMBED_MAX_DOCS"
# Default (configurable through REEMBED_MAX_DOCS_ENV): the most doc_ids one
# ``reembed`` run accepts. Each one has its points and ledger row deleted
# before it is embedded again: a bound against a wrong list (a whole corpus
# pasted instead of a slice).
DEFAULT_REEMBED_MAX_DOCS = 200


def reembed_max_docs() -> int:
    """The most doc_ids a ``reembed`` run accepts. Unset or blank ->
    :data:`DEFAULT_REEMBED_MAX_DOCS`.

    Raises ``ValueError`` (caller turns it into exit 2) for a value that is not
    a whole number >= 1 (surrounding whitespace ignored).
    """
    raw = os.environ.get(REEMBED_MAX_DOCS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_REEMBED_MAX_DOCS
    text = raw.strip()
    if not text.isascii() or not text.isdigit() or int(text) < 1:
        raise ValueError(f"{REEMBED_MAX_DOCS_ENV}={raw!r} is not a whole number >= 1")
    return int(text)


def degraded_failure_ratio() -> float:
    """The configured threshold. Unset or blank -> default.

    Raises ``ValueError`` (caller turns it into exit 2) for a value that is not
    a plain decimal (``0``, ``0.25``, ``.5``; surrounding whitespace ignored)
    in ``[0, 1]``.
    """
    raw = os.environ.get(DEGRADED_RATIO_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_DEGRADED_FAILURE_RATIO
    text = raw.strip()
    if not _DECIMAL.fullmatch(text):
        raise ValueError(
            f"{DEGRADED_RATIO_ENV}={raw!r} is not a plain decimal number (expected 0..1)"
        )
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{DEGRADED_RATIO_ENV}={raw!r} is outside 0..1")
    return value


def report_doc_ids() -> int:
    """How many doc_ids of skipped documents a run report names per kind.
    Unset or blank -> :data:`DEFAULT_REPORT_DOC_IDS`.

    Raises ``ValueError`` (caller turns it into exit 2) for a value that is not
    a whole number >= 0 (surrounding whitespace ignored; ``0`` names none).
    """
    raw = os.environ.get(REPORT_DOC_IDS_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_REPORT_DOC_IDS
    text = raw.strip()
    if not text.isascii() or not text.isdigit():
        raise ValueError(f"{REPORT_DOC_IDS_ENV}={raw!r} is not a whole number >= 0")
    return int(text)


def run_outcome(*, docs_ingested: int, docs_empty: int, docs_failed: int,
                ratio: float) -> tuple[str, int]:
    """(outcome, exit_code) of a run that finished without a fatal error."""
    if docs_ingested == 0 and docs_failed > 0:
        return "degraded", 3
    attempted = docs_ingested + docs_empty + docs_failed
    if attempted and docs_failed / attempted > ratio:
        return "degraded", 3
    return "ok", 0
