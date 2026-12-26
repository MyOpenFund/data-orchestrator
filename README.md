# data-orchestrator

Installable Python package (repo: `MyOpenFund/data-orchestrator`). It is the **policy
layer** that sits between three systems, each owning one thing:

| system | owns | this repo... |
|---|---|---|
| **vault** (Postgres) | facts, document selection, ingestion state (`documents`, `rag_ingestions`) | reads the selection, writes the ingestion record |
| **rag-engine** (library) | the RAG engine — chunking, embedding, point ids and payloads, Qdrant store | calls it once per document, never reimplements it |
| **Qdrant** | the derived vector projection | writes to it; rebuildable from vault + corpus by a full re-ingestion only, it does not follow later corrections ([caveats](#what-qdrant-does-not-follow-yet)) |

> read whatever the vault says is new → hand it to rag-engine → land it in Qdrant

The orchestrator carries **no RAG logic of its own** — chunking, embedding,
the point ids and payloads, the collection checks and the Qdrant client all
live in [rag-engine](https://github.com/MyOpenFund/rag-engine), a normal
dependency pinned by commit in `pyproject.toml`. What this repo owns is orchestration
policy: which documents to pick up next, per-corpus path routing, resumability,
and the write protocol that keeps Qdrant and the vault consistent.

Until 2026-11 the engine was a fork (`MyOpenFund/eigenmind`) installed from a
separate checkout; an installation from that time follows
[MIGRATION.md](MIGRATION.md).

**The dependency is one-way.** This package *uses* rag-engine; rag-engine never
imports this one. It also *uses* the
vault's Postgres schema (`documents`, `rag_ingestions`) but never owns or
migrates it — the vault's own ingestion service runs that DDL.

**The `documents` contract.** What a corpus writes on each manifest line, and
what the vault stores from it, is the vault's `documents` contract 1.1.0
([`vault-contract`](https://github.com/MyOpenFund/vault/tree/master/contract),
standard library only), a runtime dependency pinned by commit in
`pyproject.toml` next to the engine. This repo uses it three ways:

- a manifest row is split into the vault's columns and `extra` by
  `vault_contract.split_row`, the split the vault ingests with
  (`payload.manifest_row_to_vault_row`), never by a copy of its field list;
- a document's identity is `(corpus, doc_id)`, as in the vault: `rag_ingestions`
  is read and written on `(corpus, doc_id, collection)` (`ON CONFLICT (corpus,
  doc_id, collection)`), the selection's anti-join and `sync-metadata`'s join
  match the corpus too;
- `local_path` is relative to the corpus data root (the directory holding
  `manifest/` and `raw/`), joined with that corpus's root env key; a path the
  contract refuses (`vault_contract.is_bad_local_path` with
  `transition=False`: absolute, `..`, a drive, a backslash, a leading `data/`,
  ...), or one leaving the root through a symbolic link,
  is never read: the document is skipped, counted in the run report
  (`docs_bad_local_path`) and as a failure for the outcome.

This version needs a vault on the contract (vault `12ffd11` or later, after its
ingestion ran once: that run is the DDL train), and reads only the contract
form: since the contract's transition cleanup (vault `2859fa6`) no pre-contract
form is read (see [Deploying with the documents contract](#deploying-with-the-documents-contract)). Against an older vault every
run that uses it (the vault source, `sync-metadata`, a disk source with the
vault ledger) stops before any Qdrant write with `VaultSchemaTooOld`, naming
what is missing (one catalog read, `vault.require_contract_schema`). See [Deploying with the documents contract](#deploying-with-the-documents-contract).

## Layout

```
data-orchestrator/
  pyproject.toml          # packaging — installs the `data-orchestrator` CLI
  data_orchestrator/
    __init__.py            # public API: SourceItem, run_ingest, Ledger, …
    config.py              # the one .env loader (see "Configuration loading")
    core.py                # the run loop around the engine: settings, resume ledger, isolation
    policy.py              # run outcome rule (ok / degraded) + failure-ratio env
    routing.py              # per-corpus routing, collection naming, supported types
    vault.py                 # Postgres connection + the rag_ingestions-backed ledger
    probe.py                 # facts probe (has_text_layer / page_count) for OCR policy
    sync_metadata.py         # sync-metadata: vault date metadata -> Qdrant payloads, no re-embedding
    reconcile.py             # reconcile: read-only audit of a collection against rag_ingestions and the vault
    reembed.py               # reembed: write named documents again, delete their stale points
    stages.py                 # company filings: plan / embed / load (work list, spool, hybrid collection)
    cli.py                    # console entrypoint (`data-orchestrator`)
    sources/
      vault.py                # source #1: vault-selected documents (any corpus)
      cb_corpus.py              # source #2: the central-bank PDF corpus (disk fallback)
  state/                   # resume ledgers when running with --no-vault (gitignored)
```

The corpus family has two layers feeding the same RAG, both selected through
the `vault` source:

- **Macro** — `central-bank-corpus` (vault corpus `central-bank`): central-bank
  documents; its disk connector `cb_corpus` (`--no-vault`) remains as a fallback.
- **Micro** — `company-corpus` (vault corpus `company`): company filings from
  SEC EDGAR, selected from the vault only, by the `plan` / `embed` / `load`
  stages (`vault --corpus company --pipeline` on one host).

## Setup

1. **Install.** One command brings the engine with it (rag-engine with its
   parsers and its PyTorch backend, pinned by commit in `pyproject.toml`);
   there is no separate engine checkout. This repo must be an **editable**
   install for the repo-root `.env` fallback below to find its `.env`:

   ```bash
   pip install -e .
   ```

   - **Apple Silicon: install normally**, as above. The default PyTorch wheel
     uses the Metal backend (`mps`); check the log line of the first run,
     `Loading embedding model intfloat/multilingual-e5-base on mps`.
   - **Linux without an NVIDIA GPU (a NAS, a server), and CI**: install the
     CPU build of PyTorch first,

     ```bash
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     ```

     then the package:

     ```bash
     pip install -e .
     ```

     Skipping the first command on Linux pulls the CUDA packages with the
     default wheel (several gigabytes) for nothing.
   - **An installation that already holds ingested collections**: the
     versions of chunknorris, PyMuPDF, sentence-transformers, torch and
     transformers decide the text and the vectors of every point. Save
     `pip freeze` before changing the environment and see
     [MIGRATION.md](MIGRATION.md) ("Validating on real data after the
     switch") before relying on a re-run overwriting points in place.

   OCR of scanned pages needs Tesseract's language data on the host
   (`apt-get install tesseract-ocr`, `brew install tesseract`) and the two
   switches of the table below.

2. **`.env`.** Copy `.env.example` to `.env` (git-ignored, per-machine) and set:

   | key | meaning |
   |---|---|
   | `DATABASE_URL` | vault Postgres, e.g. `postgresql://user:pass@host:5432/documents` |
   | `CB_CORPUS_ROOT` | data root of the central-bank corpus on this machine (the folder holding `manifest/` and `raw/`) — required whenever the central-bank corpus is used (vault source, probe, or cb_corpus fallback) |
   | `COMPANY_CORPUS_ROOT` | data root of the company corpus on this machine (the folder holding `manifest/` and `raw/`, e.g. `~/company-corpus-data`) — required by `vault --corpus company` and `probe --corpus company`; the vault's `local_path` (`raw/<cik>/<doc_type>/<year>/<doc_id>.pdf`) is joined with it |
   | `QDRANT_HOST` / `QDRANT_PORT` | the Qdrant the engine writes to (read by rag-engine). **Always set both**: unset, the engine falls back to `localhost:6333`, the **legacy** store; every ingest run prints `Qdrant: <host>:<port> (api key: set\|unset)` (the engine's store, as constructed) and warns on stderr when the port is 6333. A set `QDRANT_PORT` must be a plain integer in `1..65535` (surrounding whitespace ignored): empty, signed, decimal or followed by an inline `# comment` is an error on every ingest run (exit 2, before any work) |
   | `QDRANT_API_KEY` | API key of that Qdrant (read by rag-engine, sent as the `api-key` header; blank or unset = none). The start line says whether one is set, never its value. A 401/403 from Qdrant ends the run with **one** fatal error, at collection setup (before any document) or on a write in the middle of a run (the documents already recorded stay recorded, the one being written is not): `error: fatal: QdrantAuthError: Qdrant refused the request (HTTP 401): check QDRANT_API_KEY`, exit 1, same text in `runs.extra->>'fatal'`; the run report still counts the documents ingested before the refusal (see [Run reports](#run-reports-and-exit-codes)). See `QDRANT_HTTPS` for the plain-HTTP warning |
   | `QDRANT_HTTPS` | `true` only if that Qdrant is served over TLS (read by rag-engine; default `false`, plain HTTP). With a key over plain HTTP `qdrant-client` warns `Api key is used with an insecure connection`: expected inside the tailnet |
   | `RAG_ENGINE_QDRANT_TIMEOUT` | optional, seconds a request to Qdrant may take (default `60`) |
   | `ENABLE_OCR` / `TESSDATA_PREFIX` | the host's OCR switches, read by the engine **from the process environment each time a file is chunked**: with `--ocr auto` (the default) scanned pages are read by OCR only when `ENABLE_OCR=true` **and** `TESSDATA_PREFIX` is set (the folder of Tesseract's `*.traineddata` files, or its parent). Put both in this `.env` (or the real environment): left out, `auto` silently means `never`. Every ingest run says which it is: `OCR: available (languages: eng)` or `OCR: off (ENABLE_OCR not true or TESSDATA_PREFIX unset)`. Neither has a default (unset = off). `--ocr always` does not look at `ENABLE_OCR` but still needs `TESSDATA_PREFIX`: forcing OCR without the language data is a configuration error, refused before any work (`error: forced OCR needs TESSDATA_PREFIX; set it or use --ocr auto/never`, exit 2) |
   | `RAG_ENGINE_OCR_LANGUAGES` | optional, Tesseract languages used by OCR, codes joined by `+` (default `eng`; e.g. `eng+fra`). The engine uses exactly this list; it does not look at which language files are installed |
   | `DATA_ORCHESTRATOR_EMBEDDING_MODEL` (else `RAG_ENGINE_MODEL`) | optional, overrides the embedding model (default `intfloat/multilingual-e5-base`; see [Collections](#collections--embedding-model)); `RAG_ENGINE_MODEL`, the engine's own name for it, is read when this one is unset |
   | `DATA_ORCHESTRATOR_EMBEDDING_DIM` (else `RAG_ENGINE_DIM`) | vector dimension of that model. Not needed for the default model (768); **required for any other model** (`RAG_ENGINE_DIM` is read when this one is unset), else exit 2. A dimension that is not the loaded model's is a fatal error before any document |
   | `RAG_ENGINE_BATCH_SIZE` | optional, points per write to Qdrant (default `100`) |
   | `RAG_ENGINE_BACKEND` | leave unset (default `torch`): ingestion uses the torch backend, the one this package installs. `onnx`, the engine's backend for search queries, is refused on an ingest run (passages are embedded with torch; the `onnx` extra is installed for the BM25 sparse encoder only) (`error: RAG_ENGINE_BACKEND='onnx': ingestion uses the torch backend, …`, exit 2, before any work), like any other value |
   | `RAG_ENGINE_SEARCH_LIMIT` / `RAG_ENGINE_SEARCH_MAX_LIMIT` / `RAG_ENGINE_PARITY_MIN` / `RAG_ENGINE_ONNX_THREADS` | leave unset (defaults `10`, `50`, `0.999`, none). Settings of the engine's search side: ingestion does not use them, but the engine reads all of its settings at once, so an invalid value (not a number, a limit below 1, a parity outside `(0, 1]`) stops an ingest run with exit 2 |
   | `DATA_ORCHESTRATOR_DOTENV` | optional (default: unset, the `.env` is searched as described below), **real environment only** (never read from a `.env`): explicit path of the `.env` to load instead of searching (a relative path is resolved against the current directory; the absolute path is what is read and printed); a missing file is an error (exit 2 from the CLI, `FileNotFoundError` for a library caller) |
   | `DATA_ORCHESTRATOR_PG_KEEPALIVES_IDLE` / `_INTERVAL` / `_COUNT` | optional, TCP keepalives of the vault connection (libpq `keepalives_idle`, `keepalives_interval`, `keepalives_count`; always on; defaults `30` s, `10` s, `3`): while the connection is **idle**, a dead peer (a laptop asleep, a dropped link) is noticed within idle + interval x count seconds. Keepalives do not fire while a request waits for an answer: see the next line. A whole number >= 1, else exit 2 |
   | `DATA_ORCHESTRATOR_PG_TCP_USER_TIMEOUT_MS` | optional, libpq `tcp_user_timeout` of the vault connection, in milliseconds (default `30000`; `0` = the system default): a request sent into a dead link (data never acknowledged) fails after that long instead of waiting for TCP's retransmissions (about 15 minutes on Linux); the run then stops with `VaultSessionLost`. **Linux only**: libpq ignores it where the system has no `TCP_USER_TIMEOUT` (macOS), where such a request waits for the system's retransmission limit. A whole number >= 0, else exit 2 |
   | `DATA_ORCHESTRATOR_PG_TAKEOVER_WAIT_S` | optional, seconds `vault --pipeline` waits, before `load`, for its own lost vault session to end once it asked the server to end it (`pg_terminate_backend`: that dead session still held the ingestion lock); default `10`. A number > 0, else exit 2 |
   | `DATA_ORCHESTRATOR_LOG_LEVEL` | optional, level of the log lines the CLI sends to stderr (this package's and the engine's: model loaded, collection created, a text file with invalid bytes, …): `DEBUG`, `INFO` (default), `WARNING`, `ERROR`, `CRITICAL`; anything else is an error (exit 2) |
   | `DATA_ORCHESTRATOR_STATE_DIR` | optional, where the `--no-vault` file ledger and run reports are written; defaults to `<repo>/state` (`~` is expanded) |
   | `DATA_ORCHESTRATOR_SUPPORTED_MIME_TYPES` | optional comma list narrowing the types the vault selection offers to the engine (default: every type the pinned engine reads; see [Supported document types](#supported-document-types)); a type the engine cannot read is an error (exit 2) |
   | `DATA_ORCHESTRATOR_PAYLOAD_DROP_EXTRA_KEYS` | optional comma list of the keys of the vault's `extra` (and of a manifest row's fields outside the vault's columns) left out of every payload by design, silently and without being counted (default `html_path,alt_urls,alt_source_urls,local_path,pdf_path,text_path,primary_path,submission_path,sources,sections_path,markdown_path`: a path on the producer's machine, other addresses of the document, paths in the corpus, then the company corpus's other artefacts, the inventory of a filing's EDGAR documents (`sources`, kept in the vault) and the paths of its Markdown and sidecar; see [Qdrant payload](#qdrant-payload)). `none` drops no key; unset or blank is the default. A vault column (`title`, `document_url`, `date_precision`, `date_kind`, `entity_scheme`, `entity_value`, ...: the column always wins) or a key the engine writes or derives itself is refused (`pdf_url` and `bank_code`, former column names, are ordinary keys of `extra` since the contract's transition cleanup and may be named; the `cb_corpus` disk source refuses a manifest row carrying either, `legacy_key`), as is a list with no entry (exit 2) |
   | `DATA_ORCHESTRATOR_SKIP_EXHIBIT_TYPES` | optional comma list of the exhibit types of a company filing whose sections are stored as Markdown but **not embedded** (default `EX-31,EX-32,EX-10`: the certifications, the same boilerplate in every filing, and the material contracts, embedded later). A section is skipped when its name equals an entry or starts with the entry and a dot: with `EX-10`, `EX-10` and `EX-10.1` are skipped, `EX-101` (XBRL) is not; the `#<n>` company-corpus gives a repeated type (`EX-10#2`) is left out first. Entries are trimmed and upper-cased (`ex-31` is `EX-31`); blank entries and repeats are dropped. `none` skips no exhibit; unset or blank is the default. An entry that is not an exhibit type (`EX-` then segments of letters, digits, `(`, `)` joined by one `.` or `-`; no space, no empty segment: `EX 10`, `Item 7`, `EX-10.`, `EX-10-`, `EX-10..1`) or a list with no entry is an error (exit 2), since a typo would otherwise skip nothing, silently. See [Collections](#collections--embedding-model) |
   | `DATA_ORCHESTRATOR_QDRANT_PLACEMENT` | optional, `disk` (default) or `ram`: where a hybrid collection **being created** (`company-e5b-v2`) keeps its quantised vectors, their index and its payload indexes. `disk` takes little RAM while nobody searches; `ram` is faster and takes about 1 KB of RAM per chunk, all the time. An existing collection keeps its placement, and is accepted under either value; to move one, see [MIGRATION.md](MIGRATION.md). Anything else is an error (exit 2) |
   | `DATA_ORCHESTRATOR_COVERAGE_MAX_MISSING_LINES` | optional whole number >= 0, default `0`: the lines of a section of a company filing its chunks may lose before the **coverage gate** refuses the whole filing (`embed`: no spool, counted in `docs_refused_coverage`; see [Company filings](#company-filings-plan-embed-load)). `0` refuses any missing line. Anything else is an error (exit 2) |
   | `DATA_ORCHESTRATOR_COVERAGE_CHECK_DIGIT_LINES` | optional `true`/`false` (`1`/`0`, `yes`/`no`, `on`/`off`), default `true`: the coverage gate also checks the lines of digits without a letter (numeric table rows, page numbers); `false` checks lines with a letter only. Anything else is an error (exit 2) |
   | `DATA_ORCHESTRATOR_KEEP_SPOOL` | optional `true`/`false`, default `false`: `load` keeps each spool file once it is loaded and recorded (as `--keep-spool`); by default it deletes it. Anything else is an error (exit 2) |
   | `RAG_ENGINE_SPARSE_AVG_LEN` | **set it before the big company run**: the average number of terms (stemmed words without stopwords, not e5 tokens) of a chunk of the corpus, the `avg_len` of the BM25 sparse vectors (read by rag-engine; default `256.0`, fastembed's). It changes every passage vector and must be the same for a whole collection: the pilot measures the corpus mean (`embed` prints it and writes it to its report, `bm25_terms.mean`), and the value goes into the `.env` of every host that runs `embed` or `load`. The collection records it with the other BM25 parameters; a spool encoded with another value is refused by `load` (see [Company filings](#company-filings-plan-embed-load)). A number above 0, else exit 2 |
   | `RAG_ENGINE_SPARSE_MODEL` / `RAG_ENGINE_SPARSE_MODEL_REVISION` / `RAG_ENGINE_SPARSE_LANGUAGE` / `RAG_ENGINE_SPARSE_K` / `RAG_ENGINE_SPARSE_B` / `RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH` | leave unset (defaults `Qdrant/bm25` at the revision the engine pins, `english`, `1.2`, `0.75`, `40`): the other BM25 parameters of the company collection (read by rag-engine; recorded with the collection like `RAG_ENGINE_SPARSE_AVG_LEN`). An invalid value (an unpinned revision, `b` outside `[0, 1]`, ...) is an error on every run (exit 2) |
   | `RAG_ENGINE_MODEL_CACHE` | optional, where the pinned model files are cached (read by rag-engine): the BM25 stopword files and the e5 `tokenizer.json` of `embed`, fetched once from the Hugging Face Hub at their pinned revision and checked by SHA-256 (default: `FASTEMBED_CACHE_PATH`, else `<temporary directory>/fastembed_cache`); the torch model too. **Set it on a Mac** (e.g. `~/models`): macOS purges the temporary directory, and an offline run then finds no file |
   | `DATA_ORCHESTRATOR_DEGRADED_FAILURE_RATIO` | optional plain decimal in `[0, 1]`, default `0.10` (see [Run reports](#run-reports-and-exit-codes)); anything else is an error (exit 2) |
   | `DATA_ORCHESTRATOR_REEMBED_MAX_DOCS` | optional whole number >= 1, default `200`: the most doc_ids one `reembed` run accepts ([Re-embedding named documents](#re-embedding-named-documents-reembed)). Anything else is an error (exit 2) |
   | `DATA_ORCHESTRATOR_REPORT_DOC_IDS` | optional whole number >= 0, default `20`: how many `doc_id`s of the documents skipped, never read, a run report names per kind (`bad_local_path_doc_ids`, `refused_contract_doc_ids`; the counts beside them are always whole; `0` names none). Anything else is an error (exit 2) |

   On a host without a GPU (a NAS, a CI runner), every command may print one `[W:onnxruntime:… GetPciBusId]` warning on stderr: qdrant-client imports fastembed, which loads the ONNX runtime, and the runtime logs that it found no PCI device. It is harmless; nothing reads it, and the exit code and the `error:` lines are unchanged.

3. **Qdrant** reachable at `QDRANT_HOST:QDRANT_PORT`.

### Configuration loading

- **One loader, first.** `data-orchestrator` (`cli.main`) loads the `.env`
  right after parsing its arguments, before anything reads the environment.
  It is the only loader: rag-engine loads no `.env` of its own and reads
  nothing at import. It reads the process environment when asked — its
  settings once per run, right after this load (an invalid one, e.g.
  `RAG_ENGINE_BATCH_SIZE=0`, is an `error:` and exit 2 before any work), and
  `ENABLE_OCR` / `TESSDATA_PREFIX` each time a file is chunked.
- **Which file.** `DATA_ORCHESTRATOR_DOTENV` if set — read from the real
  environment only, never from a `.env`, a relative path resolved against the
  current directory; a missing file is an `error:` and exit 2 before any work
  — else the nearest `.env` in the current directory or
  its parents, else the `.env` at this repo's root (found next to the
  installed package, hence the editable install).
- **Traceability.** Every run prints `Config: .env = <absolute path>` (or
  `Config: no .env file found`) first. Every ingest run (`vault`, `cb_corpus`,
  not `--count-only`) then prints the OCR line (`OCR: available
  (languages: eng)`, `OCR: off (ENABLE_OCR not true or TESSDATA_PREFIX
  unset)`, or `OCR: off (--ocr never)` / `OCR: forced (--ocr always,
  languages: eng)` for an explicit mode; `--ocr always` without
  `TESSDATA_PREFIX` is refused before this line, exit 2) and `Qdrant: <host>:<port> (api key:
  set|unset)` once the engine's store is constructed — read from that store —
  with a stderr `warning:` on port 6333 (the legacy store; compared
  numerically, `06333` is 6333). A `QDRANT_PORT` that is set but is not a
  plain integer in `1..65535` (empty included) stops an ingest run with an
  `error:` and exit 2 before any work,
  rather than let the engine fail mid-run. `--count-only` and `probe` never
  touch Qdrant or the engine, do not check `QDRANT_PORT` or the engine's
  settings and print no `Qdrant:` or `OCR:` line.
- **Literal values.** No `$VAR` expansion, surrounding quotes stripped, and
  **no inline comments**: a `#` after a value is part of the value. A key
  already set in the real environment always wins over the file.
- **Library callers** (`run_ingest` & co. without the CLI) get no loader
  *first*: `vault.connect()` and `routing.corpus_root()` call
  `config.load_dotenv()` lazily (raising `FileNotFoundError` when
  `DATA_ORCHESTRATOR_DOTENV` names a missing file), while `run_ingest` reads
  the engine's settings from the process environment as it starts. Call
  `data_orchestrator.config.load_dotenv()` yourself before `run_ingest` (or
  pass it `settings=`, `store=` and `embedder=`).

## Disk sources

The `vault` source is the recommended way for every corpus (see
[Usage](#usage)); the central-bank corpus also has a disk-fallback connector
(`cb_corpus`, usable with `--no-vault`). It hard-codes no collection name: the
default is always the routed `{corpus}-{model_tag}-v1` (`central-bank-e5b-v1`),
via `routing.collection_name`.

### `cb_corpus` — the central-bank corpus

Reads the corpus produced by the
[`central-bank-corpus`](https://github.com/MyOpenFund/central-bank-corpus)
project, laid out on disk as:

```
<root>/raw/<bank>/<doctype>/<year>/<doc_id>.pdf
<root>/manifest/<bank>.jsonl
```

`<root>` is the folder that contains `raw/`. The per-bank manifest files
supply exact publication dates, titles and checksums; a root without any
`manifest/*.jsonl` is rejected outright (mis-pointed `CB_CORPUS_ROOT`),
while a document not yet indexed is ingested with path-derived metadata
(`<year>-01-01`) and counted — the run summary warns and the run report
carries `totals.docs_path_metadata`.

The payload is in the **vault's vocabulary**: a document gets the same
payload keys and values from this source as from the `vault` source
(`payload.manifest_row_to_payload`). Both sources build it with the same
`payload.row_to_payload`, and the split of a manifest row into the vault's
columns and `extra` is the vault's own: `vault_contract.split_row` (the
`documents` contract, with `transition=False` as the vault ingests), through
`payload.manifest_row_to_vault_row`. Its 18 columns are `doc_id`, `corpus`,
`source_code`, `doc_type`, `title`, `date`, `year`, `date_precision`,
`date_kind`, `language`, `provenance`, `document_url`, `source_url`,
`mime_type`, `sha256`, `local_path`, `entity_scheme`, `entity_value`; every
other field is `extra`. A blank optional value is absent; an undated row has
no `date_precision` nor `date_kind`. No old name is mapped any more: in
this split `bank_code` and `pdf_url` are ordinary fields of `extra`, and
`local_path` is kept as given (the disk source never gets there with such a
row: since contract 1.1.0 it is refused `legacy_key`, below).
`tests/test_cb_corpus.py::test_the_disk_and_the_vault_sources_give_the_same_payload`
compares it with a vault row written out by hand in the test, and
`tests/test_payload.py` checks the split against the contract's golden rows.
A manifest row the contract refuses (`vault_contract.check_row` without
vocabulary, `transition=False` as the vault ingests: the vault keeps no row for
it) is skipped, never read, as the vault skips it: the run warns once with
their number and the first doc_ids and reasons (also when it stops early), and
the run report counts them (`docs_refused_contract`, the first doc_ids in
`refused_contract_doc_ids`: 20 by default, `DATA_ORCHESTRATOR_REPORT_DOC_IDS`;
every reason with its count in
`refused_contract_reasons`; `runs.extra`) and as failures for the outcome,
like `docs_bad_local_path` (a run where they pass the degraded ratio is
`degraded`, exit 3). `--count-only` leaves them out of its count and says how
many there are. A row in the pre-contract form (`bank_code`, `pdf_url`,
`local_path` under `data/`, no `corpus`) is such a row (`missing_corpus`,
`missing_source_code`, `bad_local_path`, `legacy_key`): nothing is mapped.
Since contract 1.1.0 a row carrying `bank_code` or `pdf_url` is refused
`legacy_key` whatever its value, even beside its contract key (`source_code`,
`document_url`), as the vault refuses it. Migrate the manifest first
(central-bank-corpus `migrate-contract`). Every row is checked
against `--corpus`: a value that is not a corpus code (`[A-Za-z0-9_.-]{1,32}`,
`vault_contract.CODE_PATTERN`) is a usage error, exit 2, before any work.
**Change with the contract:** `date` and `year` are taken as the row gives
them; this source used to cut a `date` with a time to its day
(`2015-03-01T09:00:00Z` -> `2015-03-01`) and read a `year` of digits as an
integer, the way the vault's columns cast them. The contract refuses such
rows (`bad_date`, `year_mismatch`): the vault has none, and the producers
check their rows against it in CI. Then the rules of the vault
source apply (see [Qdrant payload](#qdrant-payload)): columns win over
`extra`, an absent or null field is left out, the keys of `extra` dropped by
design (`DATA_ORCHESTRATOR_PAYLOAD_DROP_EXTRA_KEYS`) are left out silently, a
key the engine writes itself is left out and counted. `corpus` is the row's
own, else the run's `--corpus` (default `central-bank`, the vault's name for
this corpus). This source adds one key, `metadata_source`:

| field | indexed document (`metadata_source: manifest`) | path-only document (`metadata_source: path`) |
|-------|-------|-------|
| `doc_id` | manifest | filename stem |
| `corpus` | manifest, else `--corpus` | `--corpus` (default `central-bank`) |
| `source_code` | manifest | bank folder (`ecb`) |
| `doc_type` | manifest | doc-type folder, upper-cased (`C1`) |
| `year` | manifest | year folder (`2019`; absent for a non-numeric folder) |
| `date` | manifest | `<year>-01-01` (absent without a year) |
| `date_precision` | manifest (absent on an undated row) | `year` (absent without a year) |
| `title`, `document_url`, `source_url`, `mime_type`, `sha256`, `language`, `provenance`, `date_kind`, `entity_scheme`, `entity_value` | manifest, each absent when the row has none (a blank one is none) | absent (never an empty string) |
| any other field of the row (`date_source`, `repec_handle`, …) | manifest (`extra`) | — |
| `metadata_source` | `manifest` | `path` |
| `filename`, `page`, `chunk_number`, `ingestion_date`, `text` | engine | engine |

The selection flags of this source (`--banks`, `--doctypes`, `--groups`,
`--year-min`/`--year-max`) still read the **path** (bank, doc-type and year
folders), while the payload values come from the manifest: a document filed
under `2015/` whose manifest says `year: 2014` is selected by
`--year-min 2015` and ingested with `year: 2014` (the same for a doc type or a
bank that differ from their folder).

A path-only date follows the central-bank corpus convention: a coarse date
is the first day of its period, and `date_precision` says so (the engine
derives the interval of the whole year).

**Migration note.** Before this vocabulary, this source wrote `source`,
`bank_code`, `publication_date`, `url`, `doc_type_label`, `doc_group`, `ext`,
`rel_path` and `date_granularity` (and empty strings for a path-only
document's title, URL and checksum). Points written that way keep these keys
until the document is ingested again (`--no-resume`, or a fresh
`--collection`); `sync-metadata` does not rename them. The run report and the
vault ledger no longer read `bank_code`: a payload without `source_code` is
counted under its corpus.

### The company (SEC EDGAR) corpus: from the vault

Company filings, produced by the
[`company-corpus`](https://github.com/MyOpenFund/company-corpus) project,
reach the RAG through the vault like central-bank documents: its manifests
follow the `documents` contract (`corpus: company`, `source_code: sec`, the
form family as `doc_type`, `entity_scheme: cik`, `entity_value` the 10-digit
CIK, `local_path` the rendered PDF, else the cleaned text), the vault ingests
them, and

```bash
data-orchestrator vault --corpus company
```

ingested the vault's selection into `company-e5b-v1` (the PDFs, one unnamed
vector) until the company route moved to the hybrid collection
`company-e5b-v2` (see [Collections](#collections--embedding-model)). That
collection is not written by the per-document ingestion: `vault --corpus
company` now exits 2 before any work, naming it (`--count-only` still
counts the selection), whatever `--collection` names (`company-e5b-v1` is
frozen), as does `cb_corpus --corpus company`, naming the stages that write
it: `plan`, `embed`, `load`, or the three on one host with `vault --corpus
company --pipeline` (see [Company filings](#company-filings-plan-embed-load)).
Files are
read under `COMPANY_CORPUS_ROOT`. The payload is the vault row's
([Qdrant payload](#qdrant-payload)), `entity_scheme` / `entity_value` and the
company extras (`cik`, `sec_form`, `accession`, `company`, `ticker`, ...)
included. The former disk connector (`data-orchestrator company`, the
`company` extra, `company_corpus.rag.iter_items`, its payload with `source:
company-corpus`, `url`) is gone: `data-orchestrator company` exits 2 naming
the command above.

## Company filings: plan, embed, load

The 10-Ks of the company corpus (doc type `A1`, company-corpus 0.6.0: one
Markdown file and one sidecar of sections per filing, `local_path` the `.md`,
the sidecar's path in `extra.sections_path`) go into the hybrid collection
`company-e5b-v2` in three resumable stages (`data_orchestrator.stages`), so
that the compute can run on a host that reaches neither the vault nor Qdrant:

```bash
data-orchestrator plan --corpus company --doctypes A1 --years 2016-2025 --out work.jsonl
```

```bash
data-orchestrator embed --work work.jsonl --spool spool
```

```bash
data-orchestrator load --work work.jsonl --spool spool
```

`--corpus company` is the default of the three; `--doctypes` defaults to the
route's section doc types (`A1`, the only one accepted). On one host,
`vault --corpus company --pipeline` chains them (work list under
`<state dir>/work/`, or `--out`; spool `<state dir>/spool/<collection>`, or
`--spool`), both locks of the collection (the shared one and the exclusive
ingestion lock, "One ingestion of a collection at a time" below) held on one
vault session from plan to load; only when that session no longer holds them
once embedding is done (it rarely outlives hours of embedding on a laptop)
does load take them again on a new session; it checks the collection's
recorded identity (below) before the model is loaded. Plain `vault --corpus company` stays refused (exit 2), naming
the stages.

- **`plan`** (vault, no Qdrant) selects what the collection has not ingested:
  the vault source's anti-join against `rag_ingestions` for the collection,
  restricted to the Markdown rows (`text/markdown`), the doc types and the year
  window (`--years YYYY-YYYY` or `YYYY`, or `--year-min` / `--year-max`), at
  most `--limit` filings, in `doc_id` order. It writes the **work list**
  (JSON Lines: `doc_id`, `local_path`, `sections_path`, `payload`, `title`,
  `collection`), with paths relative to the corpus data root so the list travels
  with the files. The payload is the vault row's ([Qdrant payload](#qdrant-payload));
  the title is the MCP's `filing_title` format, from the payload's `company`,
  `sec_form`, `period_of_report` and `date` (the filing date): `MICROSOFT CORP
  10-K for the period ended 2022-06-30, filed 2022-07-28` (`<company> <form>,
  filed <date>` without a period). A row it cannot plan (no `sections_path`, a
  path the documents contract refuses, no `company` or `sec_form`) is left out,
  named on stderr and in the report (`docs_refused_plan`,
  `refused_plan_doc_ids`).
- **`embed`** (no vault, no Qdrant: a rented GPU needs the work list, the
  Markdown and sidecars under `COMPANY_CORPUS_ROOT` or `--root`, and the
  model files) chunks each filing section by section (chunking v2 with
  `min_chunk_word_count=0`: plain v2 drops short Items, and the gate would
  then refuse every real 10-K), leaves out the exhibit types of
  `DATA_ORCHESTRATOR_SKIP_EXHIBIT_TYPES`, runs the **coverage gate**
  (`DATA_ORCHESTRATOR_COVERAGE_MAX_MISSING_LINES`,
  `DATA_ORCHESTRATOR_COVERAGE_CHECK_DIGIT_LINES`), embeds the chunks (dense
  e5, torch; sparse BM25, fastembed) and writes **one spool file per filing**,
  `<spool>/<doc_id>.npz`, atomically. Each section's points carry as
  `source_url` the URL of the section's own source document (the sidecar's
  `sources[].url` of its `source`: an exhibit filed as its own document cites
  that document, an Item the primary document; spec 5.9), and `document_url`
  stays the row's (the primary document); a part of a split complete
  submission (before ~2001, empty url) keeps the row's `source_url`. A
  filing whose spool reads cleanly, with the same model, chunking and BM25
  parameters and the work item's payload on its points is skipped; a spool that
  fails to read (a killed process), was made with other parameters or carries
  another payload is written again (`spools_rewritten`). The payload covers the
  Markdown (`sha256`), the sidecar (`sections_sha256`) and every corrected field
  (a date, a name, `accepted_at`): a filing converted again, or whose vault row
  was corrected before a new `plan`, is embedded again. Not compared: the keys
  the engine writes itself and `source_url` (a section's points carry their own
  document's); the order of the keys and a null in place of an absent key are no
  difference. A filing the gate refuses gets no spool and is
  counted apart (`docs_refused_coverage`, named in
  `refused_coverage_doc_ids` and on stderr with the section and the lines
  lost). Every refusal is also written whole, one JSON line each (`doc_id`,
  `section`, `missing`, every lost line in `missing_lines`, `message`,
  `run_started_at`), to `coverage-refusals.jsonl` in the spool directory,
  appended run after run: the report names only the first
  `DATA_ORCHESTRATOR_REPORT_DOC_IDS`. A missing file, a sidecar that does not
  tile the Markdown or of another schema, or a Markdown or a sidecar whose
  bytes do not hash to the work item's `sha256` or `sections_sha256` (converted
  again since plan: plan again) fails that filing, named; the run goes on. A
  row without `sections_sha256` has no sidecar check. A filing that fails or is
  refused by the gate has its earlier spool, which did not match, removed
  (`spools_removed`, on stderr when not 0): `load` never picks up the spool
  of an earlier Markdown for it. A spool that matched is never touched. Its report is
  appended to `<state dir>/runs.jsonl` (no vault). It also prints and
  reports (`bm25_terms`: `chunks`, `mean`, `median`, and the `avg_len` the
  spools were encoded with) the **BM25 term count of the chunks** of the
  spools it wrote or kept, read back from the sparse vectors: the measure
  `RAG_ENGINE_SPARSE_AVG_LEN` is set from (the 25 pilot 10-Ks: mean 83.4,
  median 60).
- **`load`** (vault and Qdrant) creates or checks the collection
  (`core.prepare_collection`: the hybrid layout and the company payload
  indexes), then per filing: already in `rag_ingestions` for the collection:
  skipped (its leftover spool removed); no spool: counted (`docs_no_spool`);
  a spool whose points carry another payload than the work item's (embedded
  before the filing was converted again, or its row corrected, and planned
  again; same comparison as `embed`) is refused by name, with the keys that
  differ (`SpoolError ... (identity): ...`), a failed filing: run `embed` again
  (a spool with no point carries no payload and cannot be checked);
  else the spool is upserted (`rag_engine.spool.load_spool`), then the filing
  is recorded in `rag_ingestions` (chunk count; `embedding_version`
  `e5-prefixes-v1+chunking-v2+min_words=0+year_row_alone+Qdrant/bm25@<revision, 7 digits>`), then the
  spool is deleted unless `--keep-spool` / `DATA_ORCHESTRATOR_KEEP_SPOOL`
  (a spool that cannot be deleted is named and counted,
  `spools_not_removed`, never a failure: the filing is in). A `--spool`
  directory that does not exist is a usage error (exit 2), as is a work list
  planned for another collection (`--collection` forgotten on `load`, say: the
  filings already in the default collection would be skipped and their spools
  deleted). A work list written before `plan` recorded the collection is loaded
  as before, with a warning that it was not checked.
  **Any error before the record means not loaded**: no record, the spool is
  kept, the filing is named, and the next run loads it again (point ids are
  deterministic: loading twice changes nothing). A spool replaces every
  point of its `doc_id`; a spool with no chunk removes them. Both locks of the
  collection (shared, and the exclusive ingestion lock) are checked before
  each filing, as in an ingest run.

**The collection records what its vectors depend on**: the dense model and
the revision the embed host requested it at, the chunking profile and the BM25
parameters (model, revision, language, `k`, `b`, `avg_len`, token length), in
the Qdrant collection's metadata (key `data_orchestrator_identity`). The dense
revision is the embedder's own `model_revision`: rag-engine's torch backend
loads `intfloat/multilingual-e5-base` at the commit its ONNX query side is
pinned to (`rag_engine.embedding.ONNX_MODELS`), so two embed hosts load the
same snapshot whatever the Hub's `main` is. Only the commit is pinned (the
torch weight files are not hashed as the ONNX ones are). A model the engine
does not pin (no revision, or a branch name) cannot define a collection:
`embed` and `--pipeline` exit 2 before any work. The chunking is recorded as
`v2+min_words=0+year_row_alone` (the v2 profile of rag-engine 0.3.1, years row repeated alone, and its override; a new cut gets a new label). The first `load` records the
load host's settings once a spool matches them; from then on a spool is
loaded only if it carries the recorded values: a spool embedded with another
`RAG_ENGINE_SPARSE_AVG_LEN` (a GPU host whose `.env` differs, say) is refused
by name (`SpoolError ... (identity): sparse_parameters ...`), never mixed in;
`--pipeline` refuses to start when this host's settings differ. A collection
that holds points but records no identity is refused whole (exit 1). **A
collection with no point** (a first load that failed after recording, say)
does not hold its identity: the next load records its own settings again.
`rag_ingestions` records each filing with the `embedding_version` of the
collection's identity, not of the load host's settings. **Set
`RAG_ENGINE_SPARSE_AVG_LEN` to the corpus mean measured by the pilot before
the big run**, on every host.

**The pilot goes into a scratch collection**, never `company-e5b-v2`: its
first load would record the default `avg_len` (256.0) there, and every spool
of the big run (encoded with the measured mean) would then be refused.

```bash
data-orchestrator plan --corpus company --years 2024 --limit 20 --collection company-e5b-v2-pilot --out pilot.jsonl
data-orchestrator embed --work pilot.jsonl --spool pilot-spool
data-orchestrator load --work pilot.jsonl --spool pilot-spool --collection company-e5b-v2-pilot
```

Read `bm25_terms.mean` from the embed report (or its summary line), set
`RAG_ENGINE_SPARSE_AVG_LEN` to it in the `.env` of every host, then run the
big one into `company-e5b-v2`. To reset a collection whose recorded identity
is wrong (a pilot run into it by mistake): drop the Qdrant collection, then
delete its rows of the ledger, or the anti-join of `plan` would skip those
filings for ever:

```sql
DELETE FROM rag_ingestions WHERE collection = 'company-e5b-v2';
```

**Long runs: slice them.** Spools are deleted only by `load`, and a 10-K
spool weighs about 3.5 MB (88.4 MB for the 25 pilot 10-Ks): ten years of
10-Ks is about 18 GB of spool before the first load, more for the earlier
years. Run the big job by year slices (`--years 2025`, then `2024`, ...),
each `plan` / `embed` / `load` (or `--pipeline`) to the end before the next,
or run the split stages and `load` after each `embed` slice. Check the free
disk before each slice.

**Reports and outcomes** follow the other runs ([Run
reports](#run-reports-and-exit-codes)): one report per stage (`command`
`plan`, `embed` or `load`; the pipeline writes the three), with `docs_seen`,
`docs_new`, `docs_failed`, `docs_skipped`, `docs_empty`,
`docs_refused_coverage`, `chunks_written` and the coverage sums
(`coverage_lines`, `coverage_missing`). The coverage and plan refusals are
counted apart from `docs_failed` and named, and count as failures for the
outcome, as a refused `local_path` does: a stage that refuses more than the
degraded ratio exits 3. `rag_ingestions` has no column for the coverage
result: it is in the spool (kept with `--keep-spool`) and summed in the run
report.

**On a rented GPU**: run `plan` on the Mac, carry the work list with the
Markdown and sidecars it names (and the model cache) to the GPU, run `embed`
there with the same `RAG_ENGINE_SPARSE_*` settings, carry the spool back,
run `load` on the Mac.

### Path resolution convention

The vault stores each document's `local_path` **relative to its corpus data
root** (the directory holding `manifest/` and `raw/`; documents contract), e.g.
`raw/ecb/A1/2022/<doc_id>.pdf` or `raw/0000320193/A1/2024/<doc_id>.pdf`. A
corpus's root env key (`CB_CORPUS_ROOT`, `COMPANY_CORPUS_ROOT`) names that
directory on this machine, and `routing.resolve_local_path(corpus,
local_path)` joins the two.

Before joining, a `local_path` the contract refuses
(`vault_contract.is_bad_local_path` with `transition=False`, as the vault
ingests: absolute, a `..`, `.` or empty segment, a drive or a scheme, a
backslash, an invisible character, a leading `~`, a leading `data/`) raises
`routing.BadLocalPath`: it is never joined with a root nor read. So does a
plain path that leaves the root all the same through a **symbolic link**: the
joined path is resolved (every link followed, the root's own included) and
must stay under the resolved root. The vault source skips such a row, names
its `doc_id` in a warning, counts it in the run report (`docs_bad_local_path`,
`bad_local_path_doc_ids`; [Run reports](#run-reports-and-exit-codes)) and
counts it as a failure for the outcome; the probe skips it. The vault refuses
a bad path at ingestion, so the first check is a second line of defence; the
link check is this machine's.

**Before the first run on a machine** (the NAS, the Mac), check that nothing
under `CB_CORPUS_ROOT` or `COMPANY_CORPUS_ROOT` that the vault's paths go
through (`raw/` and its subfolders) is a symbolic link pointing outside that
root, e.g. `find "$COMPANY_CORPUS_ROOT/raw" -maxdepth 3 -type l`: every
document behind such a link would be skipped and the run degraded. A root that
is itself a link is fine (it is resolved first).

Central-bank manifests gave `local_path` relative to the repository
(`data/raw/...`) before the contract. That form is refused now (no `data/` is
stripped): every live vault row was rewritten on the contract (0 rows under
`data/` on 2026-11-20).

## Usage

Each block below is one command, without comments, so that it can be pasted
as it is into any shell (the default shell of macOS, zsh, does not read a `#`
typed at the prompt as a comment).

Vault-selected ingestion (recommended): whatever the vault knows for a corpus
that the target collection has not ingested yet.

```bash
data-orchestrator vault --corpus central-bank
```

Disk-fallback ingestion, bypassing the vault entirely (its own file ledger, no
`rag_ingestions` read or write) — useful before a corpus is onboarded to the
vault.

```bash
data-orchestrator cb_corpus --banks ecb --no-vault
```

The company (SEC EDGAR) filings, Markdown cut by section, into the hybrid
`company-e5b-v2`: plan, embed and load on one host (the Mac), files read under
`COMPANY_CORPUS_ROOT` (see [Company filings](#company-filings-plan-embed-load)
for the three stages run apart).

```bash
data-orchestrator vault --corpus company --pipeline --years 2016-2025
```

Facts probe: fills `has_text_layer` / `page_count` for a corpus's documents
(feeds the OCR policy; safe to re-run, only unprobed rows are touched).

```bash
data-orchestrator probe --corpus central-bank
```

Date metadata of the ingested documents, vault to Qdrant, without
re-embedding (dry run; `--write` applies; see
[Correcting dates in Qdrant](#correcting-dates-in-qdrant-sync-metadata)).

```bash
data-orchestrator sync-metadata --collection central-bank-e5b-v1
```

Forced OCR instead of the engine's page-by-page detection (needs
`TESSDATA_PREFIX`, see the flags below).

```bash
data-orchestrator vault --corpus central-bank --ocr always
```

> Equivalent module form: `python -m data_orchestrator.cli vault --corpus central-bank`

### Useful flags

| flag | meaning |
|---|---|
| `--corpus NAME` | vault corpus to operate on (default `central-bank`; `company` for the company corpus) |
| `--no-vault` | (cb_corpus) use the local JSON-lines file ledger instead of the vault's `rag_ingestions`, and append the run report to `state_dir()/runs.jsonl` (no vault state is read or written). Rejected for the `vault` source and for `probe` (exit 2): both always read and write the vault |
| `--ledger PATH` | (cb_corpus with `--no-vault`) path of the file ledger (default `state_dir()/<collection>.jsonl`); ignored by the other ingest runs, rejected for `probe` (exit 2) |
| `--ocr auto\|always\|never` | OCR for scanned pages, passed to the engine as is. `auto` (default): OCR runs page by page where needed, **only if the host switches are on** (`ENABLE_OCR=true` and `TESSDATA_PREFIX` set), else no OCR; `always`: every page, whatever `ENABLE_OCR` says — `TESSDATA_PREFIX` must be set, else the run is refused before any work (forced OCR needs the language data: set it, or use `auto` or `never`; exit 2); `never`. The run's `OCR:` line says which applies |
| `--collection NAME` | target Qdrant collection (default: `{corpus}-{model_tag}-v1` via `routing.collection_name` — the same resolution for every source, using `--corpus` or the source's implied corpus) |
| `--source-codes a,b` | (vault source) only these `source_code` values, e.g. `ecb,fr` |
| `--doctypes C1,A3` | only these doc-type codes of the corpus (cb_corpus, vault): a code means something only with its corpus (`A1` is a rate decision in `central-bank`, a 10-K in `company`) |
| `--languages en,fr` | (vault source) only these language codes |
| `--year-min` / `--year-max` | inclusive year bounds (cb_corpus, vault) |
| `--banks a,b` | (cb_corpus source) only these bank codes |
| `--groups a,b` | (cb_corpus source) comma list of doc groups, e.g. A,C |
| `--root PATH` | (cb_corpus source) corpus root override |
| `--limit N` | stop after N newly ingested docs; for `probe`, probe at most N documents; for `sync-metadata`, examine the first N ledger documents in `doc_id` order (`N >= 1`; `0` or negative is an error, exit 2) |
| `--progress-every N` | progress line every N documents (`N >= 1`, default 25) |
| `--no-resume` | (disk sources) ignore the resume ledger, re-ingest everything. **Rejected for the `vault` source** (exit 2), by design: its resume *is* the `documents`/`rag_ingestions` anti-join, and a policy change means a fresh collection — re-ingest into a new `--collection` name. Re-ingesting into the same collection would leave stale chunks behind when the new chunking yields fewer chunks than the points already stored. Also rejected for `probe` (exit 2), which is resumable by construction |
| `--count-only` | just count matching documents, do not ingest (cb_corpus, vault; **rejected for `probe`**, exit 2); for `vault`, also the unsupported documents and their per-source split. A NULL `source_code` is counted under the corpus name — the label the run report's `sources[]` uses (`core.source_label`) — and a NULL `doc_type` as `unknown`. No run report, no `Qdrant:` line |

The flags of `sync-metadata` (`--write`, `--doc-ids`, `--csv`,
`--page-size`, `--doc-batch`, `--include-title`, `--include-links`,
`--create-indexes`) are
listed in [its section](#correcting-dates-in-qdrant-sync-metadata); any of
them on another command is an error (exit 2).

`--include-html` was removed (argparse rejects it, exit 2): the engine has no
HTML reader, so every such file was a per-document error. HTML is converted to
`.md` or PDF upstream before it reaches the engine.

## Supported document types

`routing.MIME_EXTENSIONS` is built from the extensions the pinned rag-engine
reads (`rag_engine.chunking.SUPPORTED_EXTENSIONS`; the engine dispatches on
the file extension) and this repo's mime type for each:

| mime type | extension |
|---|---|
| `application/pdf` | `.pdf` |
| `text/markdown` | `.md` |
| `text/plain` | `.txt` (read as markdown) |
| `text/csv` | `.csv` |
| DOCX (`application/vnd.openxmlformats-officedocument.wordprocessingml.document`) | `.docx` |
| XLSX (`…spreadsheetml.sheet`) | `.xlsx` |
| PPTX (`…presentationml.presentation`, via markitdown) | `.pptx` |

`text/html` is deliberately absent. The default list is the whole table;
`DATA_ORCHESTRATOR_SUPPORTED_MIME_TYPES` narrows it (entries trimmed,
lower-cased, de-duplicated; an unknown type → exit 2). When a new rag-engine
pin reads another format, `tests/test_routing.py` fails until
`routing._EXTENSION_MIME` names its mime type.

A vault row is selected iff its `local_path` ends (case-insensitive, trailing
whitespace trimmed) with a supported extension **and** its `mime_type` is NULL
or supported. Mime values are normalised first: lower-cased, parameters
dropped (`text/plain; charset=utf-8` → `text/plain`), whitespace trimmed, blank
= NULL. So a supported mime on another extension (`application/pdf` +
`.html`) and a row with no `local_path` are unsupported. Unsupported rows are
never offered to the engine and never degrade a run. A vault run reports them
three ways: `totals.docs_unsupported` (the sum); `docs_unsupported` on each
`sources[]` entry (`0` when none) — `sources[]` lists only the source codes
the run actually touched, so a source code with only unsupported documents is
not there; and the full per-source split, every source code included, as
`unsupported_by_source` (a JSON object, keys sorted in the report — Postgres JSONB keeps its own key order — stored in
`runs.extra->'unsupported_by_source'`, written on every vault run, `{}` when
there are none; a fatal run keeps it when the count was computed before the
failure). A NULL `source_code` is filed under the corpus name, as for
the ingested ones. Before each run that has any, the CLI prints
`Skipping N document(s)…` with the count. Disk sources report none of these keys (they cannot know).

## The write protocol

Every document's Qdrant points are upserted **before** its `rag_ingestions`
record is written — never the other way round, and batching never spans
documents. That order makes the invariant **`rag_ingestions ⊆ Qdrant`** hold
at all times: if the process crashes between the two writes, the vault simply
under-claims that one document, and the next resume pass re-ingests it. Point
ids are deterministic (derived from `doc_id`, `page`, `chunk_number` by
`rag_engine.schema.point_id`), so a
re-ingested document's points overwrite in place instead of duplicating —
resume is a pure retry, not a special code path. A failed write is not undone
either: the document is not recorded, and the next run writes it again. The drift audit
is `reconcile` ([below](#auditing-qdrant-against-the-ledger-reconcile)); the cleanup
of soft-deleted documents is not built.

### What Qdrant does not follow yet

The ledger and the collection agree on *which* documents were ingested; they
do not keep Qdrant in step with what changes in the vault afterwards. Until
the fix of RAG chantier 2 (sha256 in `rag_ingestions`, re-selection on a
changed sha256, delete before re-upsert):

- **A recorded document is not offered again.** The `vault` source, and
  `cb_corpus` when it resumes, select by an anti-join on `rag_ingestions
  (corpus, doc_id, collection)` (or the local ledger with `--no-vault`), which
  stores no sha256: a corrected or reconverted file keeps its old points.
  Only the date metadata can be aligned afterwards (`sync-metadata`), or
  named documents embedded again (`reembed`,
  [below](#re-embedding-named-documents-reembed)). `cb_corpus --no-resume`
  ingests everything again, which is where the next point applies.
- **`ingest_document` is append-only.** The `vault` and `cb_corpus` sources
  write through `rag_engine.ingest.ingest_document`, which only upserts: when
  a document is ingested again and now cuts into fewer chunks, the points of
  the old chunks beyond the new ones stay in the collection. The company
  `load` stage is different: `rag_engine.spool.load_spool` deletes the
  document's other points after the upsert.
- **A deleted document stays searchable.** Nothing deletes points when the
  vault sets `deleted_at` or a `documents` row goes. `sync-metadata` reports
  such a document as `missing-in-vault`, and a document recorded with points
  of which the collection holds none as `missing-in-qdrant`; either makes it
  exit 3
  ([its exit codes](#correcting-dates-in-qdrant-sync-metadata)).

To rebuild a collection that has drifted, drop it, delete its ledger rows
(the SQL below) and ingest again.

`rag_ingestions` names a collection, not the Qdrant that holds it. So before
their first write the `vault` source, `load` and `--pipeline` compare the two:
when the ledger records documents with points in the collection and this Qdrant
holds no point of it (`QDRANT_HOST` names another instance, a volume was lost),
the run stops with exit 1 (`MissingPointsError`) and writes nothing. Going on
would write the new documents there and record them as done, and the right
Qdrant would never be offered them. A collection the ledger does not know (a
first run) or knows only by empty documents (`chunk_count` 0) passes;
`--count-only` and `plan` never ask Qdrant. **To build a lost or dropped
collection again**, delete its ledger rows first, then run the ingestion:

```sql
DELETE FROM rag_ingestions WHERE collection = '<collection>';
```

The check sees an absent or empty collection only: an older copy that holds some
points passes, and `sync-metadata` lists what it lacks (`missing-in-qdrant`).
The `cb_corpus` disk source is not checked.

## Run reports and exit codes

Every ingest run (`vault`, `cb_corpus`) and every company stage (`plan`,
`load`, and `embed`, which appends to `state_dir()/runs.jsonl`: it has no
vault; see [Company filings](#company-filings-plan-embed-load)) writes a
telemetry row to the vault's `runs` table (or appends `state_dir()/runs.jsonl` with
`--no-vault`): run id, `corpus`, per-source counters and the outcome — on a
fatal error too, best effort (a vault that cannot be reached cannot record it;
the failure is said on stderr, `warning: failed to write run report to vault:`
or, with `--no-vault`, `warning: failed to append run report:`). A fatal
error in the middle of a run (a refused API key on a write, a source that
stops answering) reports what was done before it: `totals` and `sources[]`
count the documents seen, ingested and failed up to the failure, as
`rag_ingestions` records them (the document being written when a key is
refused is counted as seen, neither new nor failed), with `outcome` `failed`,
`exit_code` 1 and the reason under `fatal`. The report is written first; then
the counts are printed under `Interrupted by a fatal error. Before it:`
(`Done.` opens the summary of a run that reached its end, and only that one),
then the `error: fatal:` line. When standard output is itself what failed (the
command piped into a reader that has gone, e.g. `| head`), the counts cannot
be printed: the report is written all the same and the exit code stays 1. A
fatal error before the first document reports zeros and prints no summary. **No report**
is written by `--count-only`, by `probe`, by `sync-metadata`, or by a run stopped by a pre-flight
error (exit 1 or 2, before any work). Exit codes are honest:

- `0` **ok**;
- `3` **degraded** (for `sync-metadata`, drift it does not correct: see
  [its exit codes](#correcting-dates-in-qdrant-sync-metadata)) when (a) nothing was ingested while attempts failed, or
  (b) `docs_failed / docs_attempted` exceeds the ratio, where
  `docs_attempted = ingested + empty + failed` (resume skips excluded). The
  ratio is `DATA_ORCHESTRATOR_DEGRADED_FAILURE_RATIO`, default `0.10`; `0` =
  any failure degrades, `1` = rule (b) off. `docs_unsupported` never degrades;
  the documents the `vault` source skipped for a bad `local_path`
  (`docs_bad_local_path`, below) and the documents the `cb_corpus` source
  skipped for a manifest row the contract refuses (`docs_refused_contract`,
  below) count as failed in (a) and (b), so a run where they pass the ratio is
  at least `degraded`;
- `1` **failed**: a fatal error (e.g. Qdrant unreachable; a refused API key,
  at setup or in the middle of a run; a Qdrant that holds no point of a
  collection the ledger records documents in, [above](#the-write-protocol); an
  embedding model whose dimension is
  not the declared one; a collection that is not a single unnamed vector of
  the model's dimension with cosine distance — another dimension, another
  distance, named vectors: refused before any document, whether it
  pre-existed or a concurrent run just created it, as
  `error: fatal: CollectionMismatchError: collection '<name>': expected a
  single unnamed 768-d vector with Cosine distance, found <what>: use another
  --collection`); also a
  pre-flight error (unknown `--corpus`, missing corpus root or `--root`, a
  cb_corpus root without manifest), with no report; also a vault failure
  (missing `DATABASE_URL`, unreachable database, failing query) under `probe`
  or `vault --count-only`, said as `error: fatal: <Type>: <message>` (no
  traceback, no report);
- `2` **usage/config error**, before any work and with no report: bad
  arguments (argparse), `--limit`/`--progress-every` below 1, `--no-vault` or
  `--no-resume` on the `vault` source, `--count-only`, `--no-vault`,
  `--no-resume` or `--ledger` on `probe`, a missing `DATA_ORCHESTRATOR_DOTENV`
  file, an invalid `DATA_ORCHESTRATOR_SUPPORTED_MIME_TYPES` or
  `DATA_ORCHESTRATOR_DEGRADED_FAILURE_RATIO`, and, on an ingest run, a set
  `QDRANT_PORT` that is not a plain integer in `1..65535`, an invalid engine
  setting (`RAG_ENGINE_*`, `QDRANT_HTTPS`, `DATA_ORCHESTRATOR_EMBEDDING_DIM`,
  a model other than the default without its dimension), a
  `RAG_ENGINE_BACKEND` other than `torch`, or `--ocr always` without
  `TESSDATA_PREFIX` (forced OCR needs the language data, whatever the
  selection holds).

A per-document failure is listed in the run summary as `<Type>: <message>`
with the engine's error types (`UnsupportedFormatError`, `ValueError` for a
reserved payload key, the parser's or the Qdrant client's own error
otherwise).

`runs.corpus` is now written on every report (success and fatal, all
sources). **Caveat:** the vault health views `runs_sources`,
`sources_without_cadence` and `source_health` group on `(corpus,
source_code)` without filtering on `tool`; until the vault follow-up filters
them on the crawler tools, orchestrator runs count there as crawler runs of
the sources they list. Only the source codes a run actually touched appear in
`runs.sources` (the full unsupported split lives in
`extra->'unsupported_by_source'`, which those views do not read), but a run
still touches every source code its selection covers: until the views filter
on `tool`, scope the first real runs with `--source-codes`.

Report fields that have no column of their own are swept into `runs.extra`
(JSONB, NULL when there are none), the same rule the vault's runs ingester
applies to central-bank-corpus's `runs.jsonl`. A `vault` run carries
`unsupported_by_source` (even `{}`) whenever its unsupported count was computed
— every successful one, so a successful `vault` run's `extra` is never NULL;
a disk source's successful run has a NULL `extra` (unless it skipped refused
manifest rows, below). A fatal run's reason is
`extra->>'fatal'` (capped at 500 characters, the key central-bank-corpus
writes); rows written before 2026-11 carry it as `extra->>'error'`, so a reader
covering both uses `coalesce(extra->>'fatal', extra->>'error')`. A `vault` run
that skipped documents for their `local_path` ([Path resolution
convention](#path-resolution-convention)) carries `docs_bad_local_path` (how
many, on success and on a fatal error alike) and `bad_local_path_doc_ids` (the
first `doc_id`s: 20 by default, `DATA_ORCHESTRATOR_REPORT_DOC_IDS`) in `extra`,
and says so once on stderr (`warning: N document(s) skipped, never read: …`);
they are absent from a run without any. Likewise a
`cb_corpus` run that skipped documents for a manifest row the documents
contract refuses ([cb_corpus](#cb_corpus--the-central-bank-corpus)) carries
`docs_refused_contract` (how many, on success and on a fatal error alike),
`refused_contract_doc_ids` (the first `doc_id`s, as many as for
`bad_local_path_doc_ids`) and `refused_contract_reasons` (each
`vault_contract` reason with the number of rows it refused; contract 1.1.0
added `legacy_key`, so a reader of these reports may meet a reason a 1.0.0
list does not name) in `extra`, with the same stderr warning.
`totals.docs_failed` stays the engine's count.

## Collections & embedding model

Collections are named by the orchestrator, one per `(corpus, embedding
generation)`:

```
{corpus}-{model_tag}-v{n}
```

e.g. `central-bank-e5b-v1`. The embedding model defaults to
`intfloat/multilingual-e5-base` (768-d) and is overridable via `DATA_ORCHESTRATOR_EMBEDDING_MODEL`
(used by CI to swap in a tiny model for integration tests). Bump `n` (or the
`EMBEDDING_VERSION` policy tag in `routing.py`) when chunking/embedding
*policy* changes, not just the model name.

One resolution serves the model that embeds, the collection name and the
`embedding_model` of `rag_ingestions`: `DATA_ORCHESTRATOR_EMBEDDING_MODEL`,
else the engine's `RAG_ENGINE_MODEL`, else the default. The engine wants the
vector dimension declared (it compares it with the loaded model and refuses a
difference): 768 for the default model, `DATA_ORCHESTRATOR_EMBEDDING_DIM`
(else `RAG_ENGINE_DIM`) for any other, which is then required — e.g.

```bash
DATA_ORCHESTRATOR_EMBEDDING_MODEL=sentence-transformers/paraphrase-albert-small-v2
DATA_ORCHESTRATOR_EMBEDDING_DIM=768
```

Passages are embedded with the `passage: ` prefix (the engine's
`RAG_ENGINE_PASSAGE_PREFIX`, leave unset: another prefix produces vectors that
do not match a collection built with this one).

A collection is created on first use as one unnamed cosine vector of the
model's dimension. An existing collection is checked before any document and
refused when it is anything else: another dimension, named vectors, or **a
distance other than cosine**.

**Per-corpus routes** (`routing.ROUTING`). Each corpus's route gives the
`v<n>` of its default collection and its layout:

| corpus | default collection | layout | section doc types |
|---|---|---|---|
| `central-bank` | `central-bank-e5b-v1` | one unnamed cosine vector | none |
| `company` | `company-e5b-v2` | hybrid: the engine's `CollectionLayout` (named dense vector `dense`, sparse BM25 vector `bm25` with IDF, int8 scalar quantisation, all of it on disk unless `DATA_ORCHESTRATOR_QDRANT_PLACEMENT=ram`; original vectors, payload and sparse index always on disk; `entity_value` as tenant: one company's chunks are stored together, in a collection created since that setting) | `A1` (10-K Markdown cut by section, with its `sections_path` sidecar) |

`--collection` changes the name, never the layout: the corpus decides it.
`core.prepare_collection` creates or checks a collection with its route's
layout before anything is written: a hybrid collection then gets the company
payload indexes (`rag_engine.store.COMPANY_INDEXES`: `doc_id`,
`entity_value`, `doc_type`, `sec_form`, `section`, `section_kind`,
`language`, `date`, `date_start`, `date_end`, `accepted_at`, `year`), and
`sync-metadata` reads and creates that list on any collection of named
vectors (the list follows the collection, not `--corpus`). A new single-vector
collection (one that holds no point yet) gets the engine's default list
(`PAYLOAD_INDEXES`, `date_start` and `date_end` included: without them a
search in `auto` mode filters on `date` alone and misses a document dated to
a month or a year); one that holds points is left as it is, its missing
indexes are created by `sync-metadata --create-indexes`. A `company-e5b-v2` that
exists as one unnamed vector is refused (`CollectionMismatchError ...: use
another --collection`), as is the single-vector path into a hybrid
collection. The exhibit sections of a filing named by
`DATA_ORCHESTRATOR_SKIP_EXHIBIT_TYPES` (default `EX-31`, `EX-32`, `EX-10`)
are stored in the Markdown but not embedded.

## Qdrant payload

Every chunk's Qdrant point carries:

| field | source |
|---|---|
| `doc_id`, `corpus`, `source_code`, `doc_type`, `title`, `date`, `year`, `language`, `sha256`, `provenance` | vault (`documents`, merged with corpus-specific `extra`) |
| `document_url`, `source_url`, `mime_type` | vault (`documents`): the addresses a citation links back to (`document_url`: the document itself, whatever its type; `pdf_url` until 2026-11), and the document's type |
| `date_precision`, `date_kind`, `entity_scheme`, `entity_value` | vault (`documents`), columns of the documents contract, after every earlier column (`date_precision`: `day`/`month`/`year`, absent = not stated; `date_kind`: `meeting`/`publication`/`period`; `entity_*`: the company a document is about, e.g. `cik` / `0000320193`). Central-bank rows carried the first two in `extra` before the contract, under the same names and values: the points ingested then need no rewrite, with two exceptions by the contract: the precision of an undated row is dropped (7 public central-bank rows) and a blank title is absent (110 public rows; `title` is compared only with `sync-metadata --include-title`). See [SYNC-METADATA.md](SYNC-METADATA.md#after-the-documents-contract-vault-12ffd11-or-later). A NULL one removes the same key of `extra`, like any column |
| `date_source`, any other key of `extra` | vault `extra`, copied as given, except the keys dropped by design (below) |
| `filename`, `page`, `chunk_number`, `text` | engine (chunking output; `page` only for formats with pages) |
| `ingestion_date` | engine — one ISO timestamp per document, shared by all of its points |
| `date_start`, `date_end` | engine, derived from `date` and `date_precision` (absent without a readable `date`): the first and the last day the document is dated to, RFC 3339 at midnight UTC (`2016-07-01T00:00:00Z` / `2016-07-31T00:00:00Z` for a `month` date of July 2016; a precision that is absent or not one of the three is read as a day) |

A NULL column is left out (and removes the same key of `extra`: a column
always wins).
An empty or whitespace-only value of any column but the identity and the codes
(`doc_id`, `corpus`, `source_code`, `doc_type`, `language`, `provenance`)
counts as NULL, as the contract reads it (`split_row`); a vault row stored
before the contract may still hold one (2,294 central-bank rows have
`source_url: ""`, which is no link). A key of
`extra` whose value is null is left out (not counted, even a reserved one). The keys of `extra` named by
`DATA_ORCHESTRATOR_PAYLOAD_DROP_EXTRA_KEYS` (default `html_path`, a path on
the producer's machine; `alt_urls` and `alt_source_urls`, lists of other
addresses of the document; `local_path`; the company corpus's artefact paths
`pdf_path`, `text_path`, `primary_path`, `submission_path`, `sections_path`,
`markdown_path`; and `sources`, the inventory of a filing's EDGAR documents,
which stays in the vault) are **dropped by design**: never sent, never
counted as reserved keys. The `cb_corpus` disk source builds the
same payload from the manifest (see [its section](#cb_corpus--the-central-bank-corpus)).
Points ingested before the links were sent (no `document_url`, an
`html_path`) are aligned by `sync-metadata --include-links`.

**`pdf_url` became `document_url` (2026-11).** The vault source and
`sync-metadata` read `document_url` only (every vault has run the rename), and
a manifest row's address is its `document_url` only. Since the contract's
transition cleanup `pdf_url` and `bank_code` are ordinary keys for the vault
source and the payload functions: a vault row that still held one in `extra`
would carry it onto its points as given. No new one can appear: since contract
1.1.0 the vault refuses a manifest row carrying either (`legacy_key`), and so
does the `cb_corpus` disk source.

This is rag-engine's payload schema v2 (`rag_engine.schema`): schema v1, the
payload this repo assembled itself before 2026-11, plus `date_start` and
`date_end`, written after every key of v1. Points written under v1 (the whole
of `central-bank-e5b-v1` before `sync-metadata`) have neither; a search in
the engine's `auto` mode keeps reading their `date` until they get them (see
[Correcting dates in Qdrant](#correcting-dates-in-qdrant-sync-metadata)).
What was shown about the switch: with
the same versions of the libraries that decide text and vectors (chunknorris
and its PDF library PyMuPDF, sentence-transformers, torch, transformers, the
revision of the embedding model) and the same device, the same documents give
the same point ids, the same payloads and the same vectors. It was checked (i)
on a committed fixture with a deterministic test embedder and OCR off
(`tests/test_engine_parity.py`), (ii) end to end, old code against new code,
on PostgreSQL and Qdrant with a real small model, and (iii) with OCR on, in
English, on generated documents. Two payload differences are declared: invalid
UTF-8 in a text file is replaced by U+FFFD (it was dropped), and a reserved
key found in a document's free metadata is dropped (a stray `page` on a
document without pages used to be kept; see below). Since the schema v2 pin
the parity test checks the captured v1 points plus exactly `date_start` and
`date_end` (computed by the test itself, not by the engine), and nothing
else: same ids, same vectors, every other key with its value and position.
Another version of one of
those libraries, or another device, is outside what was checked:
[MIGRATION.md](MIGRATION.md) says how to keep the versions and how to validate
on real data. The key is `chunk_number`, not `chunk_index`.

### Reserved payload keys

The engine writes `doc_id`, `filename`, `chunk_number`, `ingestion_date`,
`text`, `page`, `context`, `section` and `section_kind` itself (the last
three since rag-engine 0.3.0, on section points), derives `date_start` and
`date_end`, and
**refuses** metadata that sets one of them (a `doc_id` equal to the
document's is accepted). Policy of this repo, applied where metadata it does
not own enters:

- **vault source**: such a key in `documents.extra` is left out of the payload
  (the vault's own columns are never dropped; `doc_id` always comes from its
  column);
- **cb_corpus source**: such a field in a manifest row (outside the vault's
  columns, so in what the vault would store as `extra`) is left out, as in the
  vault source.

Each key left out is counted: the run summary warns (`warning: N metadata
key(s) reserved for the engine were left out of the payloads (filename x2,
…)`) and the run report carries `totals.payload_keys_dropped` (present only
when it is not zero). It never changes the outcome or the exit code: a stray
key must not fail a document. A `SourceItem` built by hand with a reserved
key is not rewritten: the engine refuses that document (`ValueError`, one
per-document error).

## Operational note: fresh database

On a fresh database, the **vault's own ingestion service must run at least
once before this orchestrator** — its DDL train is what creates the
`rag_ingestions` table this repo reads and writes. Running the orchestrator
against a database that has never seen the vault service fails at
`vault.connect()` / the first `rag_ingestions` query.

## Facts probe

`data-orchestrator probe --corpus <corpus>` fills `has_text_layer` and
`page_count` for every document with `has_text_layer IS NULL`, feeding the
facts-driven OCR policy. It is the **only** writer of those two columns.
Only unprobed rows are selected, so the pass is resumable by construction and
converges to a no-op on re-run. Each document's `UPDATE` runs inside its own
`SAVEPOINT`, so one failing row (a corrupt PDF path, a constraint) can never
poison the whole batch's transaction — it is rolled back to the savepoint and
counted as an error, while every other document in the batch still commits.
`--count-only`, `--no-vault`, `--no-resume` and `--ledger` are rejected
(exit 2); `--limit N` probes at most N documents. A vault failure (missing
`DATABASE_URL`, unreachable database) is an `error: fatal:` line and exit 1.

## Correcting dates in Qdrant (sync-metadata)

The vault takes corrected metadata at its next ingestion of the manifests
(its upsert rewrites `date`, `year`, `title` and `extra`), but a document
already recorded in `rag_ingestions` is never offered to the engine again, so
its points keep the payload they were written with. `sync-metadata` brings
the date metadata of those points in line with the vault **without
re-embedding**:

1. it reads the documents `rag_ingestions` records for the collection and the
   corpus (`doc_id` order), each joined with its `documents` row;
2. it builds the metadata an ingestion would write today **through the
   ingestion code path**: `payload.row_to_payload` (the vault columns
   over `extra`, NULL columns dropped, the keys dropped by design and the
   engine's reserved and derived keys dropped from `extra`), then rag-engine's `build_payload`, which derives
   `date_start` / `date_end` from `date` and `date_precision`;
3. it reads the owned keys of **every point** of these documents (a scroll
   filtered on `doc_id`, `--doc-batch` documents per filter, `--page-size`
   points per request, payload restricted to the owned keys, never a vector);
4. where a point differs, with `--write`, it calls rag-engine's
   `QdrantStore.set_payload(collection, doc_id, fields)` with
   `date_fields(date, date_precision, year=year)` plus `date_kind` and
   `date_source` (a `None` removes a key: a `date_kind` the vault no longer
   has, a withdrawn date and its interval). The fields are checked to be exactly what an ingestion would
   write before they are sent.

**Owned keys**: `date`, `year`, `date_precision`, `date_kind`, `date_source`,
`date_start`, `date_end`. `date_source` (where the producer read the date:
`title`, `url`, …) is in `extra`, so a fresh ingestion copies it: it is owned
so that a corrected point carries exactly the date keys a new ingestion of
the same row would write. Nothing else is compared or written: no vector (not read, not
sent), no point id, no other payload key, no point created or deleted, no
`rag_ingestions` or `runs` row. A key absent from the vault (a NULL column, a
key not in `extra`) must be absent from the points; a stored null counts as
absent. So does an explicit null in `extra` (`"date_kind": null`): an
ingestion leaves it out, and `set_payload` cannot store one anyway (Qdrant
drops a key set to null, and every filter reads a null as a missing key). A
point holding such a null (written before nulls of `extra` were left out) and
one without the key are therefore both `unchanged`.

**`title` is not owned by default.** The vault may hold corrected titles as
well (its upsert rewrites them), but this command exists for the dates: a
title change is shown to every reader of a citation, it is not part of the
policy-dates correction, and mixing it into the dry run would hide the date
differences among title ones. `--include-title` adds `title` to the compared
and written keys, explicitly, for a run whose CSV has been read for titles.

**After the documents contract** `date_precision` and `date_kind` are columns
of the vault (they were keys of `extra`, same names, same values), read from
there; the first dry run after the vault deploy is expected to find nothing to
write but the stated rows ([SYNC-METADATA.md](SYNC-METADATA.md#after-the-documents-contract-vault-12ffd11-or-later)).

**The links are not owned by default either.** `--include-links` adds
`document_url`, `source_url` and `mime_type` (set from the vault's columns; a NULL
or blank column removes the key) and the keys of `extra` dropped by design
(`DATA_ORCHESTRATOR_PAYLOAD_DROP_EXTRA_KEYS`, default `html_path`,
`alt_urls`, `alt_source_urls`, `local_path`, `pdf_path`, `text_path`,
`primary_path`, `submission_path`, `sources`, `sections_path`,
`markdown_path`): an ingestion never sends these,
so they are expected absent and removed from the points that still carry
them, the way an absent owned key is removed. They appear in the summary and
the CSV like the other keys (a list as JSON). A document written for its
links gets its full date set (re)written too: the write is always every owned
key. No point carries `mime_type` before this, so the first run writes every
ledger document that has one in the vault. This is how a collection
ingested before the links were sent is aligned (see
[SYNC-METADATA.md](SYNC-METADATA.md#aligning-the-links-include-links)).

**`--include-links` on a company collection (`company-e5b-v2`) resets the
per-section `source_url`.** The stages give each section's points the URL of
its own source document (the sidecar's `sources[].url`: an exhibit's own
`.htm`, the primary document for an Item; see
["Company filings: plan, embed, load"](#company-filings-plan-embed-load)),
while the vault row holds one `source_url` per filing (its index page).
`sync-metadata` writes one value per document, so `--include-links` would
set every point of a filing to the row's `source_url` and lose the
per-section ones. This is a deliberate limit, not handled per point:
`--include-links` on a hybrid collection (named vectors, the company layout)
is refused with exit 2 before the vault is read, a dry run too. So on such a
collection `document_url` and `mime_type` are not aligned and the dropped
`extra` keys (`html_path`, `alt_urls`, …) are not removed by `sync-metadata`
either: only loading the filings again does that. Restoring the per-section
URLs means embedding and loading the filings again (`plan` with a fresh
`--collection`, or after deleting their `rag_ingestions` rows). The dates,
and `--include-title`, are unaffected.

**Every point is read.** rag-engine copies the same metadata into every point
of one ingestion (`ingest_document` hands one mapping to `build_payload` for
each chunk), so the points of a document agree unless something else wrote
them: a stale point left by an earlier ingestion that made more chunks, an
interrupted correction. The read is the guard: a document whose points do not
all carry the same values is reported (`points disagreeing`, a `points
disagree` note in the CSV, its values listed) and `--write` corrects all of
its points (`set_payload` filters on `doc_id`). The read costs the owned keys
of each point, about 33,600 small payloads for `central-bank-e5b-v1`.

**Payload indexes.** `--write` first creates **every** payload index of
rag-engine (`PAYLOAD_INDEXES`: `doc_id`, `source_code`, `doc_type`,
`language`, `corpus`, `year`, `date`, `date_start`, `date_end`) that the
collection lacks (`ensure_payload_indexes`; on production, which has the
seven of schema v1, the two date ones), then corrects the points: the
order of the rag-engine README, which states that creating the two indexes
before the points have their interval is safe (in `auto` mode a search keeps
the legacy condition on `date` as a second way in, so a half-upgraded
collection loses no document). The collection's own vectors decide the
list, not `--corpus`: on a hybrid collection (named vectors, as
`company-e5b-v2`) it is the company one instead
(`rag_engine.store.COMPANY_INDEXES`, see
[Collections](#collections--embedding-model)); on a single-vector one (as
the legacy `company-e5b-v1`, under `--corpus company` too) the default one.
A collection that does not exist yet takes its route's list.
`--create-indexes` does only that step and
exits, for an operator who wants it separate, or for a collection in Qdrant's
strict mode without an index on `doc_id` (there the reads themselves are
refused). A dry run never creates anything; it says which indexes are
missing.

**Dry run by default**, with a read-only Qdrant key: it reads the vault and
Qdrant and writes the CSV only. `--write` needs a key allowed to write; with
a read-only key the first write is refused (`QdrantAuthError`, exit 1, nothing
written). **Idempotent and resumable**: a document is either corrected or not
(one `set_payload` per document, applied when it returns); the next run
recomputes everything from the vault and Qdrant and writes only what still
differs, so a second `--write` writes 0 documents.

**Never alongside an ingestion of the same collection.** `set_payload` counts
then writes, and a batch of an ingestion that started before the correction
writes whole payloads with the old metadata. The two now exclude each other
through a Postgres advisory lock on the collection, taken by the run's vault
connection and released when it closes (or the process dies): an ingestion
holds it shared (the `vault` source, `cb_corpus` in vault mode with or
without `--no-resume`, `load`, `vault --pipeline`), `sync-metadata --write`
holds it exclusive. A dry run holds it shared: it
only reads, so it neither stops an ingestion from starting nor waits for one
(a nightly ingestion is never lost to a dry run), but it does not run beside
a `--write`. A dry run made while an ingestion writes may report, for the
documents that ingestion rewrites, a state already gone: run it again
afterwards if that matters. Whichever comes second stops with `error: fatal:
CollectionBusyError: … holds collection '<name>' (vault advisory lock 7468;
held by pid 4242 (ShareLock, user …, application data-orchestrator@<host>,
client …, session started …)); wait for it to end, then run again. …` and
exit 1. The holder's user, application (`data-orchestrator@<host>`: the
vault connection names its machine), client address and session start come
from `pg_stat_activity`; a role without `pg_read_all_stats` sees the user and
the application of another role's session but not its client nor its start,
and the message says so. **The lock only knows runs of this version**: an
ingestion started by an older checkout (another machine), or a disk-source
run with `--no-vault`, takes no lock; check that none runs before `--write`.

**One ingestion of a collection at a time.** Every run that writes points
(the four above) also takes a second advisory lock on the collection,
exclusive (class 7469), on the same session: two overlapping runs (two cron
runs, a manual run beside the nightly one) would otherwise embed the same
backlog twice. The second stops before any work with `CollectionBusyError:
<run>: another ingestion holds collection '<name>' (vault advisory lock 7469;
held by pid …)` (after `error: fatal:`, or `error: fatal (<stage>):` for
`--pipeline`), exit 1, and a `failed` row in `runs`. A `sync-metadata` dry run
is not affected. `vault --pipeline` keeps its first vault session for `load`
while that session still holds both locks (closing it would let another run
take the ingestion lock in between); a new session, when the first was lost
during embed, ends that previous session on the server
(`pg_terminate_backend` on its recorded pid and session start, so never a
later session given the same pid; allowed for the same role, then waits at most `DATA_ORCHESTRATOR_PG_TAKEOVER_WAIT_S` seconds, default 10, for
it to go) if it still holds the ingestion lock, and never ends another run's.
When another run holds one of the locks by then, the refusal says that the
spools are kept and gives the `load` command that is enough once it ended.

**A stale lock.** A run whose machine went to sleep or lost its network
stops (see below), but the server does not know: it keeps that session, and
its locks, until its own TCP keepalive ends it (by default after about two
hours on Linux), and every run until then is refused although nothing runs:
`sync-metadata --write` and, since the ingestion lock, every other ingestion
of that collection too (the nightly one included).
Clear it once the refusal's holder is known to be dead (its `application`
names the machine: check there that no `data-orchestrator` process is left,
`pgrep -fl 'data[-_]orchestrator'`): with the vault's admin role, the
statement the refusal prints, `SELECT pg_terminate_backend(<pid>);`. Or wait
for the server to drop the session. All the holders, with their sessions:
`SELECT l.pid, l.mode, a.application_name, a.client_addr, a.backend_start FROM
pg_locks l LEFT JOIN pg_stat_activity a USING (pid) WHERE l.locktype =
'advisory' AND l.classid IN (7468, 7469);`. **Needed on the vault's Postgres**
(the NAS) once ingestions run on a schedule: server-side keepalives, so that a
dead client's session goes
within minutes, e.g. `tcp_keepalives_idle = 60`, `tcp_keepalives_interval =
10`, `tcp_keepalives_count = 6` in `postgresql.conf` (or `ALTER SYSTEM SET`,
then a reload).

**The lock is checked during the run, not only at its start.** It lives in
the run's vault session, which a server restart, `pg_terminate_backend` or a
dropped network link (a laptop asleep) ends silently, releasing the lock.
So `sync-metadata` checks, on its own session, that it still holds the lock
(`pg_locks` for its backend) before each batch it reads and before each
document it writes, and an ingestion before each document. A lost session
stops the run at the next check: the document in flight (a `set_payload`
already sent, a document being ingested) may still be written, then nothing
more: `error: fatal: VaultSessionLost: … the run stops here and can be run
again`, exit 1 (for an ingestion, a failure to record a document because the
session is gone is this same fatal error, not one failed document; its points
are written again by the next run). Both commands are resumable: run the
same command again.

How fast a dead link is noticed: while the connection is idle, by the TCP
keepalives (`DATA_ORCHESTRATOR_PG_KEEPALIVES_*`, about 60 s by default);
while a check or a ledger write waits for an answer, keepalives do not fire,
and `DATA_ORCHESTRATOR_PG_TCP_USER_TIMEOUT_MS` (30 s by default) bounds the
wait instead, on Linux only: on macOS libpq ignores it and the wait is the
system's retransmission limit. A server-side `statement_timeout` would not
help: on a dead link the server never receives the statement.

### Options

| flag | meaning |
|---|---|
| `--corpus NAME` | the corpus of the ledger rows (`rag_ingestions.corpus`; default `central-bank`) |
| `--collection NAME` | the collection (default: the routed `{corpus}-{model_tag}-v1`) |
| `--write` | apply the corrections (creates every missing payload index of rag-engine first). Without it, nothing is written to Qdrant |
| `--csv PATH` | the CSV of differences (default `<state dir>/sync-metadata-<collection>-<UTC time>.csv`, `DATA_ORCHESTRATOR_STATE_DIR` or `<repo>/state`) |
| `--doc-ids a,b` | only these ledger documents (a trial); an id not in the ledger for that collection and corpus is listed in a warning |
| `--limit N` | only the first N ledger documents, in `doc_id` order |
| `--page-size N` | points per Qdrant scroll request (default 256) |
| `--doc-batch N` | documents per Qdrant read, one `doc_id` match-any filter (default 100) |
| `--include-title` | also compare and write `title` (off by default, see above) |
| `--include-links` | also compare and write `document_url`, `source_url`, `mime_type`, and remove the keys of `extra` dropped by design (off by default, see above; refused on a hybrid collection, exit 2) |
| `--create-indexes` | only create the missing payload indexes, print them, exit; alone (with `--corpus`/`--collection`) |
| `--progress-every N` | a progress line every N documents (default 25) |

The selection flags of the ingest runs (`--source-codes`, `--doctypes`,
`--languages`, `--year-min`/`--year-max`, `--banks`, `--groups`,
`--root`) and `--count-only`, `--no-vault`, `--no-resume`, `--ledger` are
refused (exit 2). The Qdrant and vault settings are the ones of an ingest run
(`DATABASE_URL`, `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_API_KEY`,
`QDRANT_HTTPS`); `CB_CORPUS_ROOT` is not needed (no file is read).

### Actions, counts and CSV

Each ledger document gets one action:

| action | meaning | written by `--write` |
|---|---|---|
| `unchanged` | dated in the vault, every point already carries the expected owned keys | nothing |
| `updated` | dated in the vault, at least one point differs | its points |
| `undated` | no `date` in the vault (`date`, `date_start`, `date_end` must then be absent; a search finds the document only with `include_undated`) | its points, when they differ |
| `missing-in-qdrant` | recorded in `rag_ingestions` with points (`chunk_count` > 0), no point in the collection | nothing |
| `missing-in-vault` | no `documents` row, or the row has `deleted_at` set | nothing (its points are left as they are) |
| `empty` | recorded with `chunk_count` 0 (no extractable text) and no point in the collection, as expected | nothing |

`missing-in-qdrant` and `missing-in-vault` are drift that `sync-metadata`
does not correct: a run that finds any exits 3, dry run or `--write`, with a
`warning: drift between rag_ingestions and Qdrant …` line on stderr that
gives both counts ([what Qdrant does not follow yet](#what-qdrant-does-not-follow-yet)).

The CSV has one row per document and differing key: `doc_id`, `action`,
`field`, `qdrant_value`, `vault_value`, `note` (a value is empty when the key
is absent, a string as it is, anything else as JSON; when the points of a
document disagree, `qdrant_value` is the JSON list of their values). A
`missing-in-*` document has one row with an empty `field`. An `unchanged`
document has none.

Example (a dry run on a small collection):

```text
Config: .env = /path/to/data-orchestrator/.env
Qdrant: <host>:<port> (api key: set)
→ sync-metadata: collection 'central-bank-e5b-v1', corpus 'central-bank' (dry run: nothing is written to Qdrant)
  keys compared: date, year, date_precision, date_kind, date_source, date_start, date_end
  payload indexes missing: date_start, date_end (--write creates them first, or --create-indexes)
────────────────────────────────────────────────────────────
Done (dry run: nothing was written to Qdrant).
  documents          : 6
  unchanged          : 0
  updated            : 5
  undated            : 1
  missing-in-qdrant  : 0
  missing-in-vault   : 0
  empty              : 0
  documents to write : 5
  points read        : 22
  points disagreeing : 0 document(s)
  keys changing      : date x2, year x1, date_precision x5, date_kind x5, date_start x5, date_end x5
  time               : 0.0s
  CSV                : /path/to/data-orchestrator/state/sync-metadata-central-bank-e5b-v1-20261118T091330Z.csv (23 row(s))
```

and the first rows of its CSV:

```text
doc_id,action,field,qdrant_value,vault_value,note
au-e1-2016-08-smp,updated,date_precision,,month,
au-e1-2016-08-smp,updated,date_kind,,period,
au-e1-2016-08-smp,updated,date_start,,2016-08-01T00:00:00Z,
au-e1-2016-08-smp,updated,date_end,,2016-08-31T00:00:00Z,
gb-a3-2004-minutes,updated,date,2004-01-01,2003-12-10,
gb-a3-2004-minutes,updated,year,2004,2003,
```

With `--write` the summary says `Done.`, `documents written` and `points
written` instead of `documents to write`, and lists the indexes it created.
`keys changing` counts documents per key. A warning follows the summary for a
document whose points disagree, and for one whose point count changed between
the read and the write (an ingestion that did not take the lock).

**Exit codes**: `0` the run reached its end (dry run or write) and found no
drift; `3` it reached its end and found `missing-in-qdrant` or
`missing-in-vault` documents (the corrections of the others are written all
the same with `--write`); `1` a fatal
error, said as `error: fatal: <Type>: <message>` with what to do: the vault
or Qdrant unreachable, a refused key (`QdrantAuthError`, with which key the
step needs), the collection lock held (`CollectionBusyError`), a collection
that does not exist, a strict-mode collection without the `doc_id` index
(`MissingIndexError`, with the `--create-indexes` command); the CSV of the
documents done before the error is kept. `2` a usage or configuration error.

The validation procedure for the production collection (a scratch copy
first, vectors byte-identical before and after, then production) is in
[SYNC-METADATA.md](SYNC-METADATA.md).

## Re-embedding named documents (reembed)

```bash
data-orchestrator reembed --corpus central-bank --collection central-bank-e5b-v1 --doc-ids @ids.txt          # dry run
data-orchestrator reembed --corpus central-bank --collection central-bank-e5b-v1 --doc-ids @ids.txt --write
```

For documents whose file changed in place after they were ingested (a
re-print), which no ingestion offers again ([what Qdrant does not follow
yet](#what-qdrant-does-not-follow-yet)). `--doc-ids` is a comma list, or
`@FILE` with one doc_id per line (blank lines and `#` comments ignored;
duplicates kept once). At most `DATA_ORCHESTRATOR_REEMBED_MAX_DOCS` (default
200) doc_ids per run. Single-vector collections only: a corpus with a hybrid
collection (company) is refused before any connection; its documents are
re-embedded with plan / embed / load, whose `load` already deletes a
document's stale points.

**What `--write` does, per document, in the list's order**, under the
ingestion lock (`vault.lock_ingestion`: no other ingestion and no
`sync-metadata --write` of the collection meanwhile):

1. the normal ingestion writes it again (`ingest_document`), every point
   stamped with this run's `ingestion_date`;
2. its points of an earlier ingestion (same `doc_id` and `corpus`, another
   `ingestion_date`) are deleted, by id: the old tail of a re-print that cuts
   into fewer chunks, and the old chunks of one whose chunks start on other
   pages (a point id is `point_id(doc_id, page, chunk_number)`, so those are
   not overwritten);
3. its `rag_ingestions` row is written again (the new `chunk_count`).

No ledger row is ever deleted and a document is never without points, so
`rag_ingestions ⊆ Qdrant` holds wherever a run stops, and a run stopped
anywhere is finished by running the same list again. **The first failure
stops the run**: the documents before it are done, the ones after it are not
touched (`not-reached` in the CSV). A document recorded with chunks that gives
none this time (no text layer) stops the run before anything of it is
deleted: its old points and row stay (by its ledger `chunk_count` or by the
points it has, a row recorded 0 or NULL can still have some).

**The file must be the version the vault knows.** Every point is stamped with
the vault row's `sha256`, and `reconcile` compares that stamp with the vault
(`changed-in-vault`): embedding a copy older than the vault's version (the
re-print not synced to this machine yet) would put the new hash on the old
text, and `reconcile` would then say `ok`. So each file is hashed when the run
is planned, right before it is written, and once more right after (before any
old point of it is deleted). The hash it must have is the row's `local_sha256`
extra when the row has one (the hash of the file at `local_path`, which the
documents contract asks of a producer that converts what it fetched; read
from the row, so `DATA_ORCHESTRATOR_PAYLOAD_DROP_EXTRA_KEYS` does not hide
it), else its `sha256` (the bytes the authority served: the file read, for a
file stored as fetched); compared without case or surrounding spaces (a
blank `local_sha256` falls back to `sha256`; a value that is not a string is
compared as written, so refused). A row
with neither is not compared (no hash is stamped on its points; `reconcile`
reports them `no-sha`). A converted file without `local_sha256` (a PDF
rendered from a fetched HTML page) is therefore refused: its `sha256` is the
page's, not the file's. `local_sha256` proves the file is the one the vault
describes, not that it was converted from the bytes `sha256` names: keeping
the two in step is the producer's part.

**Refused before any write** (exit 2, every bad doc_id named, nothing
written): a doc_id the ledger does not record for this collection and
corpus, or records under another corpus of the collection; no live
`documents` row; a row the selection would not take (a type the engine
cannot read, a refused `local_path`); a file missing on disk; points of its
`doc_id` that carry another corpus or none (a point id has no corpus, so
writing it again could overwrite another corpus's point); a file whose hash
is not the vault's (above; the refusal names both hashes); a collection that
does not exist (never created); more doc_ids than the setting; the flags of
the other commands.

The **dry run** takes no lock, writes nothing but its CSV, and makes the same
checks: per doc_id, the ledger `chunk_count` and the points it would replace.
The CSV (`--csv`, default `<state dir>/reembed-<collection>-<UTC time>.csv`)
has `doc_id, ledger_chunk_count, points_before, chunks_after, stale_deleted,
status, note, file_sha256` (the hash of the file read, last taken); `status`
is `would-reembed`, `refused`, `reembedded`, `empty`, `failed`,
`stopped-file-changed` (its file changed, or could not be read, between the
plan and its write: it and the documents after it untouched; sync, then run
the list again), `stopped-empty`, `written-unchecked` (written, stopped before its
old points were checked and deleted; also when its file changed or became
unreadable during the write: until the list is run again, after a sync, the
collection may serve that changed text under the vault's hash and `reconcile`
may not see it, so the exit code 1 and the CSV are the signal), `not-recorded` (written and old points
deleted, the ledger write failed) or `not-reached`; run the same list again
for any of the last four. A `--write` run writes its report
to the vault's `runs` table as an ingestion does (command `reembed`), a
stopped one too (`outcome` `failed`, the reason under `fatal`); an
interrupted one (Ctrl-C) writes its CSV, not a report.

**Exit codes**: `0` done (or a clean dry run); `1` stopped by a failure or a
fatal error (an interrupted run, Ctrl-C, still writes its CSV); `2` refused.
Before deleting a document's old points, the run checks that its points with
this run's `ingestion_date` are as many as the chunks just written; if not, it
stops and deletes nothing of it. Before a production run: a Qdrant snapshot of
the collection, and `reconcile` afterwards to check it (every document `ok`).

## Auditing Qdrant against the ledger (reconcile)

```bash
data-orchestrator reconcile --collection central-bank-e5b-v1            # corpus central-bank, the default
data-orchestrator reconcile --corpus company --collection company-e5b-v2
```

A **read-only** audit of one collection for one corpus: it reads the
`rag_ingestions` rows of `(collection, corpus)` with their `documents` row,
then scrolls **every point** of the collection (payload `doc_id`, `corpus`,
`sha256` only, never a vector; `--page-size`, default 1024; a progress line
every 100,000 points), and classes each document. It writes nothing to Qdrant
or to the vault, takes no collection lock and writes no run report: the CSV
(`--csv`, default `<state dir>/reconcile-<collection>-<UTC time>.csv`) and
the summary are its output. Deleting ledger rows or points (`--write`) is not
built: it is refused (exit 2) until that cleanup is decided.

| class | meaning | drift |
|---|---|---|
| `ok` | live in the vault, as many points as `chunk_count`, one sha256 equal to the vault's | no |
| `empty` | recorded with `chunk_count` 0, no point | no |
| `missing-in-vault` | recorded, the `documents` row is gone or has `deleted_at` set (its points, if any, are still searchable) | yes |
| `missing-in-qdrant` | recorded with points (`chunk_count` > 0 or NULL), live, no point with its `doc_id` | yes |
| `corpus-mismatch` | the points of its `doc_id` carry another corpus, or none | yes |
| `sha-disagree` | its points carry several sha256 | yes |
| `changed-in-vault` | the vault's sha256 is not the one its points carry: the file changed after ingestion ([not followed](#what-qdrant-does-not-follow-yet)) | yes |
| `count-mismatch` | the point count is not `chunk_count` (an old tail of chunks, a `chunk_count` 0 or NULL with points) | yes |
| `no-sha` | the counts agree, but the points or the vault row have no sha256 to compare (`cb_corpus` path payloads, a NULL column): said, not compared | no |
| `orphan-deleted` | points no ledger row of the collection records; its `documents` row has `deleted_at` | yes |
| `orphan-unknown` | points no ledger row records, and no `documents` row (another vault, a `--no-vault` run, a test Qdrant) | yes |
| `orphan-live` | points no ledger row records, live in the vault (a crash between the upsert and the record, or an ingestion running now) | yes |

A ledger row takes the first class that fits, in this order:
`missing-in-vault`, `missing-in-qdrant` (or `empty`), `corpus-mismatch`,
`sha-disagree`, `changed-in-vault`, `count-mismatch`, `no-sha`, `ok`. Points of
a `doc_id` recorded under another corpus of the collection, or whose `corpus`
is another corpus, are left out (`points elsewhere` in the summary). The CSV
has one row per document of a class other than `ok` and `empty`: `doc_id`,
`class`, `ledger_chunk_count`, `points`, `points_sha256`, `vault_sha256`,
`points_corpus` (sets joined by `;`), `note`.

**A corpus with nothing to audit is refused, not called clean.** When the
collection holds points, `rag_ingestions` has no row of it for `--corpus`, and
no point is an orphan of that corpus (`--corpus` forgotten on `company-e5b-v2`,
say), every point would be left out and the audit would find no drift:
`UnrecordedCorpusError`, exit 1, no CSV. The message names the corpora the
ledger records for the collection and the `--corpus` to use, or says that it
records none. Points of the corpus, or without a corpus, that the ledger does
not record (a lost ledger, a `--no-vault` run, a mixed collection that lost the
rows of one corpus) are listed as orphans, exit 3.

Run beside an ingestion, the audit can see points written and not recorded
yet (`orphan-live`, `count-mismatch`): run it again once the ingestion ended.

**Exit codes**: `0` nothing drifted; `3` at least one drift class, with a
`warning: drift between rag_ingestions, the vault and Qdrant: …` line on
stderr; `1` a fatal error (the vault or Qdrant unreachable, a refused key, a
collection that does not exist, or a Qdrant that holds no point of a
collection the ledger records points in, `MissingPointsError`, [as for an
ingestion](#the-write-protocol): an audit there would class every document
`missing-in-qdrant`; or a corpus with neither a ledger row nor an orphan in the
collection, `UnrecordedCorpusError`); `2` a usage or configuration error (`--write`, a flag of
the ingestion sources, `--page-size` below 1).

## Deploying with the documents contract

This version follows the vault's `documents` contract 1.1.0 (vault `12ffd11` or later
for the schema; the pinned `vault-contract` is 1.1.0, whose `legacy_key` the
`cb_corpus` disk source applies).
Old and new versions of the two do not mix:

| | vault before the contract (`2d0457e`) | vault on the contract (`12ffd11` or later), after its first ingestion |
|---|---|---|
| **this repo before** (`81ead10`) | works | **ingestion works** until the vault's transition cleanup (`2859fa6` drops the transitional unique index on `rag_ingestions (doc_id, collection)` it relies on: after it, its ledger writes fail) but its payloads lose `date_precision` / `date_kind` (moved out of `extra`): **no ingestion and no `sync-metadata` with it** (a `--write` would strip both keys from every point) |
| **this repo now** | **refused** before any Qdrant write: the vault source (and its `--count-only`), `sync-metadata` and `cb_corpus` with the vault ledger read the catalog first (`vault.require_contract_schema`: the four contract columns, the key `(corpus, doc_id, collection)`) and stop with `VaultSchemaTooOld`, exit 1 | works |

So: deploy the vault and let its ingestion run once (the DDL train, then the
rows in contract form), then update this repository on every machine that runs
it, before any ingestion or `sync-metadata`. Between the two steps, run
neither: **nothing in the old version stops it**. Its `sync-metadata` never
writes `rag_ingestions` and its `doc_id` join still works on the new schema,
so an old `sync-metadata --write` runs cleanly and strips the keys (replayed on
the 39,664 public central-bank rows: `date_precision` lost on 14,659 rows,
`date_kind` on 2,555). The deploy order is the only protection. Then:

1. `git pull` and `pip install -e .` (it installs `vault-contract` at the
   pinned commit), then `python tools/check_engine_pin.py` (both pins);
2. `.env`: `CB_CORPUS_ROOT` and `COMPANY_CORPUS_ROOT` name each corpus's data
   root (the folder holding `manifest/` and `raw/`); `COMPANY_CORPUS_ROOT` was
   optional, it is now required to ingest the company corpus;
3. `sync-metadata` dry run on `central-bank-e5b-v1`: nothing to write except
   the rows stated in [SYNC-METADATA.md](SYNC-METADATA.md#after-the-documents-contract-vault-12ffd11-or-later);
4. a pilot of the company corpus into a scratch collection (it creates the
   collection and its `rag_ingestions` rows; remove both after):
   `data-orchestrator vault --corpus company --collection zz-company-pilot --limit 5`.

**Legacy removed.** The `company` disk source (`data-orchestrator company`,
`--ciks`, `--prefer`, the `company` extra and `company_corpus.rag.iter_items`)
is gone; points written by it (payload `source: company-corpus`, `url`,
`publication_date`) are not in the vault's vocabulary and are not rewritten:
re-ingest the company corpus from the vault into a fresh collection. A vault
row of another corpus with the same `doc_id` no longer counts as ingested for
this one.

**Transition code: removed** (the contract's transition cleanup, with the
vault's: vault `2859fa6`, which ingests with `transition=False` and drops the
transitional `rag_ingestions (doc_id, collection)` index). Gates measured on
2026-11-20 before the removal: the query below returned 0, no live row had a
`local_path` under `data/`, the last ingestions of both corpora logged no
`corpus_missing` / `legacy_alias` / `legacy_data_prefix` notice, and no point
of `central-bank-e5b-v1` carried `pdf_url` (2026-11-19).

```sql
SELECT count(*) FROM documents WHERE deleted_at IS NULL AND ((date_precision IS NULL AND extra ? 'date_precision') OR (date_kind IS NULL AND extra ? 'date_kind') OR (entity_scheme IS NULL AND extra ? 'entity_scheme') OR (entity_value IS NULL AND extra ? 'entity_value'));
```

Before deploying this version, a second gate, on the vault: no live row keeps
a pre-contract name in `extra` (the vault source reads `pdf_url` and
`bank_code` as ordinary keys, so a row that still had one would carry it onto
its points as such; the vault on contract 1.1.0 refuses any new one). Expected: 0.

```sql
SELECT count(*) FROM documents WHERE deleted_at IS NULL AND extra ?| array['pdf_url','bank_code'];
```

On deploy day, with this version installed and before any ingestion: re-run
both gate queries (each 0), then two `sync-metadata` dry runs on
`central-bank-e5b-v1` (no `--write`; each expects `documents to write : 0`):

- `data-orchestrator sync-metadata --collection central-bank-e5b-v1`: the
  dates this version builds from the vault's contract columns (`date`,
  `year`, `date_precision`, `date_kind`, `date_source` and the interval) are
  the ones on the points, so no `date_precision` / `date_kind` is lost now
  that only the columns are read;
- `data-orchestrator sync-metadata --collection central-bank-e5b-v1
  --include-links`: the links this version builds (`document_url` from its
  column only, `source_url`, `mime_type`) are the ones on the points, and no
  point carries a key of `extra` dropped by design. It does not look at
  `pdf_url` (no longer owned): its absence from the points is the
  2026-11-19 measurement above.

Any other result stops the deploy: nothing in this version maps the old names
back.

What went, and what replaces it:

- `payload.LEGACY_COLUMN_NAMES`: in the vault source and the payload
  functions (`payload.manifest_row_to_vault_row`, `row_to_payload`), `pdf_url`
  and `bank_code` are ordinary keys of `extra` (carried as given; the drop
  setting may name them); the `cb_corpus` disk source never reads them: since
  contract 1.1.0 a manifest row carrying either is refused `legacy_key`, as
  the vault refuses it;
- `payload.CONTRACT_COLUMNS_FROM_EXTRA`: a NULL `date_precision`,
  `date_kind`, `entity_scheme` or `entity_value` removes the same key of
  `extra`, like any column;
- `routing.TRANSITION_LOCAL_PATH_STRIP` (and `CorpusRoute.local_path_strip`):
  `vault_contract.is_bad_local_path` runs with `transition=False` in
  `routing.resolve_local_path`, so a leading `data/` is a bad local path
  (skipped, counted, never read);
- the transition mode of `vault_contract.check_row` in
  `sources/cb_corpus.py::_refusals` and of `split_row` in
  `payload.manifest_row_to_vault_row`: both pass `transition=False`, so the
  `cb_corpus` disk source skips a manifest row in the pre-contract form
  (`missing_corpus`, `missing_source_code`, `bad_local_path`, `legacy_key`) or
  any other row the contract refuses, never reads or maps it, and counts it in the
  run report (`docs_refused_contract`, `refused_contract_doc_ids`,
  `refused_contract_reasons`) and as a failure for the outcome; a `--corpus`
  that is not a corpus code is a usage error (exit 2);
- `sync_metadata.LEGACY_LINK_KEYS`: `--include-links` no longer owns
  `pdf_url` (neither compared nor removed);
- `vault.document_url_column` / `LEGACY_DOCUMENT_URL_COLUMN` /
  `document_url_select`: `document_url` is selected directly;
- the copy of the transitional index in `tests/integration/conftest.py`
  (`tests/test_contract.py` now checks the pinned vault DDL drops it).

The preflight is unchanged (`vault.require_contract_schema`). Deploy order
with the vault's cleanup: either is safe. This version needs no transitional
index (it writes `ON CONFLICT (corpus, doc_id, collection)`, as `2695b26`
did), and a vault on the contract stores every row in contract form whichever
mode it ingests with, so it reads the vault before and after its cleanup the
same way; the vault's cleanup in turn only needs every orchestrator to be at
`2695b26` or later. The `cb_corpus` disk source, unlike a vault still on
`transition=True`, refuses and skips a pre-contract manifest row: run it on
migrated manifests only.

## Testing

In the virtual environment of the installation, with the test tools
(`pip install -e ".[dev]"`). The unit tests (no network, no service):

```bash
python -m pytest -q
```

The integration tests (they need Docker):

```bash
python -m pytest -m integration -q
```

The contract test (`tests/test_contract.py`): the `vault-contract` installed
is the `contract/` directory of a vault checkout file for file, the vault
ingests with it, and the CI workflow checks out the vault at the commit
`pyproject.toml` pins. Skipped without a checkout, except under CI (`CI` set),
where a missing checkout fails:

```bash
DATA_ORCHESTRATOR_VAULT_CHECKOUT=~/myopenfund/vault python -m pytest -q tests/test_contract.py
```

The check that the rag-engine and the vault-contract installed are the pinned
commits:

```bash
python tools/check_engine_pin.py
```

Without Docker, the integration suite runs against services already started
on the machine, named by three variables: `DATA_ORCHESTRATOR_IT_DATABASE_URL`
(an empty throwaway Postgres database: the suite drops and re-creates its
tables), `DATA_ORCHESTRATOR_IT_QDRANT` (`host:port` of a throwaway Qdrant
without a key) and `DATA_ORCHESTRATOR_IT_QDRANT_KEYED` (`host:port` of a
throwaway Qdrant started with `QDRANT__SERVICE__API_KEY=it-key-not-a-secret`
and `QDRANT__SERVICE__READ_ONLY_API_KEY=it-ro-key-not-a-secret`). The suite
deletes every collection of both Qdrants: never point them at one that holds
data. One exception: `tests/integration/test_company_stages_e2e.py` (embed
and load with the real BM25 encoder and e5 tokenizer) creates and deletes a
collection of its own only. It needs `DATA_ORCHESTRATOR_IT_MODEL_CACHE` (a
model cache with, or able to fetch, the pinned `Qdrant/bm25` files and the e5
`tokenizer.json`; skipped without it) and, for its run of real filings,
`DATA_ORCHESTRATOR_IT_COMPANY_CORPUS` (a company-corpus 0.6.0 data root;
`DATA_ORCHESTRATOR_IT_COMPANY_LIMIT` filings, default 5). CI sets
`DATA_ORCHESTRATOR_IT_MODEL_CACHE` (an `actions/cache` keyed on
`pyproject.toml`, about 17 MB fetched on a cold cache) and no corpus, so it
runs the synthetic filings and the BM25 term-count check, not the real ones:

```bash
DATA_ORCHESTRATOR_IT_QDRANT=localhost:6533 DATA_ORCHESTRATOR_IT_MODEL_CACHE=~/models DATA_ORCHESTRATOR_IT_COMPANY_CORPUS=~/company-corpus-data python -m pytest -m integration -q -s tests/integration/test_company_stages_e2e.py
```

Integration tests spin up throwaway containers via `docker run` (skipped
automatically if Docker is unavailable and the variables above are unset): `postgres:16` and
`qdrant/qdrant:v1.20.0`, the Qdrant version production runs, pinned by the
`QDRANT_IMAGE_DEFAULT` constant of `tests/integration/conftest.py` (change it when
production is upgraded). They are pulled from mirrors with the same digests, which
anonymous CI runners can use without Docker Hub's pull limits:
`public.ecr.aws/docker/library/postgres:16` (the AWS public mirror of the Docker
Official Images) and `mirror.gcr.io/qdrant/qdrant:v1.20.0` (Google's Docker Hub
mirror; Qdrant publishes on Docker Hub only). `DATA_ORCHESTRATOR_IT_POSTGRES_IMAGE`
and `DATA_ORCHESTRATOR_IT_QDRANT_IMAGE` override them, e.g. `postgres:16` and
`qdrant/qdrant:v1.20.0` to pull from Docker Hub. They use a tiny embedding model
(`DATA_ORCHESTRATOR_EMBEDDING_MODEL=sentence-transformers/paraphrase-albert-small-v2`,
`DATA_ORCHESTRATOR_EMBEDDING_DIM=768`, downloaded on first use) to keep CI
fast. CI (`.github/workflows/tests.yml`) runs both suites on pushes to `main`
and on pull requests — the unit suite on Python 3.12 and 3.13, the integration
suite on 3.13, the version production runs (the libraries `pip` resolves
depend on the Python version; on 3.13 they are the ones production has): the
CPU build of PyTorch, then `pip install -e ".[dev]"`, which brings rag-engine
at the commit pinned in `pyproject.toml`. A step then checks it: `tools/check_engine_pin.py` compares the commit pip recorded for
the installed rag-engine (`direct_url.json`, `vcs_info.commit_id`) with the
sha in `pyproject.toml` and fails on a difference (it also fails on an engine
installed from a local checkout, which records no commit).

**Bumping the rag-engine pin** changes what is written to Qdrant only if the
guards say so: `tests/test_engine_parity.py` (the points written for six
fixture documents must stay the ones captured from the code this repo ran
before it used rag-engine: ids, payloads, vectors; since the schema v2 pin,
plus exactly `date_start` and `date_end`, which the test computes itself) and
`tests/test_routing.py` (the supported extensions). The parity test runs with a deterministic test
embedder and OCR off: it does not see a change of sentence-transformers,
torch, transformers or the model. Never regenerate the parity fixture to make
a failing test pass.

## Adding a new corpus

Add one `CorpusRoute` entry to `ROUTING` in `data_orchestrator/routing.py`
(the env key of its data root) — no new connector code, as long as the corpus
writes the `documents` contract and the vault ingests it. The `vault` source
works for any corpus already in `documents`. Collections are per corpus, so a
Qdrant point id from `doc_id` alone is unique; a collection mixing corpora
would have to put `corpus` in its point ids (`doc_id` is unique only within
its corpus).

## Adding a new disk-fallback source

Create `data_orchestrator/sources/<name>.py` exposing an `iter_items(...)`
generator that yields `core.SourceItem(doc_id, path, payload)`, then wire it
into `cli.py` (`source` choices + dispatch). The core needs no
changes. A payload copied from metadata the connector does not own goes
through `core.split_reserved_keys` (see [Reserved payload keys](#reserved-payload-keys)).

## Corpus and RAG-state views

Coverage, cadence and RAG-state views live in Metabase over the vault
([MyOpenFund/vault](https://github.com/MyOpenFund/vault)): `documents`,
`rag_ingestions`, `cadence` and `runs` are the tables to chart (see the
`runs.corpus` caveat under [Run reports](#run-reports-and-exit-codes)). The former
Streamlit dashboard shipped with this repo was removed (it read the extinct
single-file manifest and duplicated what the vault now records); its feature
inventory is kept in the project notes.
