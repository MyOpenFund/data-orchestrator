"""Packaging identity tests for the MyOpenFund/data-orchestrator rename.

The repo was renamed and transferred to the MyOpenFund org (see README) and
the Python import package was renamed to match the new repo name. These
tests pin the things that change in ``pyproject.toml``: the distribution and
console-script identity (the ``data-orchestrator`` command, with the
pre-rename command name dropped outright rather than kept as an alias — this
is pre-release, so there is nothing to stay compatible with) and the argparse
``prog`` shown in ``--help``/error output, so a regression in either is caught
even though neither is exercised by the rest of the suite.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: tomli is the same parser, installed with pytest there
    import tomli as tomllib

import pytest

from data_orchestrator import cli

PYPROJECT_PATH = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _load_pyproject() -> dict:
    with PYPROJECT_PATH.open("rb") as fh:
        return tomllib.load(fh)


def test_distribution_name_is_data_orchestrator():
    """The distribution must self-identify by its new GitHub repo name."""
    data = _load_pyproject()
    assert data["project"]["name"] == "data-orchestrator"


def test_console_scripts_are_the_new_names_only():
    """Exactly one console script, on the renamed package.

    Pinning the whole key set catches *any* stray entry point — an alias
    under the pre-rename command name, the removed ``rag-dashboard``, a
    half-finished addition — instead of only the ones we happen to remember.
    The Streamlit dashboard was removed (issue #5): its corpus/RAG-state views
    belong to Metabase over the vault."""
    data = _load_pyproject()
    scripts = data["project"]["scripts"]
    assert set(scripts) == {"data-orchestrator"}
    assert scripts["data-orchestrator"] == "data_orchestrator.cli:main"


def test_no_dashboard_extra_and_no_dashboard_package():
    """The dashboard is gone for good: no optional extra pulling Streamlit, and
    no importable package left behind for a stale script to find."""
    data = _load_pyproject()
    assert "dashboard" not in data["project"].get("optional-dependencies", {})
    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "data_orchestrator" / "dashboard").exists()


def test_cli_prog_is_data_orchestrator(capsys):
    """argparse's ``prog`` drives the usage/error text a user actually sees
    (e.g. ``data-orchestrator: error: ...``); it must match the renamed
    console script, not the old repo or command name."""
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert out.split()[1] == "data-orchestrator"


def test_import_resolves_to_this_checkout():
    """``import data_orchestrator`` must resolve to *this* checkout, not some
    other install on the path.

    We deliberately do not assert that importing the pre-rename package name
    raises ``ModuleNotFoundError``: a stale editable install of it elsewhere
    on this machine can still satisfy that import, which would make the
    assertion environment-dependent rather than hermetic. Pinning the
    resolved path of the new package is the hermetic version of the same
    check.
    """
    import data_orchestrator

    repo_root = Path(__file__).resolve().parents[1]
    resolved = Path(data_orchestrator.__file__).resolve()
    assert resolved.is_relative_to(repo_root)


def test_no_bottom_up_corpus_references_remain():
    """The pre-release company-filings source was re-pointed from the private
    ``bottom_up_corpus`` to ``MyOpenFund/company-corpus`` (package
    ``company_corpus``, CLI source name ``company``). Clean break, no
    aliases: this pins that nothing in the tree still names the old
    project/package, so a stray leftover reference is caught here rather
    than surfacing as a confusing runtime import error later.

    Self-excludes this test file (it necessarily mentions the old name in
    its own docstring/name) the same way the rest of the suite would if it
    ever needed to reference a banned string.
    """
    repo_root = Path(__file__).resolve().parents[1]
    this_file = Path(__file__).resolve()
    try:
        result = subprocess.run(
            ["git", "grep", "-l", "-i", "bottom_up"],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        pytest.skip("git not available")
    if result.returncode == 128:
        pytest.skip("not a git checkout")
    assert result.returncode in (0, 1), result.stderr
    hits = [line for line in result.stdout.splitlines() if line.strip()]
    hits = [h for h in hits if (repo_root / h).resolve() != this_file]
    assert hits == [], f"stray bottom_up references: {hits}"


def test_the_engine_is_a_dependency_pinned_by_commit():
    """rag-engine decides point ids, payloads and chunk boundaries: it is
    installed with the package (no separate checkout) and pinned by a full
    commit hash, with the parsers, the PyTorch backend and the ``onnx`` extra
    (fastembed: the BM25 sparse encoder of the company collection)."""
    import re

    deps = _load_pyproject()["project"]["dependencies"]
    (engine,) = [d for d in deps if d.startswith("myopenfund-rag-engine")]
    assert re.fullmatch(
        r"myopenfund-rag-engine\[ingest,onnx,torch\] @ "
        r"git\+https://github\.com/MyOpenFund/rag-engine@[0-9a-f]{40}", engine)
    extras = _load_pyproject()["project"]["optional-dependencies"]
    assert set(extras) == {"dev"}  # the company disk source and its extra are gone


def test_the_documents_contract_is_a_dependency_pinned_by_commit():
    import re

    deps = _load_pyproject()["project"]["dependencies"]
    (contract,) = [d for d in deps if d.startswith("vault-contract")]
    assert re.fullmatch(
        r"vault-contract @ git\+https://github\.com/MyOpenFund/vault@[0-9a-f]{40}"
        r"#subdirectory=contract", contract)


def test_nothing_imports_the_engine_fork():
    """The fork this repo used to drive is gone from the code: no import, no
    setting. (Docs and the parity fixture still name it, as history.)"""
    repo_root = Path(__file__).resolve().parents[1]
    this_file = Path(__file__).resolve()
    hits = []
    for path in sorted([*repo_root.glob("data_orchestrator/**/*.py"),
                        *repo_root.glob("tests/**/*.py"),
                        repo_root / "pyproject.toml", repo_root / ".env.example",
                        repo_root / "pytest.ini",
                        repo_root / ".github" / "workflows" / "tests.yml"]):
        if path.resolve() == this_file:
            continue
        if "eigenmind" in path.read_text(encoding="utf-8").lower():
            hits.append(str(path.relative_to(repo_root)))
    assert hits == []


def test_the_mit_license_file_ships_with_the_package():
    """The MIT licence is declared the way rag-engine and the vault packages
    declare it (PEP 639: an SPDX string plus ``license-files``), and the file
    it names is in the repo with the MIT text, so it lands in the wheel."""
    project = _load_pyproject()["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    repo_root = Path(__file__).resolve().parents[1]
    text = (repo_root / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License\n")
    assert "Permission is hereby granted, free of charge" in text
