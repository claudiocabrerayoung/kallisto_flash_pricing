"""Hermetic verification suite for Whitepaper Trilogy PDFs, Mermaid Atlas & Packaging Hygiene."""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parents[1]
WHITEPAPER_DIR = REPO_ROOT / "docs" / "whitepaper"
DIAGRAMS_DIR = REPO_ROOT / "docs" / "diagrams"
ARCH_DIR = REPO_ROOT / "docs" / "architecture"


def test_whitepaper_trilogy_pdfs_exist_and_parse() -> None:
    expected_pdfs = [
        WHITEPAPER_DIR / "main.pdf",
        WHITEPAPER_DIR / "ecommerce_flash_pricing_operations" / "main.pdf",
        WHITEPAPER_DIR / "mathematics_statistics_and_economics" / "main.pdf",
    ]
    for pdf_path in expected_pdfs:
        assert pdf_path.exists(), f"Missing compiled monograph PDF: {pdf_path}"
        assert pdf_path.stat().st_size > 10_000, f"PDF unexpectedly small: {pdf_path}"
        reader = PdfReader(str(pdf_path))
        assert len(reader.pages) >= 5, f"Expected >= 5 pages in {pdf_path}, got {len(reader.pages)}"


def test_monograph_ii_strictly_zero_equations_and_zero_dollars() -> None:
    tex_path = WHITEPAPER_DIR / "ecommerce_flash_pricing_operations" / "main.tex"
    content = tex_path.read_text(encoding="utf-8")
    assert "$" not in content, "Monograph II must contain zero '$' characters (zero-equation rule)"
    assert "\\begin{equation}" not in content, "Monograph II must not contain equation environments"
    assert "\\begin{align}" not in content, "Monograph II must not contain align environments"


def _assert_mermaid_blocks_valid(path: Path, blocks: list[str]) -> None:
    unquoted_bracket_with_parens = re.compile(
        r"\b[A-Za-z0-9_]+\[[^\"\n\]]*\([^\"\n\]]*\)[^\"\n\]]*\]"
    )
    quoted_segment = re.compile(r'"[^"]*"')
    for idx, block in enumerate(blocks):
        assert "'htmlLabels': false" in block, (
            f"{path.name} block {idx} missing 'htmlLabels': false"
        )
        assert "<br" not in block.lower(), f"{path.name} block {idx} contains <br> tag"
        assert "\\n" not in block, f"{path.name} block {idx} contains literal \\n"
        bad_parens = unquoted_bracket_with_parens.findall(block)
        assert not bad_parens, f"{path.name} block {idx} has unquoted parens in [...]: {bad_parens}"
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("%%"):
                continue
            cleaned = quoted_segment.sub("", stripped)
            assert "&" not in stripped, f"{path.name} block {idx} contains '&' character: {line}"
            assert "&" not in cleaned, (
                f"{path.name} block {idx} has bare '&' outside quotes: {line}"
            )


def test_all_thirteen_diagrams_and_system_design_mermaid_hygiene() -> None:
    diagram_files = sorted(DIAGRAMS_DIR.glob("[0-9]*.md"))
    assert len(diagram_files) == 13, f"Expected 13 numbered diagrams, found {len(diagram_files)}"
    diag_blocks: list[str] = []
    for df in diagram_files:
        text = df.read_text(encoding="utf-8")
        blocks = re.findall(r"```mermaid\n(.*?)```", text, flags=re.DOTALL)
        assert len(blocks) >= 1, f"No mermaid block in {df.name}"
        _assert_mermaid_blocks_valid(df, blocks)
        diag_blocks.extend(blocks)

    sys_design = ARCH_DIR / "system_design.md"
    sd_text = sys_design.read_text(encoding="utf-8")
    sd_blocks = re.findall(r"```mermaid\n(.*?)```", sd_text, flags=re.DOTALL)
    assert len(diag_blocks) == 15, f"Expected 15 diagram Mermaid blocks, found {len(diag_blocks)}"
    assert len(sd_blocks) == 15, f"Expected 15 system_design Mermaid blocks, found {len(sd_blocks)}"
    _assert_mermaid_blocks_valid(sys_design, sd_blocks)
    assert diag_blocks == sd_blocks, (
        "Mermaid blocks in docs/diagrams/01..13 drifted from docs/architecture/system_design.md"
    )


def test_no_broken_relative_markdown_links_in_docs() -> None:
    md_files = [*sorted(ARCH_DIR.glob("*.md")), DIAGRAMS_DIR / "README.md"]
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    skip_prefixes = ("http://", "https://", "file://", "mailto:", "#")
    broken: list[str] = []
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        for match in link_re.findall(text):
            target = match.strip()
            if target.startswith(skip_prefixes):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (md.parent / rel_path).resolve()
            if not resolved.exists():
                broken.append(f"{md.relative_to(REPO_ROOT)} -> {target}")
    assert not broken, f"Broken relative Markdown links: {broken}"


def test_requirements_txt_is_strictly_pep508_runtime() -> None:
    req_path = REPO_ROOT / "requirements.txt"
    assert req_path.exists(), "Missing requirements.txt"
    pep508_re = re.compile(r"^[A-Za-z0-9_.\-]+([<>=!~].*)?$")
    dev_only = {"pytest", "hypothesis", "anyio", "ruff", "mypy"}
    lines = [
        ln.strip()
        for ln in req_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(lines) >= 4, f"Unexpectedly few runtime deps in requirements.txt: {lines}"
    for ln in lines:
        assert not ln.startswith("- "), f"Bullet prefix found in requirements.txt: {ln!r}"
        assert "@ file://" not in ln, f"Local file URI found in requirements.txt: {ln!r}"
        assert "kallisto_flash_pricing" not in ln, f"Self-package in requirements.txt: {ln!r}"
        pkg = re.split(r"[<>=!~]", ln, maxsplit=1)[0].strip().lower()
        assert pkg not in dev_only, f"Dev-only dependency leaked to requirements.txt: {ln!r}"
        assert pep508_re.match(ln), f"Non-PEP-508 line in requirements.txt: {ln!r}"
