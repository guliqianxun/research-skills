"""
Reassign paragraph styles on the first ~20 paragraphs of a docx so
that the ctex title/author/affiliation/abstract/keywords block gets
the right Word styles.

The ctex preprocess step in ``latex_to_docx.py`` splits
``\\begin{center}...\\end{center}`` into one paragraph per visual
line, so pandoc emits 3+ distinct <w:p> elements for title / author /
affiliation.  It can't, however, tell Word *which* style each one
should use — they all land in ``FirstParagraph`` (pandoc's default
for the first paragraph after a structural break).  This script walks
the opening paragraphs and rewrites ``<w:pStyle>`` to match content
patterns that are characteristic of a 《气象与环境学报》-style head
matter (and similar Chinese academic templates).

Usage:  python postprocess_docx_styles.py <docx_path> [--no-three-line-tables]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile


# How many leading paragraphs we consider.  Past the opening matter
# (~15 short paragraphs at most), everything is body content we
# shouldn't touch.
SCAN_LIMIT = 25


# Pattern → target style.  Patterns are matched against the *plain
# text* of the paragraph (after flattening <w:t> runs), in order, and
# each paragraph is rewritten at most once.  Patterns are tried in the
# order below; the first match wins.
#
# The patterns are deliberately permissive on whitespace — pandoc can
# insert U+00A0 (NBSP), narrow-no-break-space, etc. between the label
# character and the content.
STYLE_PATTERNS = [
    # 摘要：...  (any whitespace/NBSP between "摘" and "要")
    (re.compile(r"^\s*摘\s*要\s*[：:]"), "Abstract"),
    (re.compile(r"^\s*Abstract\s*[:：]", re.IGNORECASE), "Abstract"),
    # 关键词：...
    (re.compile(r"^\s*关\s*键\s*词\s*[：:]"), "Keywords"),
    (re.compile(r"^\s*Key\s*words?\s*[:：]", re.IGNORECASE), "Keywords"),
    # 中图分类号/文献标识码/doi
    (re.compile(r"^\s*中图分类号"), "ClassificationCode"),
    # 收稿日期/资助项目/作者简介/通信作者 (the footnote block)
    (re.compile(r"^\s*(?:收稿日期|资助项目|基金项目|作者简介|通信作者)"), "AuthorFootnote"),
    # Affiliation line — starts with "（1." or "(1." — Chinese paper
    # affiliation block typically does.
    (re.compile(r"^\s*[（(]\s*1\s*[.．]"), "Affiliation"),
]


# Paragraph / run parsing
_PARA_RE = re.compile(rb"<w:p[ >][\s\S]*?</w:p>")
_TEXT_RE = re.compile(rb"<w:t[^>]*>([\s\S]*?)</w:t>", re.DOTALL)
_PPR_OPEN_RE = re.compile(rb"<w:pPr>")
_PPR_FULL_RE = re.compile(rb"<w:pPr>[\s\S]*?</w:pPr>")
_PSTYLE_RE = re.compile(rb'<w:pStyle w:val="[^"]+"\s*/>')


def _para_text(para: bytes) -> str:
    parts = _TEXT_RE.findall(para)
    return "".join(p.decode("utf-8", "replace") for p in parts)


def _set_pstyle(para: bytes, style_id: str) -> bytes:
    """Return paragraph with its pStyle rewritten (or inserted)."""
    new_pstyle = f'<w:pStyle w:val="{style_id}" />'.encode("utf-8")

    # Case 1: paragraph already has a <w:pStyle>.  Replace it.
    if _PSTYLE_RE.search(para):
        return _PSTYLE_RE.sub(new_pstyle, para, count=1)

    # Case 2: paragraph has <w:pPr> but no <w:pStyle>.  Insert at head.
    m = _PPR_OPEN_RE.search(para)
    if m:
        end = m.end()
        return para[:end] + new_pstyle + para[end:]

    # Case 3: no <w:pPr>.  Insert one right after the opening <w:p...>.
    m = re.search(rb"<w:p(?:\s[^>]*)?>", para)
    if not m:
        return para
    end = m.end()
    insertion = b"<w:pPr>" + new_pstyle + b"</w:pPr>"
    return para[:end] + insertion + para[end:]


def _classify(text: str) -> str | None:
    for pat, style in STYLE_PATTERNS:
        if pat.search(text):
            return style
    return None


def process_document_xml(xml: bytes) -> tuple[bytes, int]:
    """Rewrite pStyle on qualifying leading paragraphs.  Returns the
    new xml and a count of modifications."""
    # Find the body boundary; we only rewrite paragraphs inside <w:body>.
    body_start = xml.find(b"<w:body>")
    if body_start < 0:
        return xml, 0
    head, body = xml[:body_start], xml[body_start:]

    scanned = 0
    modifications = 0
    # Title / Author / Affiliation heuristic for the first three
    # non-empty paragraphs of the body.  We only assign by position if
    # they don't match a more specific pattern (摘要/关键词/etc.).
    positional_styles = ["Title", "Author", "Affiliation"]
    positional_idx = 0

    modified_paragraphs = []

    def replace_para(m):
        nonlocal scanned, modifications, positional_idx
        para = m.group(0)
        if scanned >= SCAN_LIMIT:
            return para
        scanned += 1
        text = _para_text(para).strip()
        if not text:
            return para

        # Stop positional title/author/affiliation assignment the
        # moment we hit a heading paragraph (pStyle = Heading N) — the
        # body proper has started.
        pstyle = _PSTYLE_RE.search(para)
        if pstyle:
            val = pstyle.group(0).decode("utf-8", "replace")
            if "Heading" in val:
                # Flush the positional counter so nothing after a
                # heading gets miscategorised as Affiliation etc.
                positional_idx = len(positional_styles)
                return para

        style = _classify(text)
        if style is None and positional_idx < len(positional_styles):
            style = positional_styles[positional_idx]
            positional_idx += 1
        if style is None:
            return para

        modifications += 1
        return _set_pstyle(para, style)

    new_body = _PARA_RE.sub(replace_para, body)
    return head + new_body, modifications


# ---------------------------------------------------------------------------
# Three-line tables (三线表): pandoc's default "Table" style has no borders
# ---------------------------------------------------------------------------
_TBL_RE = re.compile(rb"<w:tbl(?:\s[^>]*)?>[\s\S]*?</w:tbl>")
_TBL_PR_RE = re.compile(rb"<w:tblPr>[\s\S]*?</w:tblPr>")
_TBL_BORDERS_RE = re.compile(rb"<w:tblBorders(?:\s[^>]*)?(?:/>|>[\s\S]*?</w:tblBorders>)")
_TBL_AFTER_RE = re.compile(
    rb"<w:(?:shd|tblLayout|tblCellMar|tblLook|tblCaption|tblDescription|tblPrChange)[\s/>]"
)

_TR_RE = re.compile(rb"<w:tr(?:\s[^>]*)?>[\s\S]*?</w:tr>")
_TC_RE = re.compile(rb"<w:tc(?:\s[^>]*)?>[\s\S]*?</w:tc>")
_TC_PR_RE = re.compile(rb"<w:tcPr>[\s\S]*?</w:tcPr>")
_TC_BORDERS_RE = re.compile(rb"<w:tcBorders(?:\s[^>]*)?(?:/>|>[\s\S]*?</w:tcBorders>)")
_TC_AFTER_RE = re.compile(
    rb"<w:(?:shd|noWrap|tcMar|textDirection|tcFitText|vAlign|hideMark|headers|"
    rb"cellIns|cellDel|cellMerge|tcPrChange)[\s/>]"
)

# Top & bottom rules: 1.5 pt (sz="12", eighths of a point); all other rules nil.
_THREE_LINE_TBL_BORDERS = (
    b'<w:tblBorders>'
    b'<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
    b'<w:left w:val="nil"/>'
    b'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
    b'<w:right w:val="nil"/>'
    b'<w:insideH w:val="nil"/>'
    b'<w:insideV w:val="nil"/>'
    b'</w:tblBorders>'
)
# Header-row bottom rule: 0.75 pt (sz="6").
_HEADER_TC_BORDERS = (
    b'<w:tcBorders>'
    b'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
    b'</w:tcBorders>'
)


def _insert_in_props(props_xml: bytes, close_tag: bytes, old_re: re.Pattern[bytes],
                     after_re: re.Pattern[bytes], fragment: bytes) -> bytes:
    """Replace or insert a border element in strict OOXML child order."""
    cleaned = old_re.sub(b"", props_xml)
    m = after_re.search(cleaned)
    if m:
        return cleaned[:m.start()] + fragment + cleaned[m.start():]
    idx = cleaned.rfind(close_tag)
    if idx >= 0:
        return cleaned[:idx] + fragment + cleaned[idx:]
    return cleaned


def _style_header_cell(tc_xml: bytes) -> bytes:
    m = _TC_PR_RE.search(tc_xml)
    if m:
        new_pr = _insert_in_props(
            m.group(0), b"</w:tcPr>", _TC_BORDERS_RE, _TC_AFTER_RE, _HEADER_TC_BORDERS
        )
        return tc_xml[:m.start()] + new_pr + tc_xml[m.end():]
    open_m = re.match(rb"<w:tc(?:\s[^>]*)?>", tc_xml)
    if not open_m:
        return tc_xml
    return tc_xml[:open_m.end()] + b"<w:tcPr>" + _HEADER_TC_BORDERS + b"</w:tcPr>" + tc_xml[open_m.end():]


def apply_three_line_tables(xml: bytes) -> tuple[bytes, int]:
    """Set academic three-line borders (三线表) on every <w:tbl> in <w:body>."""
    body_start = xml.find(b"<w:body>")
    if body_start < 0:
        return xml, 0
    head, body = xml[:body_start], xml[body_start:]
    count = 0

    def style_table(m: re.Match[bytes]) -> bytes:
        nonlocal count
        tbl = m.group(0)
        count += 1
        pr_m = _TBL_PR_RE.search(tbl)
        if pr_m:
            new_pr = _insert_in_props(
                pr_m.group(0), b"</w:tblPr>", _TBL_BORDERS_RE, _TBL_AFTER_RE, _THREE_LINE_TBL_BORDERS
            )
            tbl = tbl[:pr_m.start()] + new_pr + tbl[pr_m.end():]
        else:
            open_m = re.match(rb"<w:tbl(?:\s[^>]*)?>", tbl)
            if open_m:
                tbl = (
                    tbl[:open_m.end()]
                    + b"<w:tblPr>" + _THREE_LINE_TBL_BORDERS + b"</w:tblPr>"
                    + tbl[open_m.end():]
                )
        # Add 0.75 pt bottom rule to every cell in the first (header) row.
        tr_m = _TR_RE.search(tbl)
        if tr_m:
            first_row = _TC_RE.sub(lambda cm: _style_header_cell(cm.group(0)), tr_m.group(0))
            tbl = tbl[:tr_m.start()] + first_row + tbl[tr_m.end():]
        return tbl

    new_body = _TBL_RE.sub(style_table, body)
    return head + new_body, count


def postprocess(docx_path: str, three_line_tables: bool = True) -> None:
    with zipfile.ZipFile(docx_path, "r") as zin:
        names = zin.namelist()
        contents = {n: zin.read(n) for n in names}

    xml = contents["word/document.xml"]
    new_xml, n_para = process_document_xml(xml)
    n_tbl = 0
    if three_line_tables:
        new_xml, n_tbl = apply_three_line_tables(new_xml)

    if n_para == 0 and n_tbl == 0:
        print("postprocess_styles: no leading paragraphs or tables modified.")
        return

    contents["word/document.xml"] = new_xml
    tmp_path = docx_path + ".stytmp"
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in contents.items():
            zout.writestr(name, data)
    os.replace(tmp_path, docx_path)
    print(f"postprocess_styles: reassigned {n_para} leading paragraph(s), "
          f"styled {n_tbl} three-line table(s) in {os.path.basename(docx_path)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("docx_path", help="Target .docx file to postprocess in place")
    ap.add_argument("--no-three-line-tables", action="store_true",
                    help="Skip injecting three-line borders on Word tables")
    args = ap.parse_args()
    postprocess(args.docx_path, three_line_tables=not args.no_three_line_tables)
