#!/usr/bin/env python3
"""
Static site generator for the Texturang website.

Converts Markdown files in `web/content/` into clean, readable HTML pages in
`web/site/` using only the Python standard library.

Usage:
    python web/build.py
"""
from __future__ import annotations

import html
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_DIR.parent
CONTENT_DIR = WEB_DIR / "content"
SITE_DIR = WEB_DIR / "site"
STYLE_SRC = WEB_DIR / "style.css"


@dataclass
class Page:
    slug: str
    title: str
    description: str
    nav_order: int
    body_md: str
    body_html: str = ""

    @property
    def filename(self) -> str:
        return f"{self.slug}.html"


def parse_frontmatter(text: str) -> Tuple[Dict[str, str], str]:
    """Parses optional `---` frontmatter blocks at the top of a Markdown file."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    meta: Dict[str, str] = {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
        if ":" in lines[idx]:
            key, val = lines[idx].split(":", 1)
            meta[key.strip()] = val.strip()

    if end_idx is None:
        return {}, text

    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def slugify(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9\s-]", "", text).strip().lower()
    return re.sub(r"[\s-]+", "-", clean)


def format_inline(text: str) -> str:
    """Converts inline Markdown syntax (code, links, images, bold, italic) to HTML."""
    # Protect inline code spans first so inner symbols are not parsed.
    code_tokens: List[str] = []

    def _store_code(match: re.Match[str]) -> str:
        code_tokens.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    text = re.sub(r"`([^`]+)`", _store_code, text)
    text = html.escape(text)

    # Images ![alt](src)
    text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        r'<img src="\2" alt="\1">',
        text,
    )
    # Links [label](url)
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        r'<a href="\2">\1</a>',
        text,
    )
    # Bold **text**
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    # Italic *text*
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    for idx, token in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", token)

    return text


def _is_table_separator(line: str) -> bool:
    stripped = line.strip().strip("|")
    if not stripped:
        return False
    cells = [c.strip() for c in stripped.split("|")]
    return all(bool(re.fullmatch(r":?-{3,}:?", c)) for c in cells)


def _split_table_row(line: str) -> List[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def markdown_to_html(md_text: str) -> str:
    """Converts a subset of GitHub-flavored Markdown into semantic HTML."""
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            i += 1
            continue

        # Fenced code block ```lang
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: List[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1  # consume closing ```
            cls_attr = f' class="language-{html.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls_attr}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Horizontal rule
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            out.append("<hr>")
            i += 1
            continue

        # ATX Headings (# .. ######)
        h_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if h_match:
            level = len(h_match.group(1))
            raw_title = h_match.group(2).strip()
            anchor = slugify(raw_title)
            out.append(f'<h{level} id="{anchor}">{format_inline(raw_title)}</h{level}>')
            i += 1
            continue

        # Blockquote (> ...)
        if stripped.startswith(">"):
            quote_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            inner = markdown_to_html("\n".join(quote_lines))
            out.append(f"<blockquote>\n{inner}\n</blockquote>")
            continue

        # Pipe table
        if "|" in line and i + 1 < n and _is_table_separator(lines[i + 1]):
            headers = _split_table_row(line)
            i += 2  # skip header and separator
            rows: List[List[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            thead = "".join(f"<th>{format_inline(h)}</th>" for h in headers)
            tbody_rows = []
            for r in rows:
                tds = "".join(f"<td>{format_inline(c)}</td>" for c in r)
                tbody_rows.append(f"<tr>{tds}</tr>")
            out.append(
                "<table>\n"
                f"<thead><tr>{thead}</tr></thead>\n"
                f"<tbody>\n{chr(10).join(tbody_rows)}\n</tbody>\n"
                "</table>"
            )
            continue

        # Unordered list (- or *)
        if re.match(r"^[-*]\s+", stripped):
            items: List[str] = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                item_text = re.sub(r"^[-*]\s+", "", lines[i].strip())
                items.append(f"<li>{format_inline(item_text)}</li>")
                i += 1
            out.append("<ul>\n" + "\n".join(items) + "\n</ul>")
            continue

        # Ordered list (1. ...)
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_text = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                items.append(f"<li>{format_inline(item_text)}</li>")
                i += 1
            out.append("<ol>\n" + "\n".join(items) + "\n</ol>")
            continue

        # Paragraph (collect consecutive non-special lines)
        para_lines: List[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith("```")
                or cur.startswith(">")
                or re.match(r"^#{1,6}\s+", cur)
                or re.match(r"^[-*]\s+", cur)
                or re.match(r"^\d+\.\s+", cur)
                or re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", cur)
                or ("|" in lines[i] and i + 1 < n and _is_table_separator(lines[i + 1]))
            ):
                break
            para_lines.append(cur)
            i += 1
        out.append(f"<p>{format_inline(' '.join(para_lines))}</p>")

    return "\n\n".join(out)


def read_version() -> str:
    version_file = REPO_ROOT / "version.txt"
    if version_file.exists():
        return version_file.read_text(encoding="utf-8").strip()
    return "0.1.0"


def render_page_html(page: Page, all_pages: List[Page], version: str) -> str:
    nav_links = []
    for p in all_pages:
        current = ' aria-current="page"' if p.slug == page.slug else ""
        nav_links.append(f'<a href="{p.filename}"{current}>{html.escape(p.title)}</a>')
    nav_html = "\n          ".join(nav_links)

    full_title = (
        "Texturang" if page.slug == "index" else f"{page.title} — Texturang"
    )
    meta_desc = (
        f'\n  <meta name="description" content="{html.escape(page.description)}">'
        if page.description
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">{meta_desc}
  <title>{html.escape(full_title)}</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <header class="site-header">
    <div class="container header-inner">
      <a class="site-brand" href="index.html">Texturang</a>
      <nav class="site-nav" aria-label="Primary">
          {nav_html}
      </nav>
    </div>
  </header>

  <main class="container">
{page.body_html}
  </main>

  <footer class="site-footer">
    <div class="container">
      Texturang v{html.escape(version)} &middot; Procedural Node-Based Texture Studio
    </div>
  </footer>
</body>
</html>
"""


def build_site() -> List[Path]:
    """Reads all Markdown files in `web/content/` and writes HTML to `web/site/`."""
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    version = read_version()

    pages: List[Page] = []
    for md_path in sorted(CONTENT_DIR.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        meta, body_md = parse_frontmatter(raw)
        slug = md_path.stem
        title = meta.get("title", slug.replace("-", " ").title())
        description = meta.get("description", "")
        nav_order = int(meta.get("nav_order", "99"))
        pages.append(
            Page(
                slug=slug,
                title=title,
                description=description,
                nav_order=nav_order,
                body_md=body_md,
                body_html=markdown_to_html(body_md),
            )
        )

    pages.sort(key=lambda p: (p.nav_order, p.slug))

    written: List[Path] = []
    for page in pages:
        out_path = SITE_DIR / page.filename
        out_path.write_text(render_page_html(page, pages, version), encoding="utf-8")
        written.append(out_path)

    if STYLE_SRC.exists():
        dst_css = SITE_DIR / "style.css"
        shutil.copy2(STYLE_SRC, dst_css)
        written.append(dst_css)

    return written


if __name__ == "__main__":
    files = build_site()
    print(f"Built Texturang website ({len(files)} files):")
    for f in files:
        print(f"  -> {f.relative_to(REPO_ROOT)}")
