"""
figgrab — Save a high-res figure from a paper URL with auto-detected metadata.

Usage:
    python figgrab.py <url>                  # image URL or paper page URL
    python figgrab.py <url> --out <dir>      # custom output folder (default: ./library)
    python figgrab.py <url> --fig 3          # override figure number if not auto-detected

The tool will:
    1. Try to extract a DOI from the URL itself.
    2. If not found, fetch the URL as HTML and look for DOI / citation_* meta tags.
    3. Query CrossRef for canonical metadata (first author, year, journal).
    4. Download the image with a proper Referer header.
    5. Save it as: <FirstAuthor>_<Year>_<JournalAbbr>_fig<N>.<ext>
       with a sidecar .json containing the full metadata.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests

# ---------------------------------------------------------------------------
# DOI extraction
# ---------------------------------------------------------------------------

# General DOI pattern. CrossRef officially says DOIs match: 10.NNNN/<anything>.
# We restrict the suffix to URL-safe chars and stop at common terminators.
DOI_REGEX = re.compile(r"10\.\d{4,9}/[^\s\"'<>?#&]+", re.IGNORECASE)

# Wiley 期刊代号 → DOI 后缀前缀的映射。
# Wiley 的图片 URL 形如 .../cms/asset/<uuid>/<code><num>-fig-NNNN-m.jpg
# 内部代号（如 ele70345）跟 DOI 后缀（ele.70345）是确定性映射，
# 只是中间多/少一个 "."。我们只列字母代号部分，数字部分直接拼。
WILEY_JOURNAL_CODES = {
    # 生态学常看
    "ele":  "10.1111/ele.",   # Ecology Letters
    "mec":  "10.1111/mec.",   # Molecular Ecology
    "gcb":  "10.1111/gcb.",   # Global Change Biology
    "jbi":  "10.1111/jbi.",   # Journal of Biogeography
    "geb":  "10.1111/geb.",   # Global Ecology and Biogeography
    "nph":  "10.1111/nph.",   # New Phytologist
    "fec":  "10.1111/1365-2435.",  # Functional Ecology (注意 ISSN 风格 DOI)
    "jane": "10.1111/1365-2656.",  # Journal of Animal Ecology
    "ddi":  "10.1111/ddi.",   # Diversity and Distributions
    "oik":  "10.1111/oik.",   # Oikos
    "ecog": "10.1111/ecog.",  # Ecography
    "btp":  "10.1111/btp.",   # Biotropica
    "csp2": "10.1002/csp2.",  # Conservation Science and Practice
    # 进化 / 微生物
    "evo":  "10.1111/evo.",   # Evolution (legacy)
    "jeb":  "10.1111/jeb.",   # Journal of Evolutionary Biology
    "1462-2920": "10.1111/1462-2920.",  # Environmental Microbiology
    # ESA 期刊（Wiley 托管但 DOI 前缀是 10.1002，不是 10.1111）
    "ecy":  "10.1002/ecy.",   # Ecology
    "eap":  "10.1002/eap.",   # Ecological Applications
    "ecm":  "10.1002/ecm.",   # Ecological Monographs
    "ecs2": "10.1002/ecs2.",  # Ecosphere
    "fee":  "10.1002/fee.",   # Frontiers in Ecology and the Environment
    "bes2": "10.1002/bes2.",  # Bulletin of the ESA
}


def _wiley_doi_from_match(match: re.Match) -> str | None:
    """从 Wiley CDN 文件名捕获组拼出 DOI。

    捕获组示例: 'ele70345' / 'fec13456' / '1462-2920.16789'
    返回: '10.1111/ele.70345' / '10.1111/1365-2435.13456' / ...
    没有匹配的代号 → None（让上层逻辑 fallback）
    """
    code_with_num = match.group(1)
    # 把字母前缀和数字尾巴分开
    m = re.match(r"^([a-z0-9\-]+?)[\.\-]?(\d+)$", code_with_num, re.IGNORECASE)
    if not m:
        return None
    code, num = m.group(1).lower(), m.group(2)
    # 字典里查前缀；查不到就放弃，让用户用文章页 URL 兜底
    if code not in WILEY_JOURNAL_CODES:
        return None
    return WILEY_JOURNAL_CODES[code] + num


# Publisher-specific URL → DOI rules (when DOI prefix isn't in the URL).
# Each entry: (host_substring_to_match, regex_with_one_capture, template).
# `template` 可以是字符串（用 .format() 填入捕获组）或可调用对象
# （接受 re.Match，返回 DOI 字符串或 None）。
PUBLISHER_DOI_RULES = [
    # Nature: /articles/s41586-023-06792-0  →  10.1038/s41586-023-06792-0
    (
        "nature.com",
        re.compile(r"/articles/([a-z0-9\-]+)", re.IGNORECASE),
        "10.1038/{}",
    ),
    # Wiley CDN 图片: /cms/asset/<uuid>/ele70345-fig-0002-m.jpg
    # → 10.1111/ele.70345
    (
        "onlinelibrary.wiley.com",
        re.compile(r"/cms/asset/[^/]+/([a-z0-9\-]+?)-fig-", re.IGNORECASE),
        _wiley_doi_from_match,
    ),
    # Springer Link: /article/10.1007/s00442-... already has the full DOI in URL
    # so it'll be caught by the generic regex. No special rule needed.
    # BMC: /articles/s12862-023-... → 10.1186/s12862-023-...  (a bit risky to
    # generalize; skip unless you need it)
]


def extract_doi_from_string(text: str) -> str | None:
    """Pull the first plausible DOI out of any string (URL, HTML, etc)."""
    # Try generic regex first
    m = DOI_REGEX.search(text)
    if m:
        doi = m.group(0)
        # Strip trailing punctuation
        doi = re.sub(r"[.,);\]]+$", "", doi)
        # If we matched a publisher CDN URL like "10.1126/science.adk5897/asset/...",
        # the real DOI ends before "/asset", "/figure", etc.
        for terminator in (
            "/asset", "/figure", "/full", "/abstract", "/pdf", "/epdf", "/fulltext",
        ):
            idx = doi.find(terminator)
            if idx > 0:
                doi = doi[:idx]
                break
        # PLOS: DOIs in image URLs include suffixes like ".g001" pointing at the
        # specific figure asset. The journal article DOI is everything before that.
        plos_fig = re.search(r"\.g\d+$", doi)
        if plos_fig:
            doi = doi[: plos_fig.start()]
        return doi

# Generic regex didn't match — try publisher-specific rules (URL-only)
    for host, pat, template in PUBLISHER_DOI_RULES:
        if host in text.lower():
            pm = pat.search(text)
            if pm:
                # template 既支持 "10.1038/{}".format() 也支持函数转换
                if callable(template):
                    doi = template(pm)
                    if doi:
                        return doi
                else:
                    return template.format(pm.group(1))
    return None


# ---------------------------------------------------------------------------
# ScienceDirect PII (alternative identifier) 兜底
# ---------------------------------------------------------------------------

# Elsevier 的 PII 是 17 位字符（S 开头 + 16 位字母数字）。
# 出现在两种 URL 里:
#   文献页: /science/article/pii/S1360138523001255
#   图片:   /content/image/1-s2.0-S1360138523001255-gr1_lrg.jpg
PII_REGEX = re.compile(r"\b(S[0-9X]{16}|[0-9X]{8}\d{2}\d{4}[0-9X])\b", re.IGNORECASE)


def extract_pii_from_string(text: str) -> str | None:
    """从 URL 抽 ScienceDirect/Elsevier 的 PII。"""
    m = PII_REGEX.search(text)
    if m:
        return m.group(1).upper()
    return None


def pii_to_doi(pii: str) -> str | None:
    """用 CrossRef 的 alternative-id 过滤器把 PII 转成 DOI。

    这是确定性查询（PII 在 CrossRef 里是次级标识符），
    不是模糊全文搜索，不会匹配错论文。
    """
    try:
        r = requests.get(
            "https://api.crossref.org/works",
            params={"filter": f"alternative-id:{pii}", "rows": 1},
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        if r.status_code != 200:
            return None
        items = r.json().get("message", {}).get("items", [])
        if items:
            return items[0].get("DOI")
    except Exception as e:
        print(f"  ! PII→DOI lookup failed: {e}", file=sys.stderr)
    return None


def find_doi_in_html(html: str) -> str | None:
    """Look for DOI in citation_doi meta tag first, then anywhere in HTML."""
    # citation_doi is the gold standard
    m = re.search(
        r'<meta[^>]+name=["\']citation_doi["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    # dc.identifier sometimes carries DOI
    m = re.search(
        r'<meta[^>]+name=["\']dc\.identifier["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    if m and "10." in m.group(1):
        return extract_doi_from_string(m.group(1))
    # Fallback: any DOI-looking string in the HTML
    return extract_doi_from_string(html)


# ---------------------------------------------------------------------------
# Figure number extraction
# ---------------------------------------------------------------------------

# Common patterns in figure URLs across publishers:
#   .../figures/2          (Nature)
#   .../fig01.jpg          (Wiley/Elsevier/PNAS)
#   .../figure/2           (generic)
#   .../F1.large.jpg       (some BMJ-style)
#   .../g001               (PLOS)
#   .../gr1.jpg            (Elsevier)
FIG_PATTERNS = [
    re.compile(r"/figures?/(\d+)", re.IGNORECASE),
    # fig01 / fig-01 / fig_01 / .fig1 / fig.1 — also matches no-separator like "pnas.231...fig01"
    re.compile(r"fig(?:ure)?[\-_.]?0*(\d+)", re.IGNORECASE),
    re.compile(r"[/\-_.]gr0*(\d+)", re.IGNORECASE),       # Elsevier "gr1"
    re.compile(r"[/\-_.]g0*(\d+)\b", re.IGNORECASE),      # PLOS "g001"
    re.compile(r"[/\-_.]f0*(\d+)\b", re.IGNORECASE),      # generic "f1"
]


def extract_fig_number(url: str) -> int | None:
    for pat in FIG_PATTERNS:
        m = pat.search(url)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    return None


# ---------------------------------------------------------------------------
# Image-URL detection & high-res upgrades
# ---------------------------------------------------------------------------

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff")


def looks_like_image_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    if path.endswith(IMAGE_EXTS):
        return True
    # PLOS-style: image?id=...g001&size=large  -> path has no ext but query gives it away
    if "image" in path and ("size=" in url or "g0" in url):
        return True
    return False


def upgrade_to_highres(url: str) -> str:
    """Apply known low->high-res URL rewrites for major publishers."""
    # PLOS: size=medium / size=inline -> size=large
    url = re.sub(r"([?&])size=(?:medium|inline|small)", r"\1size=large", url)
    # Wiley: -m (medium) -> -l (large) in figure filenames like ele.14123-fig-0001-m.jpg
    url = re.sub(r"(-fig-\d+)-m(\.\w+)$", r"\1-l\2", url)
    # Elsevier: gr1.jpg -> gr1_lrg.jpg if the "_lrg" version isn't already there
    if re.search(r"/gr\d+\.(jpg|jpeg|png)$", url) and "_lrg" not in url:
        url = re.sub(r"(/gr\d+)\.(jpg|jpeg|png)$", r"\1_lrg.\2", url)
    return url


# ---------------------------------------------------------------------------
# Extract image URL from publisher figure pages (when user gives a figure
# page URL like https://www.nature.com/articles/.../figures/4 instead of a
# direct image URL).
# ---------------------------------------------------------------------------

def extract_image_url_from_figure_page(
    html: str,
    page_url: str,
    doi: str | None = None,
) -> str | None:
    """Pull the highest-resolution image URL out of a publisher's figure page.

    If ``doi`` is provided we strongly prefer URLs that contain the DOI's
    suffix — this avoids accidentally picking up the journal's logo or other
    page chrome that happens to live on the same CDN.

    Strategies (in order):
    1. <picture><source srcset="..."> — Nature uses this; the largest source
       is typically the full-size image on media.springernature.com.
    2. og:image meta tag — most publishers set this.
    3. <img> tags whose src points at known image-CDN domains.
    """
    # The DOI suffix (everything after "10.NNNN/") is what publishers embed
    # in figure URLs. e.g. DOI 10.1038/s41467-025-60106-8 -> "s41467-025-60106-8".
    doi_suffix = doi.split("/", 1)[1] if doi and "/" in doi else None

    # Junk patterns: URLs with these substrings are page chrome, not figures.
    JUNK_TOKENS = (
        "/uploads/product/",  # journal logo / CMS assets
        "header-",
        "logo",
        "/icons/",
        "sprite",
        "favicon",
        "/banners/",
    )

    def looks_like_figure_url(u: str) -> bool:
        """Heuristic: is this URL plausibly the paper's figure?"""
        ul = u.lower()
        # Reject obvious page chrome
        if any(tok in ul for tok in JUNK_TOKENS):
            return False
        # Reject SVGs (figures are raster; SVGs on these pages are UI)
        if ul.split("?")[0].endswith(".svg"):
            return False
        # If we know the DOI, demand its suffix appears in the URL
        if doi_suffix:
            # Nature URL-encodes the DOI: "10.1038/s41467-..." -> "10.1038%2Fs41467-..."
            # We check for the raw suffix which appears in both forms.
            if doi_suffix.lower() not in ul:
                return False
        return True

    # 1) Collect candidates from <picture><source srcset>
    sources = re.findall(
        r'<source[^>]+srcset=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    candidates: list[str] = []
    for srcset in sources:
        for piece in srcset.split(","):
            u = piece.strip().split()[0] if piece.strip() else ""
            if u and looks_like_figure_url(u):
                candidates.append(u)

    # Among candidates, prefer "/full/" (full resolution) over thumbnails
    if candidates:
        full_res = [u for u in candidates if "/full/" in u]
        chosen = full_res[0] if full_res else candidates[0]
        return _absolutize(chosen, page_url)

    # 2) og:image meta tag (only useful if it looks like a real image URL)
    m = re.search(
        r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        re.IGNORECASE,
    )
    if m:
        candidate = m.group(1)
        if (
            any(candidate.lower().split("?")[0].endswith(ext) for ext in IMAGE_EXTS)
            and looks_like_figure_url(candidate)
        ):
            return _absolutize(candidate, page_url)

    # 3) <img> tags on known image CDNs
    cdn_hosts = (
        "media.springernature.com",
        "ars.els-cdn.com",
        "onlinelibrary.wiley.com",
        "journals.plos.org",
        "www.science.org/cms",
        "www.pnas.org/cms",
    )
    img_tags = re.findall(r'<img[^>]+>', html, re.IGNORECASE)
    img_candidates: list[str] = []
    for tag in img_tags:
        src_match = re.search(
            r'(?:data-src|srcset|src)=["\']([^"\']+)["\']', tag, re.IGNORECASE
        )
        if not src_match:
            continue
        src = src_match.group(1).split(",")[0].split()[0]  # take first if srcset
        for host in cdn_hosts:
            if host in src and looks_like_figure_url(src):
                img_candidates.append(src)
                break
    if img_candidates:
        full_res = [u for u in img_candidates if "/full/" in u]
        chosen = full_res[0] if full_res else img_candidates[0]
        return _absolutize(chosen, page_url)

    return None


def _absolutize(url: str, base: str) -> str:
    """Convert a protocol-relative or relative URL into an absolute one."""
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("/"):
        parsed = urlparse(base)
        return f"{parsed.scheme}://{parsed.netloc}{url}"
    return url


# ---------------------------------------------------------------------------
# CrossRef metadata
# ---------------------------------------------------------------------------

CROSSREF_API = "https://api.crossref.org/works/{doi}"
USER_AGENT = "figgrab/0.1 (research tool; mailto:user@example.com)"


def fetch_crossref(doi: str) -> dict | None:
    try:
        r = requests.get(
            CROSSREF_API.format(doi=doi),
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        if r.status_code != 200:
            return None
        msg = r.json().get("message")
        if not msg:
            return None
        # Normalize the few fields we care about
        authors = msg.get("author") or []
        first_author_family = authors[0].get("family") if authors else None
        # Year: try 'published-print' -> 'published-online' -> 'issued' -> 'created'
        year = None
        for k in ("published-print", "published-online", "issued", "created"):
            if k in msg and msg[k].get("date-parts"):
                year = msg[k]["date-parts"][0][0]
                break
        journal = None
        if msg.get("container-title"):
            journal = msg["container-title"][0]
        # short journal name (Crossref often provides this)
        journal_short = None
        if msg.get("short-container-title"):
            journal_short = msg["short-container-title"][0]

        return {
            "doi": msg.get("DOI"),
            "title": (msg.get("title") or [None])[0],
            "first_author": first_author_family,
            "all_authors": [
                f"{a.get('given', '')} {a.get('family', '')}".strip() for a in authors
            ],
            "year": year,
            "journal": journal,
            "journal_short": journal_short,
            "url": msg.get("URL"),
        }
    except Exception as e:
        print(f"  ! CrossRef lookup failed: {e}", file=sys.stderr)
        return None


def fetch_meta_from_html(html: str, doi: str | None = None) -> dict | None:
    """Fallback: extract paper metadata from citation_* meta tags in the page.

    Most academic publishers (Nature, Science, PNAS, Wiley, Elsevier, etc.)
    embed Highwire Press metadata tags in the HTML head:
        <meta name="citation_author" content="...">
        <meta name="citation_journal_title" content="...">
        <meta name="citation_publication_date" content="2026/01/15">
        <meta name="citation_doi" content="...">
    This is exactly what Google Scholar and Zotero use, so it's reliable.
    """
    def meta(name: str) -> str | None:
        m = re.search(
            rf'<meta[^>]+name=["\']{re.escape(name)}["\'][^>]+content=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        if not m:
            # Try with content first, name second (some publishers swap order)
            m = re.search(
                rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']{re.escape(name)}["\']',
                html,
                re.IGNORECASE,
            )
        return m.group(1).strip() if m else None

    def meta_all(name: str) -> list[str]:
        # citation_author appears multiple times, one per author
        pattern = rf'<meta[^>]+name=["\']{re.escape(name)}["\'][^>]+content=["\']([^"\']+)["\']'
        results = [m.group(1).strip() for m in re.finditer(pattern, html, re.IGNORECASE)]
        # Also try reversed order
        pattern2 = rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']{re.escape(name)}["\']'
        results.extend(
            m.group(1).strip() for m in re.finditer(pattern2, html, re.IGNORECASE)
        )
        # Dedupe while preserving order
        seen = set()
        unique = []
        for r in results:
            if r not in seen:
                seen.add(r)
                unique.append(r)
        return unique

    authors = meta_all("citation_author")
    if not authors:
        # Some publishers use "citation_authors" (singular meta with all authors joined)
        joined = meta("citation_authors")
        if joined:
            authors = [a.strip() for a in re.split(r"[;,]| and ", joined) if a.strip()]

    # Authors in citation_author are usually "Last, First" — normalize
    first_author_family = None
    if authors:
        first = authors[0]
        if "," in first:
            # "van Galen, Laura" -> family = "van Galen"
            first_author_family = first.split(",", 1)[0].strip()
        else:
            # "Laura van Galen" -> family = last word(s); naive but works most of the time
            parts = first.split()
            first_author_family = parts[-1] if parts else first

    # Date: citation_publication_date or citation_date — formats vary
    year = None
    for date_tag in ("citation_publication_date", "citation_date", "citation_online_date"):
        date_str = meta(date_tag)
        if date_str:
            ym = re.search(r"\b(19|20)\d{2}\b", date_str)
            if ym:
                year = int(ym.group(0))
                break

    journal = meta("citation_journal_title")
    journal_short = meta("citation_journal_abbrev")
    title = meta("citation_title")
    found_doi = meta("citation_doi") or doi

    if not (first_author_family or journal or year):
        # Got nothing useful
        return None

    return {
        "doi": found_doi,
        "title": title,
        "first_author": first_author_family,
        "all_authors": authors,
        "year": year,
        "journal": journal,
        "journal_short": journal_short,
        "url": meta("citation_public_url") or meta("citation_abstract_html_url"),
    }


# ---------------------------------------------------------------------------
# Filename construction
# ---------------------------------------------------------------------------

# Hand-curated short forms for journals you'll see most often in ecology.
# Falls back to crossref's "short-container-title" if not in this map.
JOURNAL_ABBREV = {
    "nature": "Nature",
    "science": "Science",
    "proceedings of the national academy of sciences": "PNAS",
    "proceedings of the national academy of sciences of the united states of america": "PNAS",
    "ecology letters": "EcolLett",
    "global ecology and biogeography": "GEB",
    "methods in ecology and evolution": "MEE",
    "ecology": "Ecology",
    "the isme journal": "ISMEJ",
    "isme journal": "ISMEJ",
    "new phytologist": "NewPhyt",
    "nature communications": "NatComm",
    "nature ecology & evolution": "NatEcolEvol",
    "nature climate change": "NatClim",
    "current biology": "CurrBiol",
    "trends in ecology & evolution": "TREE",
    "journal of ecology": "JEcol",
    "journal of biogeography": "JBiogeo",
    "plos one": "PLOSONE",
    "plos biology": "PLOSBio",
}


def journal_to_abbrev(journal: str | None, fallback_short: str | None = None) -> str:
    if not journal:
        return fallback_short.replace(" ", "") if fallback_short else "UnknownJournal"
    key = journal.strip().lower()
    if key in JOURNAL_ABBREV:
        return JOURNAL_ABBREV[key]
    if fallback_short:
        return re.sub(r"[^A-Za-z0-9]", "", fallback_short)
    # Otherwise: take initials of the journal title
    words = re.findall(r"[A-Za-z]+", journal)
    if len(words) <= 2:
        return "".join(words)
    return "".join(w[0].upper() for w in words if w[0].isupper() or len(w) > 3)


SAFE_NAME = re.compile(r"[^A-Za-z0-9_\-]")


def safe(s: str) -> str:
    return SAFE_NAME.sub("", s) if s else ""


def build_filename(meta: dict, fig_n: int | None, ext: str) -> str:
    author = safe(meta.get("first_author") or "UnknownAuthor")
    year = meta.get("year") or "XXXX"
    journal = safe(journal_to_abbrev(meta.get("journal"), meta.get("journal_short")))
    fig_part = f"fig{fig_n}" if fig_n is not None else "figX"
    return f"{author}_{year}_{journal}_{fig_part}{ext}"


# ---------------------------------------------------------------------------
# Image download
# ---------------------------------------------------------------------------

def download_image(image_url: str, referer: str | None = None) -> tuple[bytes, str]:
    """Returns (image_bytes, file_extension_with_dot)."""
    headers = {"User-Agent": USER_AGENT}
    if referer:
        headers["Referer"] = referer
    r = requests.get(image_url, headers=headers, timeout=30, allow_redirects=True)
    r.raise_for_status()

    content_type = r.headers.get("Content-Type", "").lower()
    # Decide extension: prefer URL extension, fall back to content-type
    path = urlparse(r.url).path.lower()
    ext = None
    for e in IMAGE_EXTS:
        if path.endswith(e):
            ext = e
            break
    if ext is None:
        if "jpeg" in content_type or "jpg" in content_type:
            ext = ".jpg"
        elif "png" in content_type:
            ext = ".png"
        elif "webp" in content_type:
            ext = ".webp"
        elif "gif" in content_type:
            ext = ".gif"
        elif "tiff" in content_type:
            ext = ".tif"
        else:
            ext = ".bin"  # let the user investigate
    return r.content, ext


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def fetch_html(url: str) -> str | None:
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
        if r.status_code == 200 and "html" in r.headers.get("Content-Type", "").lower():
            return r.text
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# 新流程：从 ~/Downloads 找用户刚另存为的图片
# ---------------------------------------------------------------------------

import shutil
import subprocess
import time

# 浏览器另存为后到用户敲 gfig 之间的时间窗口（秒）。
# 太短：用户慢一点就找不到；太长：可能误抓更早下载的别的图。
# 120 秒是经验值，覆盖"另存为 + 复制 URL + 切到终端 + 敲命令"。
RECENT_WINDOW_SECONDS = 120


def read_clipboard() -> str | None:
    """从 macOS 剪贴板读字符串（pbpaste）。"""
    try:
        r = subprocess.run(
            ["pbpaste"], capture_output=True, text=True, timeout=3
        )
        if r.returncode == 0:
            return r.stdout.strip() or None
    except Exception:
        pass
    return None


def find_recent_downloads(
    downloads_dir: Path,
    window_seconds: int = RECENT_WINDOW_SECONDS,
) -> list[Path]:
    """返回 downloads_dir 里在 window_seconds 秒内创建过的图片文件，按时间从新到旧排序。

    用 mtime（修改时间）而不是 ctime——浏览器写完文件后 mtime 就定下来了，
    跨平台行为一致。
    """
    if not downloads_dir.is_dir():
        return []
    now = time.time()
    cutoff = now - window_seconds
    candidates = []
    for ext in IMAGE_EXTS:
        # 同时匹配大小写扩展名
        candidates.extend(downloads_dir.glob(f"*{ext}"))
        candidates.extend(downloads_dir.glob(f"*{ext.upper()}"))
    # 去重（macOS 文件系统大小写不敏感时 glob 可能重复匹配）
    seen: set[Path] = set()
    unique = []
    for p in candidates:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    # 按 mtime 倒序、过滤窗口
    recent = [p for p in unique if p.stat().st_mtime >= cutoff]
    recent.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return recent


def pick_downloaded_image(downloads_dir: Path) -> Path | None:
    """找出用户刚保存的图。0 张报错；1 张直接用；多张让用户选。返回 None 表示放弃。"""
    recent = find_recent_downloads(downloads_dir)
    if not recent:
        print(
            f"\n  ! 在 {downloads_dir} 里找不到最近 {RECENT_WINDOW_SECONDS} 秒内"
            f"保存的图片文件。\n"
            f"    流程提醒：\n"
            f"      1. 浏览器右键图片 → 另存为 → 存到 {downloads_dir}\n"
            f"      2. 浏览器复制地址栏 URL\n"
            f"      3. 终端敲 gfig\n"
            f"    如果你已经存了图但超过 {RECENT_WINDOW_SECONDS} 秒，"
            f"重新另存一次再跑。",
            file=sys.stderr,
        )
        return None
    if len(recent) == 1:
        p = recent[0]
        age = int(time.time() - p.stat().st_mtime)
        print(f"  · 找到刚保存的图: {p.name} ({age} 秒前)")
        return p
    # 多张候选 → 让用户选
    print(f"  · 在 {downloads_dir} 里找到 {len(recent)} 张近期图片：")
    for i, p in enumerate(recent, 1):
        age = int(time.time() - p.stat().st_mtime)
        print(f"    [{i}] {p.name} ({age} 秒前)")
    while True:
        choice = input(f"    选哪张？ [1-{len(recent)}, 回车取消]: ").strip()
        if not choice:
            return None
        try:
            idx = int(choice)
            if 1 <= idx <= len(recent):
                return recent[idx - 1]
        except ValueError:
            pass
        print(f"    请输入 1 到 {len(recent)} 之间的数字。")


def confirm_overwrite(target: Path) -> bool:
    """同名文件已存在 → 询问是否覆盖。回车默认 N（不覆盖）。"""
    print(f"\n  ! library/ 里已存在同名文件: {target.name}")
    ans = input("    是否覆盖？ [y/N]: ").strip().lower()
    return ans in ("y", "yes")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def get_doi_for_url(url: str) -> tuple[str | None, str | None]:
    """三层兜底拿 DOI。返回 (doi, html_cache) — html 缓存以备调用方复用。"""
    # 第 1 层：URL 里直接有 DOI
    doi = extract_doi_from_string(url)
    if doi:
        print(f"  · DOI from URL: {doi}")
        return doi, None

    # 第 2 层：URL 里有 PII（ScienceDirect/Elsevier）→ CrossRef 反查
    pii = extract_pii_from_string(url)
    if pii:
        print(f"  · PII from URL: {pii} → looking up DOI...")
        doi = pii_to_doi(pii)
        if doi:
            print(f"  · DOI from PII: {doi}")
            return doi, None
        print("  ! CrossRef 不认这个 PII。继续尝试其他方法...")

    # 第 3 层：fetch URL HTML 找 citation_doi meta tag
    print("  · No DOI in URL, fetching page...")
    html = fetch_html(url)
    if html:
        doi = find_doi_in_html(html)
        if doi:
            print(f"  · DOI from page: {doi}")
            return doi, html
    return None, html


def get_meta_for_doi(doi: str, url: str, html: str | None = None) -> dict | None:
    """先 CrossRef 后 HTML meta tags 兜底拿元数据。"""
    print("  · Querying CrossRef...")
    meta = fetch_crossref(doi)
    if meta:
        return meta
    print("  ! CrossRef 没有该 DOI（论文太新或未收录）。Falling back to page meta tags...")
    if html is None:
        html = fetch_html(url)
    if html:
        meta = fetch_meta_from_html(html, doi=doi)
    if not meta:
        article_url = re.sub(r"/figures?/\d+/?$", "", url)
        if article_url != url:
            print(f"  · Trying main article page: {article_url}")
            article_html = fetch_html(article_url)
            if article_html:
                meta = fetch_meta_from_html(article_html, doi=doi)
    if meta:
        print("  · Got metadata from page meta tags ✓")
    return meta


def process(
    url: str,
    out_dir: Path,
    downloads_dir: Path,
    fig_override: int | None = None,
    image_path_override: Path | None = None,
) -> None:
    """主流程。

    url: 文章页或图片页 URL（用于抽元数据，不用于下载）
    out_dir: library/ 目录
    downloads_dir: 扫"刚保存的图"用的目录（默认 ~/Downloads）
    fig_override: 手动指定图编号
    image_path_override: 手动指定本地图路径（跳过 ~/Downloads 扫描）
    """
    print(f"→ Input URL: {url}")

    # ---- 第 1 步：拿 DOI ----
    doi, html = get_doi_for_url(url)
    if not doi:
        print(
            "\n  ! 拿不到 DOI。可能的原因：\n"
            "    • URL 不属于已知出版社（Wiley/Nature/Science/PNAS/SciDirect/ESA）\n"
            "    • 复制的不是文章页 URL 而是别的链接\n"
            "    建议：在浏览器复制文章页地址栏 URL（含 /doi/ 那种）再试。",
            file=sys.stderr,
        )
        sys.exit(2)

    # ---- 第 2 步：拿元数据 ----
    meta = get_meta_for_doi(doi, url, html=html)
    if not meta:
        print(f"  ! 拿不到 {doi} 的元数据。", file=sys.stderr)
        sys.exit(3)
    print(f"    {meta.get('first_author')} ({meta.get('year')}) "
          f"— {meta.get('journal')}")

    # ---- 第 3 步：找用户刚保存的本地图 ----
    if image_path_override:
        local = image_path_override
        if not local.exists():
            print(f"  ! 找不到指定的图: {local}", file=sys.stderr)
            sys.exit(4)
    else:
        local = pick_downloaded_image(downloads_dir)
        if not local:
            sys.exit(4)

    # ---- 第 4 步：图编号（优先级: --fig > URL > 本地文件名）----
    # 浏览器另存为时保留的原文件名常常带图编号信息（例如 ScienceDirect
    # 的 "1-s2.0-...-gr1_lrg.jpg"），即便文章页 URL 里没有也能兜底。
    fig_n = fig_override
    fig_source = "command line" if fig_n is not None else None
    if fig_n is None:
        fig_n = extract_fig_number(url)
        if fig_n is not None:
            fig_source = "URL"
    if fig_n is None:
        fig_n = extract_fig_number(local.name)
        if fig_n is not None:
            fig_source = "filename"
    if fig_n is None:
        print("  · 没识别出图编号（保存为 'figX'）。下次可加 --fig N 指定。")
    else:
        print(f"  · Figure number: {fig_n} (from {fig_source})")

    # ---- 第 5 步：组装目标路径 ----
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = local.suffix.lower()
    if ext not in IMAGE_EXTS:
        print(f"  ! 不支持的图片格式: {ext}", file=sys.stderr)
        sys.exit(5)
    base = build_filename(meta, fig_n, ext)
    img_path = out_dir / base

    # ---- 第 6 步：查重 ----
    if img_path.exists():
        if not confirm_overwrite(img_path):
            print("  · 已取消，library/ 里的文件保持不变。")
            print(f"    （刚下载的图还在 {local}，可手动处理）")
            sys.exit(0)
        # 用户同意覆盖 → 继续

    # ---- 第 7 步：复制改名 + 写 sidecar ----
    shutil.copy2(local, img_path)
    sidecar = img_path.with_suffix(img_path.suffix + ".json")
    sidecar.write_text(
        json.dumps(
            {
                "source_image_url": url,           # 输入 URL（可能是文章或图片页）
                "source_input_url": url,
                "doi": meta.get("doi"),
                "title": meta.get("title"),
                "first_author": meta.get("first_author"),
                "all_authors": meta.get("all_authors"),
                "year": meta.get("year"),
                "journal": meta.get("journal"),
                "journal_short": meta.get("journal_short"),
                "fig_number": fig_n,
                "paper_url": meta.get("url"),
                "import_method": "browser_save",   # 标记是浏览器另存为
                "original_local_path": str(local),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"\n✓ Saved: {img_path}")
    print(f"  Metadata: {sidecar.name}")

    # ---- 第 8 步：删除原图 ----
    try:
        local.unlink()
        print(f"  · 已删除原文件: {local.name}")
    except Exception as e:
        print(f"  ! 删原文件失败（可手动清理）: {e}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Save a paper figure with auto metadata. "
                    "Default workflow: copy URL to clipboard, "
                    "save image to ~/Downloads, then run gfig.",
    )
    p.add_argument(
        "url",
        nargs="?",
        default=None,
        help="文章页或图片页 URL（不填会从剪贴板读）",
    )
    p.add_argument(
        "--out",
        default="library",
        help="library 目录（默认 ./library）",
    )
    p.add_argument(
        "--downloads",
        default=None,
        help="扫描刚保存图片的目录（默认 ~/Downloads）",
    )
    p.add_argument(
        "--image",
        default=None,
        help="手动指定本地图片路径（跳过 ~/Downloads 扫描）",
    )
    p.add_argument(
        "--fig",
        type=int,
        default=None,
        help="覆盖图编号（例：--fig 3）",
    )
    args = p.parse_args()

    # URL: 命令行参数 > 剪贴板
    url = args.url
    if not url:
        url = read_clipboard()
        if not url:
            print(
                "✗ 没传 URL 也没在剪贴板里找到。\n"
                "  在浏览器复制文章页或图片页 URL，再跑 gfig。",
                file=sys.stderr,
            )
            sys.exit(1)
        if not (url.startswith("http://") or url.startswith("https://")):
            print(
                f"✗ 剪贴板里不是 URL（拿到: {url[:60]!r}...）。\n"
                f"  在浏览器复制 URL 后再试。",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"→ 从剪贴板读到: {url}")

    downloads_dir = (
        Path(args.downloads).expanduser() if args.downloads
        else Path.home() / "Downloads"
    )
    image_override = Path(args.image).expanduser() if args.image else None

    process(
        url,
        Path(args.out),
        downloads_dir=downloads_dir,
        fig_override=args.fig,
        image_path_override=image_override,
    )


if __name__ == "__main__":
    main()
