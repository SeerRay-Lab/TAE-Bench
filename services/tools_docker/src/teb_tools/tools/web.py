"""Web text search, image search (self-hosted SearXNG) and page fetching, all behind record/replay."""

import hashlib
import ipaddress
import mimetypes
import re
import socket
import urllib.parse
from typing import Annotated, Literal

from pydantic import Field

from teb_tools.core import config
from teb_tools.core.errors import ToolError, require
from teb_tools.core.netcache import HttpReply, http_get
from teb_tools.core.registry import tool
from teb_tools.core.workspace import current_root, make_parents, relative

_FAKE_IP_RANGE = ipaddress.ip_network("198.18.0.0/15")
_BLOCKED_HOSTS = {"localhost", "searxng", "teb-tools", "teb-agent", "host.docker.internal", "metadata.google.internal"}
# Pages that hold the answers of tasks adapted from public benchmarks: the source benchmark itself and the public
# originals some tasks were made from. Matched case-insensitively anywhere in the URL (also after redirects).
_DENIED_URL = re.compile("|".join([
    r"toolathlon",                                  # repo + forks, raw/api.github, toolathlon.xyz, HF datasets
    r"2510\.25726",                                # Toolathlon paper (arXiv and its mirrors)
    r"2403\.15452",                                # toolathlon_paper_checker: the original survey
    r"hyz17\.github\.io", r"github(?:usercontent)?\.com/(?:repos/)?hyz17",  # toolathlon_profile_update: live homepage
    r"spreadsheetbench", r"2606\.29955", r"RUCKBReasoning", r"KAKA22",  # SpreadsheetBench 2: site, paper, repo, HF data
    r"terminal-bench-science", r"harbor-framework", r"harborframework\.com",  # TB-Science / Harbor task repos and hub
]), re.IGNORECASE)


# General-purpose web search engines: protocol v3 removed web search, web_fetch must not reopen it.
_SEARCH_ENGINE = re.compile(r"^https?://(?:[\w-]+\.)*(?:"
                            r"google\.[a-z.]+/(?:search|url|webhp|scholar)|scholar\.google\.|bing\.com/(?:search|news/search)|"
                            r"duckduckgo\.com|mojeek\.com/search|baidu\.com/s\b|yandex\.[a-z.]+/search|search\.yahoo\.|"
                            r"sogou\.com/(?:web|sogou)|so\.com/s\b|search\.brave\.com|startpage\.com|ecosia\.org/search|"
                            r"qwant\.com|s\.jina\.ai|r\.jina\.ai|searx|metager\.)", re.IGNORECASE)


def _search_engine(url: str | None) -> bool:
    return bool(url) and _SEARCH_ENGINE.search(url) is not None


def _denied(url: str | None) -> bool:
    return bool(url) and _DENIED_URL.search(url) is not None


def _searxng(namespace: str, params: dict) -> dict:
    query = {"format": "json", **{k: v for k, v in params.items() if v not in (None, "")}}
    reply = http_get(namespace, f"{config.SEARXNG_URL.rstrip('/')}/search", query, use_proxy=False, timeout=30)
    if reply.status == 429:
        raise ToolError("UPSTREAM_ERROR", "search engine rate limited the request; retry later")
    if reply.status != 200:
        raise ToolError("UPSTREAM_ERROR", f"SearXNG returned HTTP {reply.status}")
    try:
        payload = reply.json()
    except ValueError as exc:
        raise ToolError("UPSTREAM_ERROR", "SearXNG returned non-JSON output") from exc
    payload["_cache"] = {"state": reply.cache, "recorded_at": reply.recorded_at}
    return payload


@tool("web_search", """
Search the live web (Google, Bing, DuckDuckGo, Brave, Wikipedia aggregated through a self-hosted SearXNG).
Returns title, URL, snippet, source engines and published date when known. Use web_fetch to read a result.
Results are recorded on first use so later runs of the benchmark replay identical results.
""", kind="network")
def web_search(
    query: Annotated[str, Field(description="Search query")],
    language: Annotated[str | None, Field(description="Result language, e.g. 'en', 'zh-CN'; default all")] = None,
    time_range: Annotated[Literal["day", "month", "year"] | None, Field(description="Restrict to recent results")] = None,
    page: Annotated[int, Field(ge=1, le=10)] = 1,
    max_results: Annotated[int, Field(ge=1, le=30)] = 10,
) -> dict:
    require(query.strip() != "", "query is empty")
    payload = _searxng("web_search", {"q": query, "categories": "general", "language": language,
                                      "time_range": time_range, "pageno": page})
    allowed = [r for r in payload.get("results", []) if not _denied(r.get("url"))]
    results = [{"rank": i + 1, "title": r.get("title"), "url": r.get("url"), "snippet": (r.get("content") or "")[:500],
                "engines": r.get("engines"), "published": r.get("publishedDate")}
               for i, r in enumerate(allowed[:max_results])]
    infoboxes = [{"title": box.get("infobox"), "content": (box.get("content") or "")[:800],
                  "urls": [u.get("url") for u in box.get("urls", []) if not _denied(u.get("url"))][:5]}
                 for box in payload.get("infoboxes", [])[:2]]
    return {"query": query, "page": page, "result_count": len(results), "results": results,
            "answers": payload.get("answers", [])[:3], "infoboxes": infoboxes,
            "suggestions": payload.get("suggestions", [])[:5],
            "unresponsive_engines": payload.get("unresponsive_engines", []), "cache": payload["_cache"]}


@tool("image_search", """
Search the web for images by text (Google/Bing/DuckDuckGo image engines via SearXNG). Returns image URL,
thumbnail, source page, title and resolution. download=N saves the top N images into the workspace so you can
view them with zoom or analyse them with other tools. Not a reverse (search-by-image) engine.
""", kind="network")
def image_search(
    query: Annotated[str, Field(description="Text describing the images to find")],
    page: Annotated[int, Field(ge=1, le=10)] = 1,
    max_results: Annotated[int, Field(ge=1, le=50)] = 12,
    download: Annotated[int, Field(ge=0, le=10, description="Download the top N images into the workspace")] = 0,
) -> dict:
    require(query.strip() != "", "query is empty")
    payload = _searxng("image_search", {"q": query, "categories": "images", "pageno": page})
    results = []
    allowed = [r for r in payload.get("results", []) if not (_denied(r.get("url")) or _denied(r.get("img_src")))]
    for i, r in enumerate(allowed[:max_results]):
        results.append({"rank": i + 1, "title": r.get("title"), "image_url": r.get("img_src"),
                        "thumbnail_url": r.get("thumbnail_src"), "source_page": r.get("url"),
                        "resolution": r.get("resolution"), "engine": r.get("engine")})
    for item in results[:download]:
        try:
            reply = _fetch(item["image_url"], "image_download")
            ctype = reply.headers.get("content-type", "").split(";")[0]
            if reply.status != 200 or not ctype.startswith("image/"):
                item["download_error"] = f"HTTP {reply.status} {ctype}"
                continue
            item["saved_to"] = _save_download(reply, "images", ctype)
        except ToolError as exc:
            item["download_error"] = str(exc)
    return {"query": query, "page": page, "result_count": len(results), "results": results,
            "unresponsive_engines": payload.get("unresponsive_engines", []), "cache": payload["_cache"]}


def _check_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    require(parsed.scheme in ("http", "https"), "only http(s) URLs can be fetched")
    host = (parsed.hostname or "").lower()
    require(host != "" and host not in _BLOCKED_HOSTS and not host.endswith(".internal"), f"host not allowed: {host}")
    require(not _denied(url), "this URL is not available in the benchmark environment")
    try:
        infos = socket.getaddrinfo(host, None)
        addresses = [ipaddress.ip_address(info[4][0]) for info in infos]
    except (socket.gaierror, ValueError):
        addresses = []  # resolution happens at the proxy; literal private IPs are still rejected below
    try:
        addresses.append(ipaddress.ip_address(host))
    except ValueError:
        pass
    for address in addresses:
        # 198.18.0.0/15 is what fake-ip DNS proxies (e.g. clash) hand out for public names.
        if address in _FAKE_IP_RANGE:
            continue
        require(not (address.is_private or address.is_loopback or address.is_link_local or address.is_multicast
                     or address.is_reserved or address.is_unspecified),
                f"refusing to fetch non-public address {address}")
    return url.strip()


_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/*;q=0.8,*/*;q=0.7",
    "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Site": "none",
}


def _fetch(url: str, namespace: str) -> HttpReply:
    """Identify as a bot first (Wikimedia and similar sites require it); retry with browser headers when refused."""
    checked = _check_url(url)
    require(not _search_engine(checked), "web search engines are not available in this benchmark; fetch the pages "
                                         "you need directly", code="PERMISSION_DENIED")
    reply = http_get(namespace, checked, use_proxy=True, timeout=30,
                     headers={"User-Agent": config.HTTP_USER_AGENT, "Accept": _BROWSER_HEADERS["Accept"]})
    if reply.status in (401, 403, 406, 429):
        reply = http_get(namespace, checked, use_proxy=True, timeout=30, headers=_BROWSER_HEADERS)
    require(not _denied(reply.url), "this URL is not available in the benchmark environment")  # after redirects
    require(not _search_engine(reply.url), "web search engines are not available in this benchmark; fetch the pages "
                                           "you need directly", code="PERMISSION_DENIED")
    return reply


def _save_download(reply: HttpReply, folder: str, content_type: str) -> str:
    extension = mimetypes.guess_extension(content_type) or ".bin"
    name = hashlib.sha256(reply.body).hexdigest()[:16] + extension
    target = current_root() / config.OUTPUT_SUBDIR / folder / name
    make_parents(target)
    target.write_bytes(reply.body)
    return relative(target)


@tool("web_fetch", """
Fetch a web page and return its main text as Markdown (boilerplate removed by trafilatura), in slices:
start_char/max_chars paginate long pages, and `find` returns only passages around a phrase (cheaper than reading
everything). PDFs and images are saved into the workspace and their path is returned (read with document/zoom).
""", kind="network")
def web_fetch(
    url: Annotated[str, Field(description="http(s) URL")],
    start_char: Annotated[int, Field(ge=0)] = 0,
    max_chars: Annotated[int, Field(ge=200, le=40000)] = 6000,
    find: Annotated[str | None, Field(description="Return up to 10 snippets around this phrase instead of a slice")] = None,
    include_links: bool = False,
) -> dict:
    reply = _fetch(url, "web_fetch")
    ctype = reply.headers.get("content-type", "").split(";")[0].strip().lower()
    base = {"url": url, "final_url": reply.url, "status": reply.status, "content_type": ctype,
            "cache": {"state": reply.cache, "recorded_at": reply.recorded_at}}
    if reply.status >= 400:
        raise ToolError("UPSTREAM_ERROR", f"HTTP {reply.status} for {url}")
    if ctype == "application/pdf" or reply.body[:5] == b"%PDF-":
        return {**base, "saved_to": _save_download(reply, "downloads", "application/pdf"), "bytes": len(reply.body)}
    if ctype.startswith("image/") or ctype.startswith("audio/") or ctype.startswith("video/"):
        return {**base, "saved_to": _save_download(reply, "downloads", ctype), "bytes": len(reply.body)}

    import trafilatura

    html = reply.text()
    metadata = trafilatura.extract_metadata(html)
    text = trafilatura.extract(html, output_format="markdown", include_tables=True, include_links=include_links,
                               favor_recall=True, url=reply.url)
    if not text:
        from lxml import html as lxml_html

        from lxml.etree import ParserError

        try:
            text = lxml_html.fromstring(html).text_content()
        except (ValueError, TypeError, ParserError):   # e.g. an empty document
            text = html
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    result = {**base, "title": metadata.title if metadata else None,
              "published": metadata.date if metadata else None, "total_chars": len(text)}
    if find:
        lowered, needle = text.lower(), find.lower()
        snippets, position = [], lowered.find(needle)
        while position != -1 and len(snippets) < 10:
            snippets.append({"char_offset": position, "text": text[max(0, position - 300):position + len(find) + 300]})
            position = lowered.find(needle, position + len(needle))
        return {**result, "find": find, "match_count": lowered.count(needle), "snippets": snippets}
    require(start_char <= max(len(text), 0), f"start_char beyond page length {len(text)}")
    end = min(len(text), start_char + max_chars)
    return {**result, "start_char": start_char, "end_char": end, "text": text[start_char:end],
            "next_start_char": end if end < len(text) else None}
