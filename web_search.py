"""Small standard-library web search adapter for NOVA 1.8.

Uses DuckDuckGo's HTML results page. Search results are untrusted external
content; this module only displays titles, snippets, and source URLs.
"""
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from urllib.request import Request, urlopen


SEARCH_URL = "https://html.duckduckgo.com/html/?q={query}"
USER_AGENT = "NOVA-WebSearch/1.8 (+educational personal project)"


class _ResultParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._active = None
        self._capture = None
        self._buffer = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set(attrs.get("class", "").split())
        if tag == "a" and "result__a" in classes:
            self._finish_result()
            self._active = {"title": "", "url": attrs.get("href", ""), "snippet": ""}
            self._capture = "title"
            self._buffer = []
        elif self._active is not None and tag in ("a", "div", "td") and (
            "result__snippet" in classes
        ):
            self._capture = "snippet"
            self._buffer = []

    def handle_data(self, data):
        if self._active is not None and self._capture:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if self._active is None:
            return
        if tag == "a" and self._capture == "title":
            self._active["title"] = " ".join("".join(self._buffer).split())
            self._capture = None
            self._buffer = []
        elif self._capture == "snippet" and tag in ("a", "div", "td"):
            self._active["snippet"] = " ".join("".join(self._buffer).split())
            self._capture = None
            self._buffer = []
            self.results.append(self._active)
            self._active = None

    def _finish_result(self):
        if self._active and self._active.get("title"):
            self.results.append(self._active)
        self._active = None
        self._capture = None
        self._buffer = []

    def close(self):
        super().close()
        self._finish_result()


def _canonical_url(raw_url):
    raw_url = unquote(raw_url or "").strip()
    if raw_url.startswith("//"):
        raw_url = "https:" + raw_url
    parsed = urlparse(raw_url)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path == "/l/":
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        raw_url = unquote(target)
        parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return raw_url


def parse_search_html(document, limit=5):
    parser = _ResultParser()
    parser.feed(document)
    parser.close()
    clean = []
    seen = set()
    for item in parser.results:
        url = _canonical_url(item.get("url", ""))
        title = item.get("title", "").strip()
        if not title or not url or url in seen:
            continue
        seen.add(url)
        clean.append({
            "title": title,
            "url": url,
            "snippet": item.get("snippet", "").strip(),
        })
        if len(clean) >= limit:
            break
    return clean


def search_web(query, limit=5, timeout=15):
    """Return parsed search results or raise a clear network/HTTP error."""
    query = query.strip()
    if not query:
        raise ValueError("検索キーワードを入力してください。")
    if not 1 <= limit <= 10:
        raise ValueError("検索件数は1〜10件にしてください。")
    url = SEARCH_URL.format(query=quote_plus(query))
    request = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            document = response.read(2_000_000).decode(charset, errors="replace")
    except HTTPError as error:
        raise RuntimeError(f"検索サービスがHTTP {error.code}を返しました。") from error
    except (URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"検索に接続できませんでした: {error}") from error

    results = parse_search_html(document, limit=limit)
    if not results:
        raise RuntimeError("検索結果を取得できませんでした。時間をおいて再試行してください。")
    return results
