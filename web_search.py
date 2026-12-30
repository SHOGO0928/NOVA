"""API-key-free FreeSerp web-search adapter for NOVA 1.8.

Search results are untrusted external content; this module only displays
titles, snippets, and source URLs.
"""
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


SEARCH_URL = "https://freeserp.ai/api.php"
USER_AGENT = "NOVA-WebSearch/1.8 (+educational personal project)"


def _canonical_url(raw_url):
    raw_url = (raw_url or "").strip()
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return raw_url


def parse_search_json(payload, limit=5):
    """Normalize FreeSerp JSON into NOVA's title/url/snippet result shape."""
    if not isinstance(payload, dict):
        raise ValueError("検索サービスから不正なJSONデータが返されました。")
    if payload.get("ok") is False:
        note = payload.get("note") or payload.get("message") or "検索サービスが検索を完了できませんでした。"
        raise RuntimeError(str(note))
    raw_results = payload.get("results", [])
    if not isinstance(raw_results, list):
        raise ValueError("検索結果の形式が正しくありません。")

    clean = []
    seen = set()
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        url = _canonical_url(item.get("url"))
        snippet = str(item.get("snippet") or "").strip()
        if not title or not url or url in seen:
            continue
        seen.add(url)
        clean.append({"title": title, "url": url, "snippet": snippet})
        if len(clean) >= limit:
            break
    return clean


def search_web(query, limit=5, timeout=20):
    """Return normalized FreeSerp results or raise a clear error."""
    query = query.strip()
    if not query:
        raise ValueError("検索キーワードを入力してください。")
    if not 1 <= limit <= 10:
        raise ValueError("検索件数は1〜10件にしてください。")

    params = urlencode({
        "index": "web",
        "q": query,
        "lang": "ja",
        "size": limit,
    })
    request = Request(
        f"{SEARCH_URL}?{params}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read(2_000_000).decode("utf-8"))
    except HTTPError as error:
        raise RuntimeError(f"検索サービスがHTTP {error.code}を返しました。") from error
    except (URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"検索に接続できませんでした: {error}") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("検索サービスから正しいJSONを取得できませんでした。") from error

    results = parse_search_json(payload, limit=limit)
    if not results:
        raise RuntimeError("検索結果が見つかりませんでした。別のキーワードで試してください。")
    return results
