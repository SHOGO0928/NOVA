"""Offline tests for NOVA 1.8 FreeSerp JSON parsing."""
import unittest

from web_search import parse_search_json


class WebSearchParserTests(unittest.TestCase):
    def test_extracts_title_url_and_snippet(self):
        payload = {
            "ok": True,
            "results": [{
                "title": "Pythonとは",
                "url": "https://example.com/python",
                "snippet": "Pythonの説明です。",
            }],
        }
        results = parse_search_json(payload)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Pythonとは")
        self.assertEqual(results[0]["url"], "https://example.com/python")
        self.assertEqual(results[0]["snippet"], "Pythonの説明です。")

    def test_rejects_non_web_urls_and_duplicates(self):
        payload = {"ok": True, "results": [
            {"title": "Bad", "url": "javascript:alert(1)"},
            {"title": "Good", "url": "https://example.com"},
            {"title": "Duplicate", "url": "https://example.com"},
        ]}
        results = parse_search_json(payload)
        self.assertEqual([item["title"] for item in results], ["Good"])

    def test_limit_is_respected(self):
        payload = {"ok": True, "results": [
            {"title": f"Result {i}", "url": f"https://example{i}.com"}
            for i in range(4)
        ]}
        self.assertEqual(len(parse_search_json(payload, limit=2)), 2)

    def test_empty_snippet_is_allowed(self):
        payload = {"ok": True, "results": [
            {"title": "No snippet", "url": "https://example.com"}
        ]}
        self.assertEqual(parse_search_json(payload)[0]["snippet"], "")

    def test_service_error_is_reported(self):
        with self.assertRaises(RuntimeError):
            parse_search_json({"ok": False, "note": "temporary error"})


if __name__ == "__main__":
    unittest.main()
