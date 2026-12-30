"""Offline tests for NOVA 1.8 web-search parsing."""
import unittest

from web_search import parse_search_html


class WebSearchParserTests(unittest.TestCase):
    def test_extracts_title_snippet_and_redirect_url(self):
        html = """
        <div class="result">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage">
            Example Page
          </a>
          <a class="result__snippet">A short <b>description</b>.</a>
        </div>
        """
        results = parse_search_html(html)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Example Page")
        self.assertEqual(results[0]["url"], "https://example.com/page")
        self.assertIn("A short description.", results[0]["snippet"])

    def test_rejects_non_web_urls_and_duplicates(self):
        html = """
        <a class="result__a" href="javascript:alert(1)">Bad</a>
        <a class="result__a" href="https://example.com">Good</a>
        <a class="result__a" href="https://example.com">Duplicate</a>
        """
        results = parse_search_html(html)
        self.assertEqual([item["title"] for item in results], ["Good"])

    def test_limit_is_respected(self):
        html = "".join(
            f'<a class="result__a" href="https://example{i}.com">Result {i}</a>'
            for i in range(4)
        )
        self.assertEqual(len(parse_search_html(html, limit=2)), 2)


if __name__ == "__main__":
    unittest.main()
