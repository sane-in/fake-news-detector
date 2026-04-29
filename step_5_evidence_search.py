import requests
from bs4 import BeautifulSoup
from urllib.parse import quote_plus, urlparse, parse_qs, unquote

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}

def clean_duckduckgo_url(href):
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    if "duckduckgo.com/l/?" in href:
        parsed = urlparse(href)
        q = parse_qs(parsed.query)
        if "uddg" in q:
            return unquote(q["uddg"][0])
    return href

def search_web_evidence(query, max_results=5):
    search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    try:
        response = requests.get(search_url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except Exception as e:
        return [{"title": "Search failed", "url": "", "snippet": str(e)}]

    soup = BeautifulSoup(response.text, "html.parser")
    results = []

    for item in soup.select(".result"):
        title_tag = item.select_one(".result__title a")
        snippet_tag = item.select_one(".result__snippet")

        if not title_tag:
            continue

        title = title_tag.get_text(" ", strip=True)
        url = clean_duckduckgo_url(title_tag.get("href", ""))
        snippet = snippet_tag.get_text(" ", strip=True) if snippet_tag else ""

        results.append({
            "title": title,
            "url": url,
            "snippet": snippet
        })

        if len(results) >= max_results:
            break

    if not results:
        return [{"title": "No results found", "url": "", "snippet": "Try a different search query."}]

    return results


if __name__ == "__main__":
    claim = input("Enter a claim: ")
    evidence = search_web_evidence(f"{claim} fact check")

    for i, item in enumerate(evidence, 1):
        print(f"\n{i}. {item['title']}")
        print(item["url"])
        print(item["snippet"])