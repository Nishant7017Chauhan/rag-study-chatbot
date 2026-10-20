import time
import requests
import xml.etree.ElementTree as ET

NEWS_URL = "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"
_CACHE_TTL_SECONDS = 300
_context_cache = {"value": None, "expires_at": 0.0}


def get_live_context(max_headlines=10, use_cache=True):
    now = time.time()
    if use_cache and _context_cache["value"] is not None and now < _context_cache["expires_at"]:
        return _context_cache["value"]

    try:
        res = requests.get(NEWS_URL, timeout=2)
        res.raise_for_status()
    except Exception as exc:
        context = f"Live data unavailable: {exc}"
    else:
        headlines = []
        try:
            root = ET.fromstring(res.text)
            for item in root.findall("./channel/item"):
                title = (item.findtext("title") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                link = (item.findtext("link") or "").strip()

                if title:
                    line = f"{title}"
                    if pub_date:
                        line += f" (Published: {pub_date})"
                    if link:
                        line += f"\n  Source: {link}"
                    headlines.append(line)

                if len(headlines) >= max_headlines:
                    break
        except ET.ParseError as exc:
            context = f"Live data parse error: {exc}"
        else:
            if not headlines:
                context = "No live headlines could be extracted."
            else:
                context = "Latest Google News headlines:\n- " + "\n- ".join(headlines)

    if use_cache:
        _context_cache["value"] = context
        _context_cache["expires_at"] = now + _CACHE_TTL_SECONDS

    return context


if __name__ == "__main__":
    context = get_live_context()
    print(context)