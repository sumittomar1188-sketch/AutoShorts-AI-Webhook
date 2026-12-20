"""Safe, small Markdown subset for Telegram HTML messages and verified citations."""

import html
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urlsplit

from langchain_core.messages import ToolMessage

_MARKDOWN_LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
_RAW_URL = re.compile(r"(?:https?://|www\.)[^\s<>()]+", re.IGNORECASE)
_FENCED_CODE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__", re.DOTALL)
_ITALIC = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", re.DOTALL)
_INLINE_CODE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_SEARCH_CITATION = re.compile(r"【\s*(\d+)†[^】]*】")


@dataclass(frozen=True)
class SearchSource:
    """One Tavily result, retaining its original position for numbered citations."""

    title: str
    url: str | None


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return ""


def search_sources_from_messages(messages) -> list[SearchSource]:
    """Read ordered titles and URLs only from web_search results in this turn."""
    sources: list[SearchSource] = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name != "web_search":
            continue
        try:
            payload = json.loads(_content_text(message.content))
        except (TypeError, ValueError):
            continue
        results = payload.get("results", []) if isinstance(payload, dict) else payload
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, dict):
                sources.append(SearchSource(title="", url=None))
                continue
            title = result.get("title")
            url = result.get("url")
            sources.append(SearchSource(
                title=title.strip() if isinstance(title, str) else "",
                url=url if isinstance(url, str) and _is_http_url(url) else None,
            ))
    return sources


def source_urls_from_messages(messages) -> set[str]:
    """Read validated source URLs only from web_search tool messages in this turn."""
    return {source.url for source in search_sources_from_messages(messages) if source.url}


def _is_http_url(url: str) -> bool:
    parsed = urlsplit(html.unescape(url))
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def format_telegram_html(
    text: str,
    allowed_urls: set[str] | None = None,
    search_sources: list[SearchSource] | None = None,
) -> str:
    """Escape all content, convert a small Markdown subset, and allow only verified links."""
    allowed = allowed_urls or set()
    placeholders: dict[str, str] = {}

    def placeholder(value: str) -> str:
        key = f"AUTOSHORTSHTMLTOKEN{len(placeholders)}END"
        placeholders[key] = value
        return key

    def code_block(match: re.Match) -> str:
        return placeholder(f"<pre><code>{html.escape(match.group(1), quote=False)}</code></pre>")

    source = re.sub(r"\\([*_[\]()#+.!`\\-])", r"\1", text)
    source = _FENCED_CODE.sub(code_block, source)

    linked_source_urls: set[str] = set()

    def search_citation(match: re.Match) -> str:
        index = int(match.group(1))
        if not search_sources or index < 1 or index > len(search_sources):
            return ""
        item = search_sources[index - 1]
        url = item.url
        if not url or url not in allowed or not _is_http_url(url):
            return ""
        # Link each URL once, even if the model repeats a citation or two results
        # point at the same page. Later references remain readable as [n].
        if url in linked_source_urls:
            return f"[{index}]"
        linked_source_urls.add(url)
        label = f"[{index}] {item.title}" if item.title else f"[{index}]"
        return placeholder(
            f'<a href="{html.escape(url, quote=True)}">{html.escape(label)}</a>'
        )

    source = _SEARCH_CITATION.sub(search_citation, source)

    def markdown_link(match: re.Match) -> str:
        label, url = match.group(1), html.unescape(match.group(2))
        if url in allowed and _is_http_url(url):
            return placeholder(f'<a href="{html.escape(url, quote=True)}">{html.escape(label)}</a>')
        return label

    source = _MARKDOWN_LINK.sub(markdown_link, source)

    def raw_url(match: re.Match) -> str:
        raw_url_text = match.group(0)
        punctuation = ".,!?;:"
        url = raw_url_text.rstrip(punctuation)
        suffix = raw_url_text[len(url) :]
        if url in allowed and _is_http_url(url):
            return placeholder(f'<a href="{html.escape(url, quote=True)}">{html.escape(url)}</a>') + suffix
        return suffix

    source = _RAW_URL.sub(raw_url, source)
    escaped = html.escape(source, quote=False)
    escaped = _HEADING.sub(r"<b>\1</b>", escaped)
    escaped = _BOLD.sub(lambda m: f"<b>{m.group(1) or m.group(2)}</b>", escaped)
    escaped = _ITALIC.sub(r"<i>\1</i>", escaped)
    escaped = _INLINE_CODE.sub(r"<code>\1</code>", escaped)
    for key, value in placeholders.items():
        escaped = escaped.replace(key, value)
    return escaped


class _SafeHTMLChunker(HTMLParser):
    """Split generated HTML while balancing tags and preserving Telegram's length bound."""

    def __init__(self, limit: int) -> None:
        super().__init__(convert_charrefs=True)
        self.limit = limit
        self.stack: list[tuple[str, str]] = []
        self.current: list[str] = []
        self.current_length = 0
        self.chunks: list[str] = []

    def _closing_length(self) -> int:
        return sum(len(f"</{tag}>") for tag, _ in self.stack)

    def _flush(self) -> None:
        if not self.current:
            return
        current = "".join(self.current)
        current += "".join(f"</{tag}>" for tag, _ in reversed(self.stack))
        self.chunks.append(current)
        self.current = [start for _, start in self.stack]
        self.current_length = sum(map(len, self.current))

    def handle_starttag(self, tag: str, attrs) -> None:
        raw = self.get_starttag_text() or f"<{tag}>"
        if self.current_length + len(raw) + self._closing_length() > self.limit:
            self._flush()
        self.current.append(raw)
        self.current_length += len(raw)
        if tag not in {"br", "hr", "img"}:
            self.stack.append((tag, raw))

    def handle_endtag(self, tag: str) -> None:
        close = f"</{tag}>"
        if self.current_length + len(close) + self._closing_length() > self.limit:
            self._flush()
        self.current.append(close)
        self.current_length += len(close)
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index]
                break

    def handle_data(self, data: str) -> None:
        remaining = data
        while remaining:
            available = self.limit - self.current_length - self._closing_length()
            if available < 8:
                self._flush()
                available = self.limit - self.current_length - self._closing_length()
            part = ""
            used = 0
            for char in remaining:
                encoded = html.escape(char, quote=False)
                if used + len(encoded) > available:
                    break
                part += char
                used += len(encoded)
            if not part:
                self._flush()
                continue
            encoded = html.escape(part, quote=False)
            self.current.append(encoded)
            self.current_length += len(encoded)
            remaining = remaining[len(part) :]

    def finish(self) -> list[str]:
        self.close()
        if self.current:
            self.chunks.append("".join(self.current) + "".join(f"</{tag}>" for tag, _ in reversed(self.stack)))
        return [chunk for chunk in self.chunks if chunk]


def format_telegram_chunks(
    text: str,
    allowed_urls: set[str] | None = None,
    limit: int = 3900,
    search_sources: list[SearchSource] | None = None,
) -> list[str]:
    formatted = format_telegram_html(text, allowed_urls, search_sources)
    chunker = _SafeHTMLChunker(limit)
    chunker.feed(formatted)
    return chunker.finish() or [""]
