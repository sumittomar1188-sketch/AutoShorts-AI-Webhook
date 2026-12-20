import json
from html.parser import HTMLParser

from langchain_core.messages import ToolMessage

from telegram_ai_agent.agents.prompts import SYSTEM_PROMPT
from telegram_ai_agent.agents.search_policy import tool_choice_for_user_text
from telegram_ai_agent.bot.formatting import (
    format_telegram_chunks,
    format_telegram_html,
    search_sources_from_messages,
    source_urls_from_messages,
)


def test_system_prompt_sets_autoshorts_identity_and_factual_limits():
    assert "You are AutoShorts AI" in SYSTEM_PROMPT
    assert "Never claim to be ChatGPT, GPT-4, created by OpenAI" in SYSTEM_PROMPT
    assert "Do not invent historical, scientific, political" in SYSTEM_PROMPT
    assert "obey that instruction" in SYSTEM_PROMPT
    assert "Do not claim to remember information that is absent" in SYSTEM_PROMPT


def test_search_policy_forces_search_for_facts_but_honors_no_search():
    for question in (
        "What is Kathak dance?",
        "What was India's 28th Constitutional Amendment?",
        "Does Mercury have polar ice?",
        "Who won the latest Indian election?",
    ):
        assert tool_choice_for_user_text(question) == "required"
    assert tool_choice_for_user_text("Hi, how are you?") == "none"
    assert tool_choice_for_user_text("or batao kya hal chal") == "none"
    assert tool_choice_for_user_text("aur batao kya haal chaal") == "none"
    assert tool_choice_for_user_text("Aptitude: a train travels 60 km in 2 hours. Find its speed.") == "none"
    assert tool_choice_for_user_text("What is Kathak dance? Do not search the web.") == "none"
    assert tool_choice_for_user_text("Mercury ke polar ice ke baare mein batao, search mat karo") == "none"


def test_only_urls_returned_by_tavily_are_used_as_sources():
    known_url = "https://official.example/source"
    messages = [ToolMessage(
        content=json.dumps({"results": [{"title": "Official", "url": known_url, "content": "Verified text"}]}),
        tool_call_id="call-1",
        name="web_search",
    )]
    urls = source_urls_from_messages(messages)
    chunks = format_telegram_chunks(
        "## Sources\n\n**Bold** [verified](https://official.example/source) "
        "[fabricated](https://made-up.example/fake) <script>alert(1)</script>",
        urls,
    )
    formatted = "".join(chunks)
    assert "<b>Sources</b>" in formatted
    assert "<b>Bold</b>" in formatted
    assert '<a href="https://official.example/source">verified</a>' in formatted
    assert "made-up.example" not in formatted
    assert "&lt;script&gt;" in formatted


def _search_tool_message(results):
    return ToolMessage(
        content=json.dumps({"results": results}),
        tool_call_id="search-call",
        name="web_search",
    )


def test_valid_search_citation_renders_with_tavily_title_and_url():
    messages = [_search_tool_message([
        {"title": "Official & Verified", "url": "https://official.example/source"},
    ])]
    sources = search_sources_from_messages(messages)
    output = "".join(format_telegram_chunks(
        "Verified fact 【1†model supplied title】.",
        source_urls_from_messages(messages),
        search_sources=sources,
    ))
    assert '<a href="https://official.example/source">[1] Official &amp; Verified</a>' in output
    assert "model supplied title" not in output


def test_citation_without_source_url_is_removed():
    messages = [_search_tool_message([{"title": "No URL supplied"}])]
    sources = search_sources_from_messages(messages)
    output = "".join(format_telegram_chunks(
        "Fact 【1†No URL supplied】 remains. 【2†unknown】",
        source_urls_from_messages(messages),
        search_sources=sources,
    ))
    assert output == "Fact  remains. "
    assert "【" not in output


def test_duplicate_citations_create_only_one_source_link():
    messages = [_search_tool_message([
        {"title": "Source", "url": "https://source.example/article"},
    ])]
    sources = search_sources_from_messages(messages)
    output = "".join(format_telegram_chunks(
        "First 【1†Source】 then 【1†Source】.",
        source_urls_from_messages(messages),
        search_sources=sources,
    ))
    assert output.count('<a href="https://source.example/article">') == 1
    assert output.endswith(" then [1].")


def test_response_without_citations_is_unchanged():
    response = "Hello, **there**."
    assert format_telegram_html(response) == "Hello, <b>there</b>."


def test_multiple_search_citations_use_matching_result_positions():
    messages = [_search_tool_message([
        {"title": "First result", "url": "https://source.example/one"},
        {"title": "Second result", "url": "https://source.example/two"},
    ])]
    sources = search_sources_from_messages(messages)
    output = "".join(format_telegram_chunks(
        "One 【1†first】; two 【2†second】.",
        source_urls_from_messages(messages),
        search_sources=sources,
    ))
    assert '<a href="https://source.example/one">[1] First result</a>' in output
    assert '<a href="https://source.example/two">[2] Second result</a>' in output


def test_markdown_bold_escaped_markers_and_raw_urls_are_safe():
    chunks = format_telegram_chunks(r"\*\*escaped bold\*\* https://invented.example/link")
    rendered = "".join(chunks)
    assert "<b>escaped bold</b>" in rendered
    assert "invented.example" not in rendered


def test_long_formatted_reply_splits_into_balanced_telegram_html():
    chunks = format_telegram_chunks("**" + "word " * 1300 + "**", limit=1000)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)

    class BalanceChecker(HTMLParser):
        def __init__(self):
            super().__init__()
            self.open_tags = []

        def handle_starttag(self, tag, attrs):
            self.open_tags.append(tag)

        def handle_endtag(self, tag):
            assert self.open_tags.pop() == tag

    for chunk in chunks:
        parser = BalanceChecker()
        parser.feed(chunk)
        assert not parser.open_tags
