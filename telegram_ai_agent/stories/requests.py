"""Small deterministic parser for direct and interactive Story Studio requests."""

from dataclasses import dataclass
import re


GENRES = {
    "horror": ("horror", "scary", "भूत", "डराव", "खौफ"),
    "romance": ("romance", "romantic", "love story", "प्रेम", "रोमांटिक", "इश्क"),
    "sci-fi": ("sci-fi", "science fiction", "sci fi", "विज्ञान-कथा", "विज्ञान कथा"),
    "mystery": ("mystery", "detective", "रहस्य", "जासूसी"),
    "comedy": ("comedy", "funny", "हास्य", "मज़ेदार", "मजेदार"),
    "motivational": ("motivational", "inspiring", "प्रेरणादायक", "प्रेरक"),
    "thriller": ("thriller", "suspense", "थ्रिलर", "रोमांचक"),
    "adventure": ("adventure", "साहसिक", "रोमांच"),
}

_HINDI_LATIN = {
    "aap", "apna", "apni", "apne", "aur", "bahut", "bache", "bachcha", "bachchon",
    "bandar", "batao", "bhai", "bhi", "chahiye", "dard", "darawani", "dost", "ek",
    "ghar", "gaon", "hai", "hain", "hamara", "hum", "iska", "jahan", "kahani",
    "katha", "ka", "kar", "ke", "ki", "ko", "koi", "kyun", "ladka", "ladki",
    "lekin", "likho", "mein", "mera", "mere", "meri", "nahi", "nahin", "par",
    "pyaar", "pyar", "raja", "rani", "sath", "se", "tum", "unka", "uski", "wala",
    "wali", "wo", "ya", "tha", "thi", "zindagi",
}
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
MIN_STORY_DURATION_SECONDS = 1
MAX_STORY_DURATION_SECONDS = 150
DEFAULT_STORY_DURATION_SECONDS = 150
_DURATION = re.compile(
    r"\b(?P<amount>\d+(?:\.\d+)?|one|a|an)\s*"
    r"(?P<unit>seconds?|secs?|s|minutes?|mins?|m)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class StoryRequest:
    original_text: str
    topic: str
    genre: str
    language: str
    language_style: str = "standard"
    tone: str | None = None
    additional_instructions: str | None = None
    requested_duration_seconds: int | None = None


def parse_requested_duration(text: str) -> int | None:
    """Return an explicitly requested duration in seconds, when present."""
    match = _DURATION.search(text)
    if match is None:
        return None
    amount_text = match.group("amount").lower()
    amount = {"one": 1, "a": 1, "an": 1}.get(amount_text)
    if amount is None:
        amount = float(amount_text)
    unit = match.group("unit").lower()
    multiplier = 60 if unit.startswith("m") else 1
    seconds = round(amount * multiplier)
    return seconds


def detect_language_style(text: str) -> str:
    """Return the selected output style, honoring explicit language instructions first."""
    lowered = text.lower()
    explicit_language = re.compile(
        r"\b(?:in|mein|as)\s+(english|hindi|hinglish)\b"
        r"|\b(english|hindi|hinglish)\s+mein\b"
        r"|\blanguage\s*[:=]\s*(english|hindi|hinglish)\b"
        r"|\b(english|hindi|hinglish)\s+(?:language|story)\b"
    )
    instructions = [
        (match.start(), next(value for value in match.groups() if value is not None))
        for match in explicit_language.finditer(lowered)
    ]
    if instructions:
        _, selected = max(instructions, key=lambda item: item[0])
        return selected
    if re.search(r"\bdevanagari\b", lowered):
        return "hindi"
    if _DEVANAGARI.search(text):
        return "hindi"
    tokens = re.findall(r"[a-z]+", lowered)
    hindi_hits = sum(token in _HINDI_LATIN for token in tokens)
    hindi_morphology = sum(
        len(token) >= 5
        and token.endswith(("raha", "rahi", "rahe", "gaya", "gayi", "gaye", "unga", "ungi", "enge", "oge"))
        for token in tokens
    )
    if hindi_hits + hindi_morphology >= 2 or any(
        token in {"ek", "hai", "hain", "kahani", "katha", "likho", "batao", "bandar", "mera", "meri", "mein"}
        for token in tokens
    ):
        hindi_words = hindi_hits + hindi_morphology
        non_hindi_words = [
            token for token in tokens
            if token not in _HINDI_LATIN
            and not token.endswith(("raha", "rahi", "rahe", "gaya", "gayi", "gaye", "unga", "ungi", "enge", "oge"))
            and token not in {"write", "respond", "story", "kahani", "language", "please", "about", "the", "a", "an"}
        ]
        return "hinglish" if non_hindi_words and hindi_words else "hindi"
    return "english"


def detect_language(text: str) -> str:
    """Detect Hindi or English output language; Hinglish stories are Hindi in Devanagari."""
    return "en" if detect_language_style(text) == "english" else "hi"


def detect_genre(text: str) -> str | None:
    lowered = text.lower()
    for genre, terms in GENRES.items():
        if any(term.lower() in lowered for term in terms):
            return genre
    return None


def _topic_from_request(text: str) -> str:
    topic = re.sub(r"^\s*/story(?:@\w+)?\s*", "", text, flags=re.IGNORECASE).strip()
    topic = _DURATION.sub(" ", topic)
    topic = re.sub(
        r"\b(?:write|tell me|create|make|a|an|the|story|kahani|katha|likho|please|on|about)\b",
        " ",
        topic,
        flags=re.IGNORECASE,
    )
    for terms in GENRES.values():
        for term in terms:
            topic = re.sub(re.escape(term), " ", topic, flags=re.IGNORECASE)
    topic = re.sub(r"\s+", " ", topic).strip(" ,.-:;")
    return topic


def parse_story_request(text: str, *, forced_genre: str | None = None) -> StoryRequest:
    original = re.sub(r"^\s*/story(?:@\w+)?\s*", "", text, flags=re.IGNORECASE).strip()
    genre = forced_genre or detect_genre(original) or "custom"
    tone_match = re.search(r"\b(dark|emotional|lighthearted|funny|serious|wholesome)\b", original, re.I)
    topic = _topic_from_request(text) or original
    return StoryRequest(
        original_text=original,
        topic=topic,
        genre=genre,
        language=detect_language(original),
        language_style=detect_language_style(original),
        tone=tone_match.group(1) if tone_match else None,
        requested_duration_seconds=parse_requested_duration(original),
    )
