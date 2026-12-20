"""Conservative output-language checks for generated story prose."""

from dataclasses import dataclass
import re


_DEV_WORD = re.compile(r"[\u0900-\u097f]+")
_LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
_HINDI_ROMAN = {
    "aap", "apna", "apni", "aur", "bahut", "bhi", "chahiye", "dost", "ek", "hai",
    "hain", "hamara", "hum", "kahani", "katha", "ka", "ke", "ki", "ko", "koi",
    "kyun", "lekin", "mein", "mera", "mere", "meri", "nahi", "nahin", "par",
    "pyaar", "pyar", "se", "tha", "thi", "the", "tum", "unka", "uski", "wala",
    "wali", "ya",
}
_ENGLISH_FUNCTION_WORDS = {
    "a", "an", "and", "are", "as", "at", "but", "by", "for", "from", "he", "her",
    "his", "i", "in", "is", "it", "its", "of", "on", "or", "our", "she", "that",
    "the", "their", "them", "they", "this", "to", "was", "we", "were", "with", "you",
}
_COMMON_BORROWINGS = {
    "app", "bus", "chocolate", "coffee", "college", "computer", "doctor", "internet",
    "mobile", "online", "phone", "pizza", "police", "school", "station", "train",
    "ticket", "video", "whatsapp",
}


@dataclass(frozen=True)
class LanguageValidation:
    valid: bool
    reason: str
    devanagari_words: int
    latin_words: int
    roman_hindi_words: int


def validate_story_language(
    text: str, language: str, *, min_prose_words: int = 8, style: str = "standard"
) -> LanguageValidation:
    """Allow names, numbers and occasional borrowed/dialogue words; reject wrong-script prose."""
    if min_prose_words < 1:
        raise ValueError("Minimum prose word count must be positive")
    dev_words = _DEV_WORD.findall(text)
    latin_matches = list(_LATIN_WORD.finditer(text))
    latin_words = [match.group(0) for match in latin_matches]
    roman_hindi = [word for word in latin_words if word.casefold() in _HINDI_ROMAN]
    if language == "hi":
        # Names and established borrowed terms are permitted but do not count as Hindi prose.
        prose_latin = [
            word for word in latin_words
            if word.casefold() not in _ENGLISH_FUNCTION_WORDS
            and word.casefold() not in _COMMON_BORROWINGS
            and not (word[:1].isupper() and word.casefold() not in _HINDI_ROMAN)
        ]
        total_prose_words = len(dev_words) + len(prose_latin)
        devanagari_ratio = len(dev_words) / total_prose_words if total_prose_words else 0.0
        roman_ratio = len(roman_hindi) / max(1, len(latin_words))
        if style == "hinglish":
            # Keep Devanagari as the main prose while allowing natural Romanized
            # Hindi and English expressions in a Hinglish story.
            valid = len(dev_words) >= min_prose_words and devanagari_ratio >= 0.55
        else:
            valid = len(dev_words) >= min_prose_words and devanagari_ratio >= 0.65 and roman_ratio <= 0.20
        reason = "Hindi Devanagari prose required" if not valid else "ok"
    else:
        total = len(dev_words) + len(latin_words)
        english_ratio = len(latin_words) / total if total else 0.0
        hindi_ratio = len(dev_words) / total if total else 0.0
        non_function_latin = [
            word for word in latin_words if word.casefold() not in _ENGLISH_FUNCTION_WORDS
        ]
        roman_ratio = sum(word.casefold() in _HINDI_ROMAN for word in non_function_latin) / max(
            1, len(non_function_latin)
        )
        valid = len(latin_words) >= min_prose_words and english_ratio >= 0.75 and hindi_ratio <= 0.15 and roman_ratio <= 0.20
        reason = "English prose required" if not valid else "ok"
    return LanguageValidation(valid, reason, len(dev_words), len(latin_words), len(roman_hindi))
