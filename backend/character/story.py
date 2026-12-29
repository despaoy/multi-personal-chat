"""Story evidence and identity rules shared by snapshots and model requests."""

from unicodedata import normalize


def name_key(text):
    """Ignore pasted zero-width spaces and BOMs only in identity comparisons."""
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return normalize("NFC", text.strip().casefold())


def has_actor_card(settings, name):
    key = name_key(name)
    return bool(key) and any(
        card["enabled"] and card["kind"] == "character" and name_key(card["title"]) == key
        for card in settings
    )


def plot_line(turn, role):
    """Only in-story speech and accepted prose can establish a scene."""
    kind = turn.get("input_kind", "story")
    return kind == "story" or (kind == "author" and role == "assistant")
