"""Story evidence and identity rules shared by snapshots and model requests."""


def has_actor_card(settings, name):
    return any(card["enabled"] and card["kind"] == "character"
               and card["title"].strip().casefold() == name.strip().casefold() for card in settings)


def plot_line(turn, role):
    """Only in-story speech and accepted prose can establish a scene."""
    kind = turn.get("input_kind", "story")
    return kind == "story" or (kind == "author" and role == "assistant")
