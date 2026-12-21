"""Recognize explicit habits and check proposed changes against approved wording."""

import re

_HABIT_CHOICE = r"(?P<modifier>不|只)?(?P<action>喝|吃|用|买|选)(?P<subject>\w{1,20})"
_EXPLICIT_HABIT = re.compile(
    rf"(?:(?:请)?记住[，,：:\s]*)?(?P<claim>我(?P<frequency>平时|通常|一向){_HABIT_CHOICE})[。.!！]?"
)
# Do not reinterpret the subject 用户 as the verb 用 followed by 户….
_SAVED_HABIT = re.compile(rf"(?:我|用户|(?!用户))(?:现在|平时|通常|一向)?{_HABIT_CHOICE}[。.!！]?")


class HabitReplacementRequired(ValueError):
    def __init__(self, replace_ids):
        super().__init__("请先确认要替换的习惯")
        self.replace_ids = replace_ids


def explicit_habit(message, session):
    text = message.strip()
    name = session.get("character", {}).get("settings", {}).get("name")
    if name:
        text = re.sub(rf"^{re.escape(name)}[，,]\s*(?=(?:请)?记住)", "", text, count=1)
    habit = _EXPLICIT_HABIT.fullmatch(text)
    if habit and not habit["subject"].endswith(("吗", "呢", "吧", "么")):
        return habit


def habit_keys(habit):
    action, subject = habit["action"], habit["subject"]
    # The writer can identify either the object or the whole verb phrase.
    # Polarity belongs to the claim, never to the identity of the habit.
    return {f"fact_{subject}", f"fact_{action}{subject}", f"fact_habit_{action}_{subject}",
            f"fact_{habit['modifier'] or ''}{action}{subject}"}


def _overlaps(habit, item, *, conflicts_only=False):
    saved = _SAVED_HABIT.fullmatch(item["content"].strip())
    if not saved or saved["action"] != habit["action"]:
        return False
    modifiers = (habit["modifier"], saved["modifier"])
    if saved["subject"] == habit["subject"]:
        return not conflicts_only or modifiers.count("不") == 1
    return "只" in modifiers and "不" not in modifiers


def needs_habit_review(habit, memories):
    aliases = habit_keys(habit)
    action = habit["action"]
    aliases.update(f"fact_{prefix}{action}{habit['subject']}" for prefix in ("不", "只"))
    for item in memories:
        if item.get("status") == "pending" and (item.get("qualifiers") or {}).get("time"):
            continue
        key = item.get("memory_key") or ""
        # Corrections and shared copies can retain the original extraction key.
        # Check the approved text without changing its evidence or persisted identity.
        if item.get("origin") in {"user", "shared"} and item.get("status") == "confirmed" and _overlaps(habit, item):
            return True
        if key in aliases:
            return True
        if not key.startswith(f"fact_habit_{action}_"):
            continue
        # Two different positive choices can conflict if either is exclusive.
        exclusive = habit["modifier"] == "只" or f"只{action}" in item["content"]
        if exclusive and habit["modifier"] != "不" and f"不{action}" not in item["content"]:
            return True
    return False


def shared_memory_needs_review(memory, selected):
    """Manual records lack extraction keys. Compare the approved wording too."""
    key = memory.get("memory_key")
    text = memory["content"].strip()
    habit = _SAVED_HABIT.fullmatch(text)
    return any(
        (key and key == item.get("memory_key"))
        or (not key and text == item["content"].strip())
        or (habit and _overlaps(habit, item))
        for item in selected
    )


def habit_replacements(proposal, memories, *, manual=False):
    """Manual writes require confirmation only for incompatible habits."""
    if not manual:
        if proposal.get("status") != "pending":
            return None
        if proposal.get("origin") != "shared" and not (proposal.get("memory_key") or "").startswith("fact_habit_"):
            return None
    habit = _SAVED_HABIT.fullmatch(proposal["content"].strip())
    if not habit:
        return None
    return [
        item["id"] for item in memories
        if item.get("id") and item["id"] != proposal.get("id") and item.get("status") == "confirmed"
        and _overlaps(habit, item, conflicts_only=manual)
    ]
