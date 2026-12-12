"""Session-local adapter for the existing semantic memory writer and validators."""

import asyncio
import copy
import logging
import re
import uuid

from character.memory_extractor import extract_memories, memory_write_allowed
from character.memory_llm import (
    MemoryLlmConfig,
    MemoryScopeAuthorization,
    OpenAICompatibleMemoryCompletion,
    build_memory_llm_messages,
    parse_llm_proposals,
)
from repositories.character_chat import timestamp
from services.character_chat_policy import ModelHistoryScope, is_local_only, local_endpoint_allowed

logger = logging.getLogger(__name__)

_SESSION_INSTRUCTIONS = (
    "\n本次只收到用户发言，没有角色的答复。向角色征求同意的邀请、提议及其中的分工尚未成立，"
    "保留在对话里，不提取为长期记忆。与邀请无关的本人明确陈述仍单独判断。"
    '只有邀请时返回 {"memories":[]}。用户明确陈述已达成的约定或自己的计划时，'
    "value 只取原文中一段连续的短语，不拼接时间、地点和行动。"
)

_HABIT_CHOICE = r"(?P<modifier>不|只)?(?P<action>喝|吃|用|买|选)(?P<subject>\w{1,20})"
_EXPLICIT_HABIT = re.compile(
    rf"(?:(?:请)?记住[，,：:\s]*)?(?P<claim>我(?P<frequency>平时|通常|一向){_HABIT_CHOICE})[。.!！]?"
)
_SAVED_HABIT = re.compile(rf"(?:我|用户)?(?:现在|平时|通常|一向)?{_HABIT_CHOICE}[。.!！]?")


def _explicit_habit(message, session):
    text = message.strip()
    name = session.get("character", {}).get("settings", {}).get("name")
    if name:
        text = re.sub(rf"^{re.escape(name)}[，,]\s*(?=(?:请)?记住)", "", text, count=1)
    habit = _EXPLICIT_HABIT.fullmatch(text)
    if habit and not habit["subject"].endswith(("吗", "呢", "吧", "么")):
        return habit


def _habit_keys(habit):
    action, subject = habit["action"], habit["subject"]
    # The writer can identify either the object or the whole verb phrase.
    # Polarity belongs to the claim, never to the identity of the habit.
    return {f"fact_{subject}", f"fact_{action}{subject}", f"fact_habit_{action}_{subject}",
            f"fact_{habit['modifier'] or ''}{action}{subject}"}


def _needs_habit_review(habit, memories):
    aliases = _habit_keys(habit)
    action = habit["action"]
    aliases.update(f"fact_{prefix}{action}{habit['subject']}" for prefix in ("不", "只"))
    for item in memories:
        if item.get("status") == "pending" and (item.get("qualifiers") or {}).get("time"):
            continue
        key = item.get("memory_key") or ""
        # Corrections and shared copies can retain the original extraction key.
        # Check the approved text without changing its evidence or persisted identity.
        if item.get("origin") in {"user", "shared"} and item.get("status") == "confirmed":
            saved = _SAVED_HABIT.fullmatch(item["content"].strip())
            if saved and saved["action"] == action:
                modifiers = (habit["modifier"], saved["modifier"])
                if saved["subject"] == habit["subject"] or ("只" in modifiers and "不" not in modifiers):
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


def _write_blocker(config, session, message):
    if not config.enabled:
        return "disabled"
    if not memory_write_allowed(message):
        return "skipped"
    if is_local_only(session) and not local_endpoint_allowed(config.base_url):
        return "local_only"
    return None


def memory_write_enabled(session, message):
    try:
        config = MemoryLlmConfig.from_env()
    except ValueError:
        return False
    return _write_blocker(config, session, message) is None


async def enrich_state(message, session, request_id, *, database=None, config=None, completion=None):
    state = copy.deepcopy(session["state"])
    try:
        config = config or MemoryLlmConfig.from_env()
    except ValueError:
        state["memory_processing"] = "failed"
        logger.warning("Character chat memory configuration is invalid")
        return state
    blocker = _write_blocker(config, session, message)
    if blocker:
        state["memory_processing"] = "disabled" if blocker == "disabled" else "skipped"
        if blocker == "local_only":
            state["memory_policy_reason"] = blocker
        return state
    writer = completion or OpenAICompatibleMemoryCompletion(config, local_only=is_local_only(session))
    try:
        scope = ModelHistoryScope(session)
        records = []
        for item in state["memories"]:
            if scope.text_only(item):
                # Only approved text is visible. Unkeyed records are read-only to the writer.
                if item["status"] == "confirmed":
                    records.append({"id": item["id"], "content": item["content"]})
                continue
            records.append({
                **item,
                "memory_id": item["id"],
                "status": "active" if item["status"] == "confirmed" else "pending",
                "evidence": [item["evidence"]] if item.get("evidence") else [],
                "source_message_ids": [item["source_turn_id"]] if item.get("source_turn_id") else [],
                "metadata": {"qualifiers": item.get("qualifiers", {}), "fact_kind": item.get("fact_kind")},
            })
        existing = tuple(records)
        authorization = MemoryScopeAuthorization(message)
        messages = build_memory_llm_messages(
            message,
            (),
            (),
            existing,
            config.max_input_chars,
            config.confidence_threshold,
            context_window_tokens=config.context_window_tokens,
            scope_authorization=authorization,
            unkeyed_as_read_only=True,
            session_instructions=_SESSION_INSTRUCTIONS,
        )
        async with asyncio.timeout(config.timeout_seconds):
            if database is None:
                output = await writer.complete(messages)
            else:
                from services.model_usage import account_usage

                async with account_usage(
                    database,
                    {
                        "traceId": request_id + ":memory",
                        "purpose": "memory",
                        "platform": "web",
                        "sessionId": session["id"],
                        "conversationId": session["id"],
                        "modelName": config.model,
                        "loraName": "default",
                        "usedRag": False,
                        "usedLora": False,
                    },
                ):
                    output = await writer.complete(messages)
        proposals = parse_llm_proposals(
            output,
            source_message=message,
            existing_memories=existing,
            confidence_threshold=config.confidence_threshold,
            scope_authorization=authorization,
        )
        assertions = extract_memories(message)
        habit = _explicit_habit(message, session)
        for proposal in proposals:
            memory = proposal.memory
            # Erasure is handled by the explicit user-facing memory controls.
            if memory is None or proposal.operation in {"NOOP", "ERASE", "RETRACT"}:
                continue
            key, content = memory.memory_key, memory.content
            unqualified = not proposal.qualifiers and not proposal.valid_from and not proposal.valid_to
            preference = next(
                (assertion for assertion in assertions
                 if assertion.memory_key == key and assertion.polarity == proposal.fact_kind
                 and not assertion.qualifiers and assertion.evidence in proposal.evidence),
                None,
            )
            verified_habit = (
                habit is not None and proposal.fact_kind == "other_user_fact"
                and not proposal.valid_from and not proposal.valid_to
                # A source-unit reference resolves to the whole clause containing the frequency.
                and proposal.qualifiers in (
                    (), (("frequency", habit["frequency"]),), (("frequency", habit["claim"]),),
                )
                and key in _habit_keys(habit)
                and habit["claim"] in proposal.evidence
            )
            if verified_habit:
                key = f"fact_habit_{habit['action']}_{habit['subject']}"
                content = "用户" + habit["claim"].removeprefix("我")
            elif preference and unqualified and proposal.operation == "ADD":
                # Store the corroborated fact, without model-added wording.
                content = preference.content
            same_key = [item for item in state["memories"] if item.get("memory_key") == key]
            if any(item["content"] == content for item in same_key):
                continue
            confirmed = (
                proposal.operation == "ADD" and (
                    (preference is not None and unqualified)
                    or (verified_habit and not _needs_habit_review(habit, state["memories"]))
                )
                and not same_key
                and not any(not item.get("memory_key") for item in state["memories"])
            )
            now = timestamp()
            state["memories"].append(
                {
                    "id": uuid.uuid4().hex,
                    "content": content,
                    "status": "confirmed" if confirmed else "pending",
                    "origin": "conversation",
                    "memory_key": key,
                    "memory_type": memory.memory_type,
                    "evidence": proposal.evidence,
                    "confidence": proposal.confidence,
                    "qualifiers": dict(proposal.qualifiers),
                    "fact_kind": proposal.fact_kind,
                    "source_session_id": session["id"],
                    "source_request_id": request_id,
                    "source_turn_id": None,
                    "created_at": now,
                    "updated_at": now,
                }
            )
        state["memory_processing"] = "completed"
    except Exception as exc:
        # A failed extraction must not lose a successful chat reply or fabricate facts.
        state = copy.deepcopy(session["state"])
        state["memory_processing"] = "failed"
        logger.warning("Character chat memory extraction failed type=%s", type(exc).__name__)
    finally:
        if completion is None:
            try:
                await writer.close()
            except Exception as exc:
                logger.warning("Character chat memory client cleanup failed type=%s", type(exc).__name__)
    return state
