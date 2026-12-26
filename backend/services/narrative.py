"""Branch generation reuses providers/RAG but owns isolated history and atomic commit."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

from character.profile_registry import get_default_profile_registry
from db.schemas import GenerateResponse
from repositories.narrative import NarrativeConflict, NarrativeError, NarrativeRepository, narrative_prose, owner_id
from services.character_context import CharacterContextService, TurnInput


class _BranchMemoryRepository:
    """Branch state is the only relationship input. Never open the owner's private store."""

    def __init__(self, state):
        self.state = state

    async def get_relationship_record(self, *_args):
        return self.state

    async def list_relationship_notes(self, *_args):
        return []

    async def list_memory_records(self, *_args, **_kwargs):
        return []


class _BranchHistory:
    def __init__(self, rows):
        self.rows = rows

    async def list_recent_conversation_history(self, *_args, **_kwargs):
        history = []
        chars = 0
        for row in reversed(self.rows):
            pair = [{"role": "user", "content": row["message"]}, {"role": "assistant", "content": row["reply"]}]
            cost = len(row["message"]) + len(row["reply"])
            if chars + cost > 16000:
                break
            history[0:0] = pair
            chars += cost
        return history


async def prepare_branch(request, owner, repo, branch):
    active = await asyncio.to_thread(repo.assertions, owner, branch["id"], 101, 0, "active")
    if len(active) > 100:
        raise NarrativeError("conflict", "有效事实超出第一版上下文容量")
    rows = await asyncio.to_thread(repo.history, owner, branch["id"])
    states = await asyncio.to_thread(repo.rows, "SELECT * FROM branch_states WHERE branch_id=:id", id=branch["id"])
    if not states:
        raise NarrativeError("conflict", "分支关系状态缺失")
    # Re-read revision after snapshot loads; commit CAS catches changes after this point.
    latest = await asyncio.to_thread(repo.get, owner, branch["id"], writable=True)
    if latest["revision"] != branch["revision"]:
        raise NarrativeError("conflict", "分支状态已变化，请重试")
    service = CharacterContextService(
        get_default_profile_registry(),
        _BranchMemoryRepository(states[0]),
        _BranchHistory(rows),
        source_recall_enabled=False,
    )
    # Derive identity server-side. No client-supplied history, sender or conversation is trusted.
    turn = TurnInput(
        request.message,
        "web",
        "narrative",
        owner,
        branch["id"],
        "private",
    )
    prepared = await service.prepare_turn(turn, branch["character_id"])
    packet = json.dumps(
        {
            "branch_id": branch["id"],
            "facts": [
                {k: a[k] for k in ("id", "subject", "predicate", "object", "source_type", "assertion_kind", "status")}
                for a in active
            ],
        },
        ensure_ascii=False,
    )
    if len(packet) > 16000:
        raise NarrativeError("conflict", "分支事实超过当前上下文预算，请创建较小分支")
    prepared = replace(prepared, compiled=replace(prepared.compiled, branch_context=packet))
    return active, prepared


async def generate_branch_reply(request, current_user, database, *, configure_generate):
    owner = owner_id(current_user)
    repo = NarrativeRepository(database)
    prior = await asyncio.to_thread(repo.prior, owner, request.branchId, request.traceId)
    if prior:
        if prior["message"] != request.message or (prior["loraName"] or "") != request.loraName:
            raise NarrativeError("conflict", "同一请求ID不能用于不同内容")
        return GenerateResponse(
            reply=prior["reply"],
            model=prior["modelName"],
            costTime=prior["costTime"],
            branchId=request.branchId,
            answerMode="counterfactual",
            warnings=["replayed_committed_response"],
        )
    branch = await asyncio.to_thread(repo.get, owner, request.branchId, writable=True)
    generate = await configure_generate(branch["character_id"])
    active, prepared = await prepare_branch(request, owner, repo, branch)
    internal = request.model_copy(
        update={
            "history": [],
            "senderId": owner,
            "userId": owner,
            "platform": "web",
            "adapter": "narrative",
            "sessionId": branch["id"],
            "conversationId": branch["id"],
            "sessionType": "private",
            "conversationType": "private",
        }
    )
    response = await generate(
        internal, current_user, persist_message=False, message_db=database, prepared_override=prepared
    )
    reply = narrative_prose(response.reply)
    if not reply.strip():
        raise NarrativeError("generation_failed", "本轮未成功生成正文，分支状态未提交")
    warnings = list(response.warnings or ())
    if reply != response.reply:
        warnings.append("legacy_proposals_ignored")
    response = response.model_copy(
        update={
            "reply": reply,
            "branchId": branch["id"],
            "branchRevision": branch["revision"] + 1,
            "answerMode": "counterfactual",
            "warnings": warnings,
            # These describe supplied evidence, not a semantic verification of generated claims.
            "evidenceSources": [
                {
                    "id": a["id"],
                    "type": "current_hypothesis" if a["assertion_kind"] == "premise" else "confirmed_branch_fact",
                    "scope": branch["id"],
                    "usage": "available_context",
                }
                for a in active
            ]
            + [
                {"type": "canonical_evidence", "citation": c, "usage": "available_context"}
                for c in (response.citations or [])
            ],
        }
    )
    try:
        await asyncio.to_thread(repo.commit_turn, branch, internal, response, [], prepared.relationship.stage)
    except NarrativeConflict:
        prior = await asyncio.to_thread(repo.prior, owner, request.branchId, request.traceId)
        if prior and prior["message"] == request.message and (prior["loraName"] or "") == request.loraName:
            return GenerateResponse(
                reply=prior["reply"],
                model=prior["modelName"],
                costTime=prior["costTime"],
                branchId=request.branchId,
                answerMode="counterfactual",
            )
        raise
    return response
