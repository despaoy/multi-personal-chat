"""User-owned version-bound conversations, history edits and branches."""

import asyncio
from functools import partial
from math import ceil
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from api.character_library import account, call
from app.runtime import get_runtime_container
from character.chat_habits import HabitReplacementRequired, habit_replacements
from character.chat_relationship import RelationshipDimensions, RelationshipStage
from db.errors import RevisionConflictError
from db.schemas import MessageText
from inference.chat_stream import CompletionLengthError
from infra.environment import read_bool
from knowledge.character_source_ranking import SourceFailure
from repositories.character_chat import CharacterChatRepository
from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
from repositories.character_chat_generation import (
    CharacterChatGenerationRepository,
    EnrichmentInProgressError,
    GenerationInProgressError,
)
from repositories.character_chat_proactive import CharacterChatProactiveRepository
from repositories.character_chat_push import CharacterChatPushRepository
from repositories.character_library import CharacterNotFoundError
from services.character_chat import (
    CharacterChatService,
    CreativeInputError,
    CreativeOutputError,
    complete_with_provider,
)
from services.character_chat_events import generation_events
from services.character_chat_memory import enrich_state
from services.character_chat_policy import LocalOnlyPolicyError, creative_summary_status
from services.character_chat_relationship import enrich_relationship
from services.character_chat_scene import SceneRecallError
from services.character_chat_selection import StorySelectionError
from services.character_chat_summary import author_story_state, creative_summary_segment
from services.character_chat_vectors import select_memories
from services.character_source_retrieval import retrieve_configured_sources
from services.character_web_push import WebPushConfig
from services.creative_revision import can_restore_reply, revise_reply

router = APIRouter(prefix="/api/character-chats", tags=["character-chats"])


class CreativeSetting(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["world", "character", "relationship", "background", "outline", "constraint", "custom"]
    title: str = Field(min_length=1, max_length=80)
    content: str = Field(min_length=1, max_length=2000)
    locked: bool
    enabled: bool
    track_knowledge: bool = False

    @model_serializer(mode="wrap")
    def as_setting(self, serialize):
        # Preserve the stored shape of locked cards and older creation receipts.
        data = serialize(self)
        if not self.track_knowledge:
            data.pop("track_knowledge", None)
        return data


class CreativeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["roleplay", "story", "novel"]
    sources: Literal["explicit", "off", "always"]
    temperature: float = Field(ge=0, le=1.5)
    settings: list[CreativeSetting] = Field(max_length=30)

    @model_validator(mode="after")
    def unique_settings(self):
        if any(item.track_knowledge and item.kind != "character" for item in self.settings):
            raise ValueError("只有人物卡可以参与人物记忆")
        if len({item.id for item in self.settings}) != len(self.settings):
            raise ValueError("创作设定 ID 不能重复")
        return self


class CreateSession(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    request_id: str | None = Field(default=None, min_length=1, max_length=100)
    character_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=100)
    source_session_id: str | None = Field(default=None, min_length=1, max_length=100)
    source_revision: int | None = Field(default=None, ge=1)
    source_turn_id: str | None = Field(default=None, min_length=1, max_length=100)
    hypothesis: str = Field(default="", max_length=8000)
    accept_settings_change: bool = False
    expected_character_revision: int | None = Field(default=None, ge=1)
    excluded_memory_ids: list[str] = Field(default_factory=list, max_length=1000)
    reset_relationship: bool = False
    relationship_settings_only: bool = False
    revised_relationship_summary: str | None = Field(default=None, max_length=2000)
    inherit_history: bool = True
    shared_memory_ids: list[str] = Field(default_factory=list, max_length=50)
    network_policy: Literal["cloud_allowed", "local_only"] | None = None
    source_corpus_id: str | None = Field(default=None, min_length=1, max_length=100)
    without_original_sources: bool = False
    creative: CreativeConfig | None = None


class SendMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_kind: Literal["story", "author", "discussion", "source"] = "story"
    revision: int = Field(ge=1)
    request_id: str = Field(min_length=1, max_length=128)
    message: MessageText = Field(min_length=1, max_length=8000)
    replace_turn_id: str | None = Field(default=None, min_length=1, max_length=100)


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)


class CreativeUpdate(Revision):
    creative: CreativeConfig


class ReplyRevision(Revision):
    request_id: MessageText = Field(min_length=1, max_length=128)
    reply: MessageText | None = Field(default=None, min_length=1, max_length=32000)
    restore_turn_id: MessageText | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def choose_revision(self):
        if (self.reply is None) == (self.restore_turn_id is None):
            raise ValueError("请编辑回复或选择旧版本，二者只能选一项")
        return self


class MemoryCorrection(Revision):
    content: str = Field(min_length=1, max_length=2000)
    replace_ids: list[str] = Field(default_factory=list)


class DeleteSelection(Revision):
    id: str = Field(min_length=1, max_length=100)


class DeleteSessions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sessions: list[DeleteSelection] = Field(min_length=1, max_length=100)


class ConfirmDeletion(DeleteSessions):
    preview_session_ids: list[str] | None = Field(default=None, min_length=1, max_length=100)
    preview_related_session_ids: list[str] | None = None


class RelationshipContent(Revision):
    stage: RelationshipStage
    summary: str = Field(default="", max_length=2000)
    dimensions: RelationshipDimensions | None = None


class RelationshipDecision(Revision):
    proposal_id: str = Field(min_length=1, max_length=128)
    accept: bool


class ProactivePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=0)
    enabled: bool
    cadence_hours: int = Field(ge=24, le=168)
    timezone: str = Field(min_length=1, max_length=80)
    quiet_start: int | None = Field(ge=0, le=1439)
    quiet_end: int | None = Field(ge=0, le=1439)
    inactivity_hours: int | None = Field(default=None, ge=72, le=720)

    @model_validator(mode="after")
    def validate_schedule(self):
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("请选择有效时区") from exc
        if (self.quiet_start is None) != (self.quiet_end is None):
            raise ValueError("免打扰起止时间需同时填写")
        if self.quiet_start is not None and self.quiet_start == self.quiet_end:
            raise ValueError("免打扰起止时间需不同")
        return self


class ProactiveJob(Revision):
    request_id: str = Field(min_length=1, max_length=100)
    kind: Literal["follow_up", "event", "fiction"]
    topic: str = Field(min_length=1, max_length=300)
    due_at: float = Field(gt=0, le=1e10)
    source_turn_id: str | None = Field(default=None, min_length=1, max_length=100)


class ProactiveScheduleChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_due_at: float = Field(gt=0, le=1e10)
    due_at: float | None = Field(gt=0, le=1e10)
    retry: bool = False


class BrowserSubscription(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy_revision: int | None = Field(default=None, ge=1)
    endpoint: str = Field(min_length=1, max_length=2048)
    p256dh: str = Field(min_length=1, max_length=100)
    auth: str = Field(min_length=1, max_length=32)


def repository(request: Request):
    return CharacterChatRepository(get_runtime_container(request.app).db)


def service(request: Request):
    container = get_runtime_container(request.app)
    return CharacterChatService(
        container.db,
        partial(complete_with_provider, database=container.db, http_client_pool=container.http_client_pool),
        partial(enrich_state, database=container.db),
        partial(enrich_relationship, database=container.db),
        stream_events=True,
        background=read_bool(container.startup_env, "CHARACTER_CHAT_BACKGROUND_ENABLED", False),
        startup_env=container.startup_env,
        retrieve=partial(select_memories, database=container.db)
        if read_bool(container.startup_env, "CHARACTER_CHAT_VECTORS_ENABLED", False) else None,
        sources=partial(retrieve_configured_sources, database=container.db)
        if read_bool(container.startup_env, 'CHARACTER_CHAT_SOURCES_ENABLED', False) else None,
        proactive_history=CharacterChatProactiveRepository(container.db).recent_sent,
    )


@router.get("")
def list_sessions(
    character_id: str | None = None,
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    owner=Depends(account),
    repo=Depends(repository),
):
    return {"sessions": repo.list(owner, character_id, limit, offset)}


@router.get("/creative-tree")
def creative_tree(
    character_id: Annotated[str, Query(min_length=1, max_length=100)],
    owner=Depends(account),
    repo=Depends(repository),
):
    return {"branches": repo.creative_tree(owner, character_id)}


@router.post("", status_code=201)
def create_session(body: CreateSession, owner=Depends(account), repo=Depends(repository)):
    conflict_detail = None
    if body.source_session_id and not body.source_turn_id:
        conflict_detail = "继承预览已过期，请点击“刷新继承预览”，核对后重新确认。"
    try:
        session = call(lambda: repo.create(owner, **body.model_dump()), conflict_detail=conflict_detail)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return _session_receipt(repo, session)


@router.get("/shared-memories")
def list_shared_memories(
    limit: int = Query(100, ge=1, le=100),
    offset: int = Query(0, ge=0),
    owner=Depends(account),
    repo=Depends(repository),
):
    return {"memories": repo.shared_memories(owner, limit, offset)}


@router.delete("/shared-memories/{shared_id}")
def unshare_memory(shared_id: str, owner=Depends(account), repo=Depends(repository)):
    call(repo.unshare_memory, owner, shared_id)
    return {"removed": True}


@router.post("/{session_id}/memories/{memory_id}/share")
def share_memory(session_id: str, memory_id: str, body: Revision, owner=Depends(account), repo=Depends(repository)):
    try:
        return call(repo.share_memory, owner, session_id, memory_id, body.revision)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/proactive-inbox")
def proactive_inbox(owner=Depends(account), repo=Depends(repository)):
    return {"messages": CharacterChatProactiveRepository(repo.database).inbox(owner)}


@router.get("/{session_id}")
async def get_session(
    session_id: str, request: Request, owner=Depends(account), repo=Depends(repository),
    wait_for_enrichment: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None,
    include_turn_states: bool = True,
    after_turn: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
):
    if wait_for_enrichment is not None:
        jobs = CharacterChatEnrichmentRepository(repo.database)
        # Wait only for this owner's observed revision. Never hold a DB connection
        # across sleeps or rebuild the entire transcript for each status check.
        deadline = asyncio.get_running_loop().time() + 4
        while asyncio.get_running_loop().time() < deadline:
            if not await asyncio.to_thread(jobs.pending_revision, owner, session_id, wait_for_enrichment):
                break
            if await request.is_disconnected():
                return
            await asyncio.sleep(0.35)
    result = await asyncio.to_thread(
        _session_snapshot, repo, owner, session_id, include_turn_states, after_turn, request.app,
    )
    # The queue wait precedes the database lease, so the last failed attempt can still be visible.
    container = getattr(request.app.state, "runtime_container", None)
    tasks = container.character_chat_tasks if container else None
    running = result["generation"] and result["generation"]["status"] == "running"
    if tasks and not running and tasks.has_pending(owner, session_id, result["session"]["revision"]):
        result["generation_queued"] = True
    return result


def _summary_options(app, repo, session, turns=None):
    env = get_runtime_container(app).startup_env
    status = creative_summary_status(
        session, background=read_bool(env, "CHARACTER_CHAT_BACKGROUND_ENABLED", False), env=env,
    )
    count = 0
    if status == "ready":
        if turns is None:
            turns = repo.local_story_turns(session["owner_user_id"], session["id"])
        count = len(creative_summary_segment(session, turns))
    return {"status": status, "pending_turns": count}, turns


def _prepare_session_response(repo, session, local=None):
    for inherited in session["baseline"]["history"]:
        inherited.pop("recipient_spans", None)
    state = session["state"]
    if "creative" in state:
        sources = [s.get("source_session_id") for s in state.get("summaries", []) if s.get("knowledge") or s.get("evidence")]
        if not sources:
            return local
        if local is None and session["id"] in sources:
            local = repo.local_story_turns(session["owner_user_id"], session["id"])
        session["state"] = author_story_state(session, local or (), start_states=repo.story_start_states)
    return local


def _session_snapshot(repo, owner, session_id, include_turn_states, after_turn, app):
    # Rewind states are mutable, so only the compact web reader may reuse a prefix.
    cursor = None if include_turn_states else after_turn
    session, turns = call(lambda: repo.snapshot(
        owner, session_id, include_active_states=include_turn_states, include_inherited_states=include_turn_states,
        from_turn=cursor, evidence="after_cursor" if cursor else "all",
    ))
    memories = session["state"]["memories"]
    for memory in memories:
        if replacements := habit_replacements(memory, memories):
            memory["replace_ids"] = replacements
    generation = call(CharacterChatGenerationRepository(repo.database).pending, owner, session_id)
    jobs = CharacterChatEnrichmentRepository(repo.database)
    enrichment_pending = jobs.is_pending(session)
    enrichment_retryable = jobs.retryable(session)
    result = {"session": session, "turns": turns, "generation": generation,
              "enrichment_pending": enrichment_pending, "enrichment_retryable": enrichment_retryable}
    local = _prepare_session_response(repo, session, None if cursor else turns)
    if "creative" in session["state"]:
        if turns and turns[-1]["id"] != cursor:
            turns[-1]["can_restore_reply"] = can_restore_reply(repo, session, turns[-1])
        if not include_turn_states:
            for inherited in session["baseline"]["history"]:
                inherited.pop("namesake_roles", None)
        result["creative_summary"], _ = _summary_options(app, repo, session, local)
    if repo.current_revision(owner, session_id) != session["revision"]:
        raise HTTPException(409, "会话已变化，请刷新后重试")
    if cursor and turns and turns[0]["id"] == cursor:
        result.update(after_turn=cursor, turns=turns[1:])
    return result


def _require_summary(request, repo, owner, session_id, revision):
    session = call(lambda: repo.get(owner, session_id, include_inherited_states=False))
    if session["revision"] != revision:
        raise HTTPException(409, "剧情已变化，请刷新后重试")
    if "creative" not in session["state"]:
        raise HTTPException(422, "仅创作分支可整理剧情")
    options, local = _summary_options(request.app, repo, session)
    errors = {
        "disabled": "尚未启用后台任务或摘要模型",
        "local_only": "此分支仅允许本地模型，无法使用当前摘要服务",
        "unavailable": "摘要模型配置无效，请检查服务地址和模型",
    }
    if options["status"] != "ready":
        raise HTTPException(422, errors[options["status"]])
    if not options["pending_turns"]:
        raise HTTPException(422, "没有可整理的新剧情")
    return local


@router.post("/{session_id}/creative/summary")
def summarize_story(session_id: str, body: Revision, request: Request, owner=Depends(account), repo=Depends(repository)):
    local = _require_summary(request, repo, owner, session_id, body.revision)
    jobs = CharacterChatEnrichmentRepository(repo.database)
    session = call(jobs.enqueue_creative_summary, owner, session_id, body.revision,
                   conflict_detail="剧情或整理任务已变化，请刷新后重试")
    # Enqueue alone changes no prose. A later revision needs fresh sources.
    return _session_receipt(repo, session, local if session["revision"] == body.revision + 1 else None)


@router.post("/{session_id}/enrichment/retry")
def retry_enrichment(session_id: str, body: Revision, request: Request, owner=Depends(account), repo=Depends(repository)):
    if "creative" in call(repo.current_checkpoint, owner, session_id)["state"]:
        _require_summary(request, repo, owner, session_id, body.revision)
    return call(CharacterChatEnrichmentRepository(repo.database).retry, owner, session_id, body.revision)


@router.post("/delete-preview")
def preview_deletion(body: DeleteSessions, owner=Depends(account), repo=Depends(repository)):
    try:
        return call(repo.preview_deletion, owner, [item.model_dump() for item in body.sessions])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/delete-selected")
def delete_selected(body: ConfirmDeletion, owner=Depends(account), repo=Depends(repository)):
    try:
        return call(
            repo.delete_sessions, owner, [item.model_dump() for item in body.sessions],
            body.preview_session_ids, body.preview_related_session_ids,
            conflict_detail="会话或关联范围已变化，请重新预览后再删除" if body.preview_session_ids else None,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/{session_id}/continuation-preview")
def continuation_preview(session_id: str, owner=Depends(account), repo=Depends(repository)):
    return call(repo.continuation_preview, owner, session_id)


@router.get("/{session_id}/proactive")
def proactive_state(session_id: str, owner=Depends(account), repo=Depends(repository)):
    return call(CharacterChatProactiveRepository(repo.database).view, owner, session_id)


@router.get("/{session_id}/proactive/candidates")
def proactive_candidates(session_id: str, owner=Depends(account), repo=Depends(repository)):
    return {"candidates": call(CharacterChatProactiveRepository(repo.database).candidates, owner, session_id)}


@router.get("/{session_id}/proactive/fiction")
def proactive_fiction(session_id: str, before: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
                      limit: Annotated[int, Query(ge=1, le=50)] = 20, owner=Depends(account), repo=Depends(repository)):
    return call(CharacterChatProactiveRepository(repo.database).fiction_history, owner, session_id, before, limit)


def push_configuration():
    try:
        return WebPushConfig.from_env()
    except ValueError as exc:
        raise HTTPException(503, "浏览器通知配置不可用") from exc


@router.get("/{session_id}/browser-push")
def push_state(session_id: str, owner=Depends(account), repo=Depends(repository)):
    registered = call(CharacterChatPushRepository(repo.database).registered, owner, session_id)
    config = push_configuration()
    return {"public_key": config.public_key if config else None, "subscription_ids": registered}


@router.post("/{session_id}/browser-push", status_code=201)
def subscribe_browser(session_id: str, body: BrowserSubscription, owner=Depends(account), repo=Depends(repository)):
    if push_configuration() is None:
        raise HTTPException(503, "服务端未开启浏览器通知")
    try:
        return call(lambda: CharacterChatPushRepository(repo.database).register(owner, session_id, **body.model_dump()))
    except ValueError as exc:
        raise HTTPException(422, "浏览器订阅无效或已达到设备上限") from exc


@router.delete("/{session_id}/browser-push/{subscription_id}")
def unsubscribe_browser(session_id: str, subscription_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")],
                        owner=Depends(account), repo=Depends(repository)):
    call(CharacterChatPushRepository(repo.database).unregister, owner, session_id, subscription_id)
    return {"removed": True}


@router.put("/{session_id}/proactive")
def save_proactive_policy(session_id: str, body: ProactivePolicy, owner=Depends(account), repo=Depends(repository)):
    try:
        return call(lambda: CharacterChatProactiveRepository(repo.database).set_policy(owner, session_id, **body.model_dump()))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/{session_id}/proactive/jobs", status_code=201)
def schedule_proactive_job(session_id: str, body: ProactiveJob, owner=Depends(account), repo=Depends(repository)):
    try:
        return call(lambda: CharacterChatProactiveRepository(repo.database).schedule(owner, session_id, **body.model_dump()))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.patch("/{session_id}/proactive/jobs/{job_id}")
def change_proactive_schedule(session_id: str, job_id: Annotated[str, Field(min_length=1, max_length=100)],
                              body: ProactiveScheduleChange, owner=Depends(account), repo=Depends(repository)):
    try:
        return call(lambda: CharacterChatProactiveRepository(repo.database).change_schedule(
            owner, session_id, job_id, **body.model_dump(),
        ))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/{session_id}/messages")
async def generate_message(
    session_id: str, body: SendMessage, request: Request, owner=Depends(account), chat=Depends(service)
):
    container = get_runtime_container(request.app)
    runtime = container.inference_runtime
    if runtime is None or container.character_chat_tasks is None:
        raise HTTPException(503, "会话调度器未初始化")
    from infra.concurrency_control import InferenceQueueFull, RateLimitExceeded

    try:
        key = f"character-chat:{owner}:{session_id}"
        # Confirm ownership before queueing work or invoking a model.
        await asyncio.to_thread(chat.repository.current_revision, owner, session_id)
        await runtime.check_rate_limits("web", key, owner)
        payload = body.model_dump(exclude={"input_kind"} if body.input_kind == "story" else None)
        return await container.character_chat_tasks.run(
            (owner, session_id, body.request_id),
            payload,
            lambda: runtime.submit(
                lambda: chat.generate(owner, session_id, **payload),
                # A rewind can make an active model request obsolete while it is still running.
                session_id=f"{key}:revision:{body.revision}",
                priority=runtime.priority_for("web", "private"),
            ),
        )
    except CharacterNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RevisionConflictError as exc:
        raise HTTPException(409, "会话已变化，请刷新后重试") from exc
    except GenerationInProgressError as exc:
        raise HTTPException(409, "这条消息仍在生成，请稍后查询结果") from exc
    except EnrichmentInProgressError as exc:
        raise HTTPException(409, "上一轮记忆和关系仍在整理，请稍后继续发送") from exc
    except (LocalOnlyPolicyError, CreativeInputError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except CreativeOutputError as exc:
        raise HTTPException(502, str(exc)) from exc
    except StorySelectionError as exc:
        raise HTTPException(503, "核对历史剧情时失败，请稍后重试。") from exc
    except SceneRecallError as exc:
        raise HTTPException(503, "从历史对话核对当前剧情地点时失败，请稍后重试。") from exc
    except SourceFailure as exc:
        status = 500 if exc.code == "source_search_unconfigured" else 503
        raise HTTPException(status, str(exc)) from exc
    except RateLimitExceeded as exc:
        raise HTTPException(
            429, "请求过于频繁，请稍后重试", headers={"Retry-After": str(max(1, ceil(exc.retry_after)))},
        ) from exc
    except CompletionLengthError as exc:
        raise HTTPException(502, "回复达到模型长度上限，未保存为正式消息。可以恢复原消息，请角色简短回答后重试。") from exc
    except (InferenceQueueFull, TimeoutError) as exc:
        raise HTTPException(503, "生成未完成，请刷新会话核对后重试") from exc


@router.get("/{session_id}/generations/{request_id}")
def generation_status(session_id: str, request_id: str, owner=Depends(account), repo=Depends(repository)):
    status = call(CharacterChatGenerationRepository(repo.database).get, owner, session_id, request_id)
    if status is None:
        raise HTTPException(404, "生成请求不存在")
    return status


@router.get("/{session_id}/generations/{request_id}/events")
async def generation_event_stream(session_id: str, request_id: str, owner=Depends(account), repo=Depends(repository)):
    try:
        await asyncio.to_thread(repo.current_revision, owner, session_id)
    except CharacterNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return StreamingResponse(
        generation_events(CharacterChatGenerationRepository(repo.database), owner, session_id, request_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _session_receipt(repo, session, local=None):
    _prepare_session_response(repo, session, local)
    return session


@router.post("/{session_id}/messages/{turn_id}/retract")
def retract_message(session_id: str, turn_id: str, body: Revision, owner=Depends(account), repo=Depends(repository)):
    return _session_receipt(repo, call(repo.retract, owner, session_id, turn_id, body.revision))


@router.post("/{session_id}/turns/{turn_id}/revision")
def revise_turn(session_id: str, turn_id: str, body: ReplyRevision, owner=Depends(account), repo=Depends(repository)):
    try:
        return call(
            lambda: revise_reply(repo, owner, session_id, turn_id, **body.model_dump()),
            conflict_detail="回复版本已变化，请刷新会话后重试",
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.put("/{session_id}/creative")
def update_creative(session_id: str, body: CreativeUpdate, owner=Depends(account), repo=Depends(repository)):
    try:
        session = call(
            repo.update_creative, owner, session_id, body.revision, body.creative.model_dump(),
            conflict_detail="会话已变化，请刷新后重新核对创作设定",
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _session_receipt(repo, session)


@router.put("/{session_id}/relationship")
def update_relationship(session_id: str, body: RelationshipContent, owner=Depends(account), repo=Depends(repository)):
    session = call(repo.update_relationship, owner, session_id, body.revision, body.stage, body.summary, body.dimensions)
    return _session_receipt(repo, session)


@router.post("/{session_id}/relationship-proposal")
def resolve_relationship_proposal(
    session_id: str, body: RelationshipDecision, owner=Depends(account), repo=Depends(repository)
):
    session = call(repo.resolve_relationship_proposal, owner, session_id, body.revision, body.proposal_id, body.accept)
    return _session_receipt(repo, session)


@router.post("/{session_id}/memories", status_code=201)
def add_memory(session_id: str, body: MemoryCorrection, owner=Depends(account), repo=Depends(repository)):
    return memory_change(repo, owner, session_id, body.revision, content=body.content, replace_ids=body.replace_ids)


@router.put("/{session_id}/memories/{memory_id}")
def correct_memory(
    session_id: str, memory_id: str, body: MemoryCorrection, owner=Depends(account), repo=Depends(repository)
):
    return memory_change(repo, owner, session_id, body.revision, memory_id=memory_id, content=body.content, replace_ids=body.replace_ids)


@router.delete("/{session_id}/memories/{memory_id}")
def delete_memory(session_id: str, memory_id: str, body: Revision, owner=Depends(account), repo=Depends(repository)):
    return memory_change(repo, owner, session_id, body.revision, memory_id=memory_id)


def memory_change(repo, owner, session_id, revision, **kwargs):
    try:
        session = call(lambda: repo.manage_memory(owner, session_id, revision, **kwargs))
        return _session_receipt(repo, session)
    except HabitReplacementRequired as exc:
        raise HTTPException(422, {
            "code": "habit_replacement_required", "message": str(exc), "replace_ids": exc.replace_ids,
        }) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
