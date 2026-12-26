"""Exercise both context paths through the final, revalidated model messages."""

from datetime import datetime, timezone

import pytest

from character.models import MemoryItem, build_user_scope
from character.natural_relationship import NoteCommand, save_note
from character.profile_registry import get_default_profile_registry
from db.database import SQLiteDB
from db.schemas import GenerateResponse, MessageRequest
from repositories.character_memory import DatabaseCharacterMemoryRepository
from repositories.messages import DatabaseMessageRepository
from repositories.narrative import NarrativeRepository
from services.character_context import CharacterContextService, TurnInput
from services.chat_answer import generate_chat_answer
from services.narrative import prepare_branch


@pytest.mark.asyncio
async def test_branch_keeps_story_but_excludes_canonical_claims_notes_and_original_speech(tmp_path, monkeypatch):
    monkeypatch.setenv("CAHM_SEMANTIC_MEMORY_ENABLED", "false")
    monkeypatch.setenv("CONTEXTUAL_MEMORY_SELECTION_ENABLED", "false")
    monkeypatch.setenv("CONTEXTUAL_DECISION_POLICY_ENABLED", "false")
    monkeypatch.setenv("MEMORY_SOURCE_RECALL_ENABLED", "true")
    db = SQLiteDB(tmp_path / "branch.db")
    try:
        owner, role = "1", "tsukiyashiro_kisaki"
        identity = ("web", f"narrative:{role}", owner, f"canonical:{role}", "private")
        scope = build_user_scope(*identity)
        memory = DatabaseCharacterMemoryRepository(db)
        fact = "我喜欢喝松针茶九号"
        await memory.append_claim(role, scope, MemoryItem("", "user_fact", fact, 0.85),
                                  memory_key="drink", evidence=(fact,))
        await save_note(memory, role, scope, NoteCommand("boundary", "不要问我青山计划七号"))
        await memory.capture_source(role, scope, source_message_id="private", body=f"{fact}，代号茶杯章五号。",
                                    observed_at=datetime.now(timezone.utc))
        request = MessageRequest(message="你还记得我喜欢喝什么茶吗？")

        async def model_input(prepared):
            messages = []

            async def capture(**kwargs):
                messages.extend(kwargs["messages"])
                return "你好。"

            await generate_chat_answer(request, None, runtime_config={}, model_generate=capture,
                                       enable_rag=False, prepared_character_turn=prepared, message_db=db)
            return "\n".join(m["content"] for m in messages)

        service = CharacterContextService(get_default_profile_registry(), memory, DatabaseMessageRepository(db))
        canonical = await service.prepare_turn(TurnInput(request.message, *identity), role)
        private = ("松针茶九号", "青山计划七号", "茶杯章五号")
        canonical_input = await model_input(canonical)
        assert all(marker in canonical_input for marker in private)

        repo = NarrativeRepository(db)
        branch = repo.create(owner, role, "初遇", "在蓝桥初次见面")
        repo.commit_turn(branch, MessageRequest(message="我带了银杏杯", traceId="first"),
                         GenerateResponse(reply="我带了茉莉花。", model="test", costTime=0), [], "familiar")
        _, prepared = await prepare_branch(request, owner, repo, repo.get(owner, branch["id"]))
        branch_input = await model_input(prepared)
        assert all(marker in branch_input for marker in ("蓝桥", "银杏杯", "茉莉花"))
        assert prepared.relationship.stage == "familiar"
        assert not any(marker in branch_input for marker in private)
    finally:
        db.close_connection()
