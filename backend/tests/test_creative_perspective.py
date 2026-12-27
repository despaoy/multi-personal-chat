"""Perspective belongs to the active writing task, not every earlier speaker."""

import pytest

from character.library import CharacterSettings
from db.database import SQLiteDB
from inference.generation_request import build_generation_request
from repositories.character_chat import CharacterChatRepository
from services.character_chat import prepare_request


@pytest.mark.parametrize(("mode", "kind", "label"), [
    ("roleplay", "story", "【玩家与夜子的场景】"),
    ("story", "story", "【剧情输入】"),
    ("novel", "story", "【剧情输入】"),
    ("novel", "author", "【作者指令，角色听不到】"),
    ("roleplay", "discussion", "【剧情讨论】"),
])
def test_perspective_in_compiled_context(tmp_path, mode, kind, label):
    db = SQLiteDB(tmp_path / "perspective.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="夜子", persona="谨慎", greeting="你好。"))
        session = repo.create("1", char["id"], "渡口", creative=dict(
            mode=mode, sources="explicit", temperature=0.8, settings=[],
        ))
        secret = "夜子离开后，我把密信交给了白鹭。"
        repo.commit_turn(session, "first", secret, "白鹭收起密信。", "fixture", input_kind="story")
        question = "夜子知道谁收到了密信吗？"
        session, turns = repo.snapshot("1", session["id"])
        session["state"]["relationship"].update(origin="user", dimensions={"tone": "playful"})
        request = prepare_request(session, turns, question, input_kind=kind)
        messages = build_generation_request(request).messages
    finally:
        db.close_connection()
    system = messages[0]["content"]
    assert label + question in messages[-1]["content"]
    assert secret not in system
    assert any("【剧情输入】" + secret in m["content"] for m in messages[1:-1])
    roleplay = mode == "roleplay" and kind == "story"
    assert ("扮演以下角色" in system) == roleplay
    assert ("用角色口吻表达意愿" in system) == roleplay
    assert system.count(request.creative_task.instructions()) == 1
    assert ("玩家直接对话" in system) == roleplay
    assert ("戏外讨论" in system) == (kind == "discussion")
    assert ("他人心声" in system) == (kind != "discussion")
    assert ("叙述者" in system) == (mode == "novel")
