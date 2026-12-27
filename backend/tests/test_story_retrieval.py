"""Offline retrieval probe. A perfect selector gives an upper bound, not answer accuracy."""

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from character.library import CharacterSettings
from db.database import SQLiteDB
from inference.generation_request import generate_character_response
from repositories.character_chat import CharacterChatRepository
from services.character_chat import prepare_request

FIXTURES = Path(__file__).parent / "fixtures" / "story_retrieval"


def cases(name):
    rows = (FIXTURES / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return [row.split("|") for row in rows]


async def replay(session, rows, *, vectors=False):
    lines = [line for line, _, _ in rows]
    random.Random(163).shuffle(lines)
    turns = [
        dict(id=str(i), session_id=session["id"], input_kind="story", message=line, reply="嗯。")
        for i, line in enumerate(lines)
    ]
    # Push all targets outside the window without mixing in unrelated plots.
    turns.extend(dict(id=f"tail{i}", session_id=session["id"], input_kind="story",
                      message="窗外的云影慢慢移动。" * 85, reply="院子里很安静。" * 40) for i in range(10))
    found = selections = 0
    for target, question, _ in rows:
        async def generate(*, messages, stream=True, target=target, **kwargs):
            nonlocal selections
            if stream:
                return "收到。"
            selections += 1
            items = json.loads(messages[-1]["content"])["candidates"]
            assert len(items) <= 16
            return json.dumps([i["id"] for i in items if i["quote"] == target][:1])

        request = prepare_request(session, turns, question, complete_path=True, story_vectors=vectors)
        request = replace(request, context_window_tokens=8192, max_tokens=2048)
        result = await generate_character_response(request, generate)
        assert all(target not in m["content"] for m in result.plan.messages[:-1])
        found += target in result.plan.messages[-1]["content"]
    return found, selections


@pytest.mark.asyncio
async def test_story_retrieval(tmp_path):
    db = SQLiteDB(tmp_path / "story.db")
    try:
        repo = CharacterChatRepository(db)
        char = repo.characters.create("1", CharacterSettings(name="旅人", persona="沉着", greeting="你好。"))
        session = repo.create("1", char["id"], "回忆", creative=dict(
            mode="story", sources="explicit", temperature=0.8, settings=[],
        ))
        rows = cases("island")
        found, selections = await replay(session, rows)
        assert found >= 30, (found, selections)
    finally:
        db.close_connection()
