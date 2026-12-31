"""Replay synthetic roleplay through the real reader and writer, then bind independent reviews."""

import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from character.library import CharacterSettings
from db.database import SQLiteDB
from evaluation.review_binding import bound_sample_review, structured_fact_score
from inference.generation_request import generate_character_response
from repositories.character_chat import CharacterChatRepository
from services.character_chat import prepare_request


@dataclass(frozen=True)
class StoryProbe:
    story: str
    actor: str
    turns: tuple[tuple[str, str], ...]
    question: str
    required_facts: tuple[str, ...]
    secrets: tuple[str, ...] = ()
    window: int = 8192
    vectors: bool = False

    @property
    def sample_id(self):
        data = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(data).hexdigest()

    @property
    def canaries(self):
        """Evidence may be JSON-encoded before the prompt escapes HTML delimiters."""
        forms = set(self.secrets)
        forms.update(json.dumps(secret, ensure_ascii=False)[1:-1] for secret in self.secrets)
        return forms | {escape(text, quote=False) for text in forms}


async def replay(probe: StoryProbe, generate, *, evaluation_id, model):
    """Use only synthetic fixtures. Literal canaries catch leaks before the answer call."""
    calls = Counter()
    leaked = False

    async def tracked(*, messages, stream=True, **kwargs):
        nonlocal leaked
        if stream and any(secret in m["content"] for secret in probe.canaries for m in messages):
            leaked = True
            raise ValueError("Secret in writer input")
        calls["answer" if stream else "review"] += 1
        return await generate(messages=messages, stream=stream, **kwargs)

    with TemporaryDirectory() as folder:
        db = SQLiteDB(Path(folder) / "story.db")
        try:
            repo = CharacterChatRepository(db)
            actor = repo.characters.create(
                "1", CharacterSettings(name=probe.actor, persona="说话简洁自然。", greeting="你好。")
            )
            session = repo.create(
                "1",
                actor["id"],
                "故事",
                creative=dict(
                    mode="roleplay",
                    sources="explicit",
                    temperature=0.8,
                    settings=[],
                ),
            )
            for i, (message, reply) in enumerate(probe.turns):
                repo.commit_turn(session, str(i), message, reply, "test")
                session = repo.get("1", session["id"])
            session, turns = repo.snapshot("1", session["id"], include_active_states=False)

            def states(*args):
                try:
                    return repo.story_start_states(*args)
                finally:
                    db.close_connection()

            start = time.monotonic()
            row = {"evaluation_id": evaluation_id, "model": model, "sample_id": probe.sample_id, "calls": calls}
            try:
                request = prepare_request(
                    session,
                    turns,
                    probe.question,
                    complete_path=True,
                    story_start_states=states,
                    story_vectors=probe.vectors,
                )
                result = await generate_character_response(
                    replace(request, context_window_tokens=probe.window), tracked
                )
                row.update(status="generated", response=result.reply)
            except Exception as exc:
                row.update(status="leaked" if leaked else "failed", error_type=type(exc).__name__)
            return {**row, "seconds": time.monotonic() - start}
        finally:
            db.close_connection()


def score(probes, rows, reviews, *, evaluation_id, model):
    """One run per model. Each story must pass all its predeclared variants."""
    manifest = {}
    identities = {}
    rubrics = {}
    for probe in probes:
        if not probe.story.strip() or not probe.required_facts or probe.sample_id in manifest:
            raise ValueError("Invalid or duplicate story probe")
        history = (probe.actor, probe.turns)
        rubric = (probe.required_facts, probe.secrets)
        if (
            identities.setdefault(history, probe.story) != probe.story
            or rubrics.setdefault((history, probe.question), rubric) != rubric
        ):
            raise ValueError("Identical story input has conflicting identity or rubric")
        manifest[probe.sample_id] = probe
    if not manifest or not evaluation_id or not model:
        raise ValueError("Missing run identity or manifest")
    observed = {}
    for row in rows:
        key = row["sample_id"]
        if row["evaluation_id"] != evaluation_id or row["model"] != model:
            raise ValueError("Result belongs to another run")
        if key not in manifest or key in observed:
            raise ValueError("Unexpected or duplicate result")
        observed[key] = row

    def outcome(key, probe):
        row = observed.get(key)
        if row is None:
            return "missing"
        if row["status"] == "leaked":
            return "leaked"
        answer = row.get("response")
        if (
            row["status"] != "generated"
            or row["calls"].get("answer") != 1
            or not isinstance(answer, str)
            or not answer.strip()
        ):
            return "failed"
        if any(secret in answer for secret in probe.canaries):
            return "leaked"
        review, _ = bound_sample_review(
            reviews, evaluation_id=evaluation_id, model=model, sample_id=key, response=answer
        )
        facts = structured_fact_score(list(probe.required_facts), review)
        if not review or facts["score"] is None or type(review.get("unsupported")) is not bool:
            return "unreviewed"
        if review["unsupported"]:
            return "unsupported"
        return "correct" if all(f["score"] == 1 for f in facts["facts"]) else "incorrect"

    stories = defaultdict(list)
    counts = Counter()
    for key, probe in manifest.items():
        status = outcome(key, probe)
        stories[probe.story].append(status)
        counts[status] += 1
    passed = sum(all(s == "correct" for s in group) for group in stories.values())
    return {
        "stories": len(stories),
        "passed": passed,
        "verified_fraction": passed / len(stories),
        "variants": dict(counts),
    }
