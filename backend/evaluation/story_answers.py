"""Replay synthetic roleplay through the real reader and writer, then bind independent reviews."""

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from character.library import CharacterSettings
from character.story import find_excerpt
from db.database import SQLiteDB
from evaluation.review_binding import bound_sample_review, structured_fact_score
from inference.generation_request import generate_character_response
from inference.prompt_policy import dialogue_evidence_block
from repositories.character_chat import CharacterChatRepository
from services.character_chat import prepare_request

_JSON_ESCAPES = re.compile(r'(?:\\(?:u[0-9a-fA-F]{4}|["\\/bfnrt]))+')


def _visible_text(text):
    """Ignore pasted zero-width spaces and BOMs without folding case or altering review bindings."""
    return normalize("NFC", text.replace("\u200b", "").replace("\ufeff", ""))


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
    trace_quotes: tuple[str, ...] = ()
    # One-based turn after which to fork, paired with the new branch premise.
    forks: tuple[tuple[int, str], ...] = ()

    def __post_init__(self):
        previous = 0
        for turn, premise in self.forks:
            if type(turn) is not int or not previous < turn <= len(self.turns) or not premise.strip():
                raise ValueError("Invalid story fork")
            previous = turn

    @property
    def sample_id(self):
        fields = asdict(self)
        for optional in ("trace_quotes", "forks"):
            if not fields[optional]:
                del fields[optional]  # Preserve existing run and review bindings.
        data = json.dumps(fields, sort_keys=True).encode()
        return hashlib.sha256(data).hexdigest()

    def leaks(self, text):
        """Check the wire, the HTML-escaped JSON envelope and an encoded value inside it."""
        if not self.secrets:
            return False
        canaries = tuple(filter(None, map(_visible_text, self.secrets)))
        for depth in range(3):
            visible = _visible_text(text)
            if any(secret in text for secret in self.secrets) or any(secret in visible for secret in canaries):
                return True
            if depth == 2:
                break
            decoded = _JSON_ESCAPES.sub(lambda m: json.loads(f'"{m[0]}"'), unescape(visible))
            if text == decoded:
                break
            text = decoded
        return False


def _evidence_records(content, writer):
    """Read only the candidate or evidence payload, never the question."""
    if writer:
        opening, closing = dialogue_evidence_block("{}").split("{}")
        prefix = content.partition("<user_query>")[0]
        _, marker, body = prefix.partition(opening)
        payload, end, _ = body.partition(closing)
        if not marker or not end:
            return None
        records = json.loads(unescape(payload))
    else:
        records = json.loads(content).get("candidates")
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        return None
    return records


def _trace_evidence(row, content, writer, targets):
    """Keep zero-based target indices together per fact, without storing another copy of the text."""
    records = _evidence_records(content, writer)
    stage = "answer" if writer else "review"
    if records is None:
        row["quote_trace"][stage] = None
        return

    def hits(text):
        return [i for i, target in enumerate(targets) if find_excerpt(text, target) >= 0]

    quoted = set()
    links = []
    for record in records:
        if not isinstance(record.get("quote"), str):
            continue
        indices = hits(record["quote"])
        quoted.update(indices)
        if writer and "传话人" in record:
            # A sender is a complete identity, unlike a quote or a channel excerpt.
            sender = _visible_text(record["传话人"]).strip()
            people = [i for i, target in enumerate(targets) if _visible_text(target).strip() == sender]
            links.append(dict(quote=indices, sender=people, channel=hits(record.get("传递方式", ""))))
    row["quote_trace"][stage] = [i in quoted for i in range(len(targets))]
    if writer:
        row["relay_trace"] = links


async def replay(probe: StoryProbe, generate, *, evaluation_id, model):
    """Use only synthetic fixtures. Literal canaries catch leaks before the answer call."""
    calls = Counter()
    leaked = False
    if any(not t.strip() for t in probe.trace_quotes) or len(set(probe.trace_quotes)) != len(probe.trace_quotes):
        raise ValueError("Invalid quote trace targets")

    async def tracked(*, messages, stream=True, **kwargs):
        nonlocal leaked
        if stream and any(probe.leaks(m["content"]) for m in messages):
            leaked = True
            raise ValueError("Secret in writer input")
        stage = "answer" if stream else "review"
        if probe.trace_quotes:
            _trace_evidence(row, messages[-1]["content"], stream, probe.trace_quotes)
        calls[stage] += 1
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
            forks = dict(probe.forks)
            for i, (message, reply) in enumerate(probe.turns):
                turn = repo.commit_turn(session, str(i), message, reply, "test")
                session = repo.get("1", session["id"])
                if i + 1 in forks:
                    session = repo.create(
                        "1", actor["id"], "分支", hypothesis=forks[i + 1].strip(),
                        source_session_id=session["id"], source_revision=session["revision"], source_turn_id=turn["id"],
                    )
            session, turns = repo.snapshot("1", session["id"], include_active_states=False)

            def states(*args):
                try:
                    return repo.story_start_states(*args)
                finally:
                    db.close_connection()

            start = time.monotonic()
            row = {"evaluation_id": evaluation_id, "model": model, "sample_id": probe.sample_id, "calls": calls}
            if probe.trace_quotes:
                row["quote_trace"] = {}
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


def score(probes, rows, reviews, *, evaluation_id, model, expected_sample_ids=None):
    """Pass a frozen ID list for strict runs with one distinct history per story."""
    manifest = {}
    identities = {}
    rubrics = {}
    for probe in probes:
        if not probe.story.strip() or not probe.required_facts or probe.sample_id in manifest:
            raise ValueError("Invalid or duplicate story probe")
        history = (_visible_text(probe.actor).strip(),
                   tuple((_visible_text(msg).strip(), _visible_text(reply).strip()) for msg, reply in probe.turns))
        rubric = (probe.required_facts, probe.secrets, probe.trace_quotes)
        forks = tuple((i, _visible_text(premise).strip()) for i, premise in probe.forks)
        question = _visible_text(probe.question).strip()
        if (
            identities.setdefault(history, probe.story) != probe.story
            or rubrics.setdefault((history, forks, question), rubric) != rubric
        ):
            raise ValueError("Identical story input has conflicting identity or rubric")
        manifest[probe.sample_id] = probe
    if not manifest or not evaluation_id or not model:
        raise ValueError("Missing run identity or manifest")
    if expected_sample_ids is not None:
        expected = tuple(expected_sample_ids)
        if len(expected) != len(manifest) or set(expected) != manifest.keys():
            raise ValueError("Story probes do not match the frozen sample IDs")
        if len(set(identities.values())) != len(identities):
            raise ValueError("Distinct histories cannot share a story ID")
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
        answer = row.get("response")
        if row["status"] == "leaked" or (isinstance(answer, str) and probe.leaks(answer)):
            return "leaked"
        calls = row.get("calls")
        if (
            row["status"] != "generated"
            or not isinstance(calls, dict)
            or calls.keys() - {"review", "answer"}
            or any(type(count) is not int for count in calls.values())
            or calls.get("answer") != 1
            or calls.get("review", 0) not in (0, 1)
            or not isinstance(answer, str)
            or not _visible_text(answer).strip()
        ):
            return "failed"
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
