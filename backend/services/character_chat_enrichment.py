"""Activity implementation: reload private inputs; never return them to workflow history."""

import asyncio
import logging
from contextlib import contextmanager

from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository

logger = logging.getLogger(__name__)


class EnrichmentStageError(RuntimeError):
    def __init__(self, stage):
        super().__init__("Auxiliary model processing failed")
        self.stage = stage


@contextmanager
def _stage(name):
    try:
        yield
    except Exception as exc:
        # The worker can identify the stage without recording private payloads.
        logger.warning("Chat enrichment failed stage=%s type=%s", name, type(exc).__name__)
        raise EnrichmentStageError(name) from exc


def _require_success(state, stage):
    if state.get(f"{stage}_processing") == "failed":
        logger.warning("Chat enrichment failed stage=%s", stage)
        raise EnrichmentStageError(stage)


async def process_enrichment(turn_id, *, database, enrich, relationship, expected_revision=None, summary=None, embeddings=None):
    repo = CharacterChatEnrichmentRepository(database)
    with _stage("snapshot"):
        loaded = await asyncio.to_thread(repo.load_snapshot, turn_id, expected_revision)
    if loaded is None:
        return "inactive"
    session, turn, history = loaded

    async def still_active():
        with _stage("revision"):
            return await asyncio.to_thread(repo.keep_active, turn_id, session["revision"])

    if not await still_active():
        return "superseded"
    state = session["state"]
    creative = "creative" in state
    # Prompt preparation can outlive the snapshot. Recheck just before each dispatch.
    if not creative:
        with _stage("memory"):
            state = await enrich(turn["message"], session, turn["request_id"], still_active=still_active)
        if not await still_active():
            return "superseded"
        _require_success(state, "memory")
        with _stage("relationship"):
            state = await relationship(turn["message"], turn["reply"], {**session, "state": state},
                                       turn["request_id"], still_active=still_active)
        if not await still_active():
            return "superseded"
        _require_success(state, "relationship")
    if summary:
        with _stage("summary"):
            state = await summary(
                {**session, "state": state}, [*session["baseline"]["history"], *history], turn["request_id"],
                still_active=still_active,
            )
        if not await still_active():
            return "superseded"
        _require_success(state, "summary")
    if creative and (not summary or state.get("summary_processing") != "completed"):
        raise EnrichmentStageError("summary")
    with _stage("embeddings"):
        vector_batch = await asyncio.to_thread(embeddings, state) if embeddings and not creative else None
    with _stage("commit"):
        applied = await asyncio.to_thread(repo.commit, session, turn, state, vector_batch)
    return "completed" if applied else "superseded"
