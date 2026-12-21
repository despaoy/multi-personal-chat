"""Temporal activity and transactional outbox dispatch adapters."""

import asyncio
import logging
import os
from contextlib import suppress
from datetime import timedelta
from functools import partial

from temporalio import activity
from temporalio.client import WorkflowExecutionStatus
from temporalio.common import WorkflowIDReusePolicy
from temporalio.exceptions import ApplicationError, WorkflowAlreadyStartedError

from infra.environment import read_bool
from repositories.character_chat_enrichment import CharacterChatEnrichmentRepository
from services.character_chat_enrichment import EnrichmentStageError, process_enrichment
from services.character_chat_memory import enrich_state
from services.character_chat_relationship import enrich_relationship
from services.character_chat_summary import enrich_summary
from services.character_chat_vectors import build_memory_vectors
from workflows.chat_enrichment import FAILURE_STAGES, ChatEnrichmentWorkflow


class ChatEnrichmentActivities:
    def __init__(self, database):
        self.database = database

    @activity.defn(name="enrich_character_chat")
    async def enrich(self, job: dict) -> str:
        details = ()
        try:
            return await process_enrichment(
                job["turn_id"], database=self.database, expected_revision=job["expected_revision"],
                enrich=partial(enrich_state, database=self.database),
                relationship=partial(enrich_relationship, database=self.database),
                summary=partial(enrich_summary, database=self.database),
                embeddings=build_memory_vectors if read_bool(os.environ, "CHARACTER_CHAT_VECTORS_ENABLED", False) else None,
            )
        except EnrichmentStageError as exc:
            if exc.stage in FAILURE_STAGES:
                details = (exc.stage,)
        except Exception:
            # Do not persist SQL parameters, model payloads or private exceptions in history.
            pass
        raise ApplicationError("Background enrichment unavailable", *details, type="ChatEnrichmentUnavailable")

    @activity.defn(name="fail_character_chat_enrichment")
    async def fail(self, job: dict) -> str:
        try:
            repo = CharacterChatEnrichmentRepository(self.database)
            stage = job.get("failed_stage")
            return await asyncio.to_thread(repo.fail, job["turn_id"], job["expected_revision"],
                                           stage if stage in FAILURE_STAGES else None)
        except Exception:
            pass
        raise ApplicationError("Background status unavailable", type="ChatEnrichmentStatusUnavailable")


def _workflow_id(turn_id, revision):
    return f"character-enrichment-{turn_id}-{revision}"


async def reconcile_enrichment(database, client, after="", *, limit=8):
    """Only a confirmed abnormal exit can unlock manual retry without a failure activity."""
    repo = CharacterChatEnrichmentRepository(database)
    jobs = await asyncio.to_thread(repo.submitted_page, after, limit)

    async def check(job):
        turn_id, revision = job["turn_id"], job["expected_revision"]
        try:
            handle = client.get_workflow_handle(_workflow_id(turn_id, revision))
            info = await handle.describe(rpc_timeout=timedelta(seconds=5))
            if info.status in (
                WorkflowExecutionStatus.FAILED, WorkflowExecutionStatus.CANCELED,
                WorkflowExecutionStatus.TERMINATED, WorkflowExecutionStatus.TIMED_OUT,
            ):
                await asyncio.to_thread(repo.fail, turn_id, revision)
        except Exception as exc:
            logging.getLogger(__name__).warning("Enrichment check unavailable: %s", type(exc).__name__)

    await asyncio.gather(*(check(job) for job in jobs))
    return jobs[-1]["turn_id"] if len(jobs) == limit else ""


async def dispatch_enrichment(database, client, task_queue):
    repo = CharacterChatEnrichmentRepository(database)
    jobs = await asyncio.to_thread(repo.pending)
    submitted = 0
    for job in jobs:
        turn_id = job["turn_id"]
        revision = job["expected_revision"]
        if not await asyncio.to_thread(repo.keep_active, turn_id, revision):
            continue
        # Covers the crash window after Temporal accepts but before DB acknowledgement.
        with suppress(WorkflowAlreadyStartedError):
            await client.start_workflow(
                ChatEnrichmentWorkflow.run, dict(job), id=_workflow_id(turn_id, revision),
                task_queue=task_queue, id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
            )
        await asyncio.to_thread(repo.submitted, turn_id, revision)
        submitted += 1
    return submitted
