"""Run the chat enrichment worker and dispatch durable database outbox entries."""

import asyncio
import logging
import os
from contextlib import AsyncExitStack
from functools import partial
from time import monotonic, time

from temporalio.client import Client
from temporalio.worker import Worker

from app.env import load_backend_env
from infra.environment import read_bool
from infra.resource_pool import HttpClientPool
from services.character_chat import complete_with_provider
from services.character_chat_vectors import chat_vector_warmup
from services.temporal_chat import ChatEnrichmentActivities, dispatch_enrichment, reconcile_enrichment
from services.temporal_proactive import ChatProactiveActivities, dispatch_proactive
from services.temporal_sources import SourceIndexActivities, dispatch_sources, reconcile_sources
from workflows.chat_enrichment import ChatEnrichmentWorkflow
from workflows.chat_proactive import ChatProactiveWorkflow
from workflows.source_indexing import SourceIndexWorkflow

logger = logging.getLogger(__name__)


async def _monitor(database, client, reconcile):
    after = ""
    while True:
        try:
            after = await reconcile(database, client, after)
        except Exception as exc:
            logger.warning("%s unavailable: %s", reconcile.__name__, type(exc).__name__)
        await asyncio.sleep(2 if after else 15)


async def run(database, client, task_queue, http_client_pool=None):
    activities = ChatEnrichmentActivities(database)
    sources = SourceIndexActivities(database)
    proactive = ChatProactiveActivities(database, partial(
        complete_with_provider, database=database, http_client_pool=http_client_pool, max_reply_tokens=192,
    ))
    proactive_minute = None
    fast_poll = read_bool(os.environ, "CHARACTER_CHAT_FAST_POLL")
    next_maintenance = 0.0
    async with chat_vector_warmup(os.environ), Worker(
        client, task_queue=task_queue, workflows=[ChatEnrichmentWorkflow, SourceIndexWorkflow, ChatProactiveWorkflow],
        activities=[activities.enrich, activities.fail, sources.index, sources.fail, proactive.deliver],
        max_concurrent_activities=4,
    ), asyncio.TaskGroup() as tasks:
        tasks.create_task(_monitor(database, client, reconcile_enrichment))
        if read_bool(os.environ, 'CHARACTER_SOURCE_INDEXING_ENABLED', False):
            tasks.create_task(_monitor(database, client, reconcile_sources))
        while True:
            delay = 0.25 if fast_poll else 2
            try:
                await dispatch_enrichment(database, client, task_queue)
            except Exception as exc:
                logger.warning("Enrichment dispatch unavailable: %s", type(exc).__name__)
                delay = 2
            # Only enrichment blocks the next chat turn. Keep indexing and
            # proactive dispatch on their normal cadence even during fast polls.
            if monotonic() < next_maintenance:
                await asyncio.sleep(delay)
                continue
            if read_bool(os.environ, 'CHARACTER_SOURCE_INDEXING_ENABLED', False):
                try:
                    await dispatch_sources(database, client, task_queue)
                except Exception as exc:
                    logger.warning('Source dispatch unavailable: %s', type(exc).__name__)
            minute = int(time() // 60)
            if minute != proactive_minute and read_bool(os.environ, "CHARACTER_CHAT_PROACTIVE_ENABLED", False):
                try:
                    await dispatch_proactive(database, client, task_queue, minute)
                    proactive_minute = minute
                except Exception as exc:
                    logger.warning("Proactive dispatch unavailable: %s", type(exc).__name__)
            next_maintenance = monotonic() + 2
            await asyncio.sleep(delay)


async def main():
    load_backend_env()
    from db.adapter import db
    from inference.vllm_client import close_shared_vllm_client

    async with AsyncExitStack() as resources:
        close = getattr(db, "close", None) or getattr(db, "close_connection", None)
        if close:
            resources.push_async_callback(asyncio.to_thread, close)
        if hasattr(db, "init"):
            await asyncio.to_thread(db.init)
        pool = HttpClientPool()
        resources.push_async_callback(pool.close)
        # Fictional outreach can lazily open a separate process-wide vLLM pool.
        resources.push_async_callback(close_shared_vllm_client)
        client = await Client.connect(
            os.getenv("TEMPORAL_ADDRESS", "127.0.0.1:7233"),
            namespace=os.getenv("TEMPORAL_NAMESPACE", "default"),
            tls=read_bool(os.environ, "TEMPORAL_TLS", False),
            api_key=os.getenv("TEMPORAL_API_KEY") or None,
        )
        await run(db, client, os.getenv("TEMPORAL_CHAT_TASK_QUEUE", "character-chat-enrichment"), pool)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
