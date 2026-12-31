"""Recover manual retry only for confirmed abnormal workflow exits."""

import asyncio
import logging
from datetime import timedelta

from temporalio.client import WorkflowExecutionStatus


async def reconcile_workflows(client, checks):
    """Check one bounded page of (workflow ID, conditional failure update) pairs."""
    async def check(workflow_id, fail):
        try:
            handle = client.get_workflow_handle(workflow_id)
            info = await handle.describe(rpc_timeout=timedelta(seconds=5))
            if info.status in (
                WorkflowExecutionStatus.FAILED, WorkflowExecutionStatus.CANCELED,
                WorkflowExecutionStatus.TERMINATED, WorkflowExecutionStatus.TIMED_OUT,
            ):
                await asyncio.to_thread(fail)
        except Exception as exc:
            logging.getLogger(__name__).warning("Workflow check unavailable: %s", type(exc).__name__)

    await asyncio.gather(*(check(workflow_id, fail) for workflow_id, fail in checks))
