"""Recover cloud jobs that the local 20-minute timeout marked failed while MiniMax kept rendering.

For each failed chain job with a task id: poll MiniMax once. If the task succeeded, re-open
its released ledger entry and run the queue's own success path (download, thumbnail,
settle on MiniMax's reported usage). Anything else is only reported.
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import select  # noqa: E402

from core.db import AsyncSessionLocal  # noqa: E402
from core.models import LedgerEntry, Video  # noqa: E402
from services.video_api.queue import CloudVideoQueue  # noqa: E402


async def main():
    jobs = json.loads(Path(__file__).with_name("video_jobs.json").read_text())
    queue = CloudVideoQueue()
    for key, job in jobs.items():
        async with AsyncSessionLocal() as db:
            video = await db.get(Video, job["id"])
            if video.status != "failed" or not video.api_task_id:
                continue
            task_id = video.api_task_id
        task = await queue.backend.poll(task_id)
        print(key, task_id, task.status, task.billed_seconds, task.error or "")
        if task.status != "succeeded" or not task.output_url:
            continue
        async with AsyncSessionLocal() as db:
            entry = (await db.execute(
                select(LedgerEntry).where(LedgerEntry.video_id == video.id)
                .order_by(LedgerEntry.created_at.desc()).limit(1)
            )).scalar_one()
            entry.state = "reserved"
            entry.note = None
            entry.settled_at = None
            await db.commit()
        await queue._finish_succeeded(video.id, task)


asyncio.run(main())
