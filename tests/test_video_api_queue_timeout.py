"""Deadline rules of CloudVideoQueue._poll_one.

Regression for 2026-10-26: 19 jobs behind a concurrency cap of 2 — the deadline
counted from row creation, so late jobs timed out while MiniMax was still
rendering them, their (billed) reservations were released, and each timeout
freed a slot that submitted the next job into the same fate.
"""
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from services.video_api import queue as q
from services.video_api.backend import (
    TASK_ALIVE_TIMEOUT_SECONDS,
    TASK_TIMEOUT_SECONDS,
    TaskState,
    VideoBackendError,
)


class FakeBackend:
    def __init__(self, result):
        self.result = result

    async def poll(self, task_id):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def make_queue(result):
    queue = q.CloudVideoQueue(backend=FakeBackend(result))
    queue.failed, queue.succeeded = [], []

    async def finish_failed(video_id, message, *, billed=False):
        queue.failed.append((message, billed))

    async def finish_succeeded(video_id, task):
        queue.succeeded.append(task)

    queue._finish_failed = finish_failed
    queue._finish_succeeded = finish_succeeded
    return queue


NOW = datetime(2026, 10, 26, 20, 0, tzinfo=timezone.utc)
RUNNING = TaskState(status="running")


async def poll(queue, *, created_ago, submitted_ago=None):
    video_id = uuid.uuid4()
    q._poll_state.pop(video_id, None)
    if submitted_ago is not None:
        q._poll_state[video_id] = {"attempt": 0, "next_at": NOW,
                                   "submitted_at": NOW - submitted_ago}
    await queue._poll_one(video_id, "task-1", NOW - created_ago, NOW)


@pytest.mark.asyncio
async def test_local_queue_time_does_not_count_against_the_deadline():
    queue = make_queue(RUNNING)
    await poll(queue, created_ago=timedelta(minutes=35), submitted_ago=timedelta(minutes=3))
    assert queue.failed == []


@pytest.mark.asyncio
async def test_a_running_task_is_waited_for_past_the_lost_task_window():
    queue = make_queue(RUNNING)
    await poll(queue, created_ago=timedelta(minutes=60), submitted_ago=timedelta(minutes=45))
    assert queue.failed == []


@pytest.mark.asyncio
async def test_a_running_task_past_the_hard_cap_fails_but_stays_billed():
    queue = make_queue(RUNNING)
    late = timedelta(seconds=TASK_ALIVE_TIMEOUT_SECONDS + 60)
    await poll(queue, created_ago=late, submitted_ago=late)
    assert len(queue.failed) == 1 and queue.failed[0][1] is True


@pytest.mark.asyncio
async def test_a_task_minimax_cannot_find_is_released_after_the_lost_window():
    lost = VideoBackendError("record not found (1000)", kind="server_error", retryable=True)
    queue = make_queue(lost)
    await poll(queue, created_ago=timedelta(minutes=5),
               submitted_ago=timedelta(seconds=TASK_TIMEOUT_SECONDS + 60))
    assert len(queue.failed) == 1 and queue.failed[0][1] is False


@pytest.mark.asyncio
async def test_a_retryable_error_inside_the_window_just_waits():
    blip = VideoBackendError("rate limited", kind="rate_limit_error", retryable=True)
    queue = make_queue(blip)
    await poll(queue, created_ago=timedelta(minutes=5), submitted_ago=timedelta(minutes=5))
    assert queue.failed == []


@pytest.mark.asyncio
async def test_after_a_restart_creation_time_stands_in_for_submission():
    lost = VideoBackendError("record not found (1000)", kind="server_error", retryable=True)
    queue = make_queue(lost)
    await poll(queue, created_ago=timedelta(seconds=TASK_TIMEOUT_SECONDS + 60))
    assert len(queue.failed) == 1


@pytest.mark.asyncio
async def test_success_is_still_finished():
    done = TaskState(status="succeeded", output_url="https://example/video.mp4")
    queue = make_queue(done)
    await poll(queue, created_ago=timedelta(minutes=50), submitted_ago=timedelta(minutes=30))
    assert queue.succeeded == [done] and queue.failed == []
