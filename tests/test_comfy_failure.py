"""What a failed ComfyUI prompt turns into on art-rium's side.

2026-10-14: a MiDaS preprocessor raised KeyError('flash_attn') in the
AnimateLCM hires pass. Two things went wrong around it, both guarded here:

  - the error text was every history message stringified — including the
    node's `current_inputs`, i.e. a tensor dump of every frame — and that
    landed in the log, the progress line and `videos.error`;
  - the job was marked `failed`, which `finish` refuses, although the base
    render, its plan and the preview were all intact on disk.
"""
import uuid

import pytest

from routers import vace
from services.comfy.client import describe_failure

TENSOR = "tensor([[[[0.0157, 0.0353, 0.0314],\n" * 2000 + "]]]])"

HISTORY = [
    ["execution_start", {"prompt_id": "p", "timestamp": 1}],
    ["execution_cached", {"nodes": [], "prompt_id": "p", "timestamp": 2}],
    ["execution_error", {
        "prompt_id": "p", "node_id": "al_midas", "node_type": "MiDaS-DepthMapPreprocessor",
        "executed": ["al_up", "al_basevid"],
        "exception_message": "'flash_attn'\n", "exception_type": "KeyError",
        "traceback": ["  File ...\n"] * 40,
        "current_inputs": {"image": [TENSOR], "a": [6.283185307179586]},
        "current_outputs": ["al_ks2", "al_midas"],
    }],
]


class TestDescribeFailure:
    def test_names_the_node_and_the_exception(self):
        assert describe_failure(HISTORY) == \
            "MiDaS-DepthMapPreprocessor (al_midas): KeyError: 'flash_attn'"

    def test_never_carries_the_inputs(self):
        text = describe_failure(HISTORY)
        assert "tensor" not in text and len(text) < 200

    def test_without_an_error_message_it_says_what_arrived(self):
        text = describe_failure(HISTORY[:2])
        assert "execution_start" in text and "execution_cached" in text

    def test_garbage_does_not_raise(self):
        assert describe_failure(None)
        assert describe_failure([["execution_error", "not a dict"]]).startswith("?")


PLAN = {
    "version": 1,
    "request": {"control_track_id": str(uuid.uuid4()), "prompt": "a cube",
                "image_id": str(uuid.uuid4())},
    "control_rel": "control/c.mp4", "mask_rel": None, "image_ids": [],
    "injection": None, "length": 33, "source_size": [576, 1024],
    "track_kind": "depth", "seed": 7,
}


@pytest.fixture
def parked(tmp_path, monkeypatch):
    """A parked job whose finishing pass fails inside ComfyUI."""
    base, plan = tmp_path / "lcm_base.mp4", tmp_path / "lcm_plan.json"
    base.write_bytes(b"x")
    plan.write_text("{}")
    monkeypatch.setattr(vace, "_lcm_base_path", lambda vid: base)
    monkeypatch.setattr(vace, "_lcm_plan_path", lambda vid: plan)
    monkeypatch.setattr(vace, "_stage_references", lambda vid, refs: [])

    async def boom(*a, **k):
        raise RuntimeError(f"ComfyUI job failed: {describe_failure(HISTORY)}")
    monkeypatch.setattr(vace, "_submit", boom)

    calls = []

    async def to_review(vid, key, exc):
        calls.append(("review", str(exc)))

    async def to_failed(vid, key, exc):
        calls.append(("failed", str(exc)))
    monkeypatch.setattr(vace, "_return_to_review", to_review)
    monkeypatch.setattr(vace, "_fail_lcm", to_failed)
    return base, calls


async def test_a_failed_finish_with_its_base_goes_back_to_review(parked):
    _, calls = parked
    await vace._run_lcm_hires(uuid.uuid4(), PLAN)
    assert [c[0] for c in calls] == ["review"]
    assert "flash_attn" in calls[0][1] and "tensor" not in calls[0][1]


async def test_without_the_base_it_still_fails(parked):
    base, calls = parked
    base.unlink()
    await vace._run_lcm_hires(uuid.uuid4(), PLAN)
    assert [c[0] for c in calls] == ["failed"]
