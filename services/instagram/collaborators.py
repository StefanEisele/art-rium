"""
Instagram collaborator ("Coop-Partner") tagging — validation + wire format.

Instagram lets you invite up to 3 public accounts as collaborators when the
media container is created. Each invitee gets an invitation and the post only
appears on their profile once they accept it; `GET /{ig-media-id}/collaborators`
reports the per-invitee `invite_status` (Accepted / Pending).

Two rules from the Graph API that this module exists to encode:

  1. Stories cannot have collaborators — only feed images, carousels and reels.
     workers/instagram_companion.py::publish_stories therefore never calls this.
  2. On a carousel the parameter belongs on the *parent* container only. Sent on
     an `is_carousel_item=true` child, Meta rejects the whole call with
     "param collaborators is not allowed".

Wire format is a JSON array of bare usernames: collaborators=["alice","bob"].

Docs: https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media/
"""
from __future__ import annotations

import json
import re

MAX_COLLABORATORS = 3
# The handover path never touches the Graph API: the Instagram app takes the
# collaborators there and enforces its own (higher) limit. This is only a
# sanity bound on the stored list, not Instagram's number.
HANDOVER_MAX_COLLABORATORS = 20


def limit_for(dispatch_target: str) -> int:
    """How many collaborators a post on this path may carry."""
    return HANDOVER_MAX_COLLABORATORS if dispatch_target == "handover" else MAX_COLLABORATORS

# The accounts we tag often, offered as quick-pick chips. Server-side because
# a handle written in two places gets corrected in one of them: this list said
# 'iiii.ai' until 2026-08-22, which is an account that either does not exist or
# is not the intended one, and every post that carries this partner in fact
# carries 'iiiil.ai' (four i's, then an l) with Instagram reporting it
# Accepted. Getting it wrong is silent — the post publishes, the collaboration
# simply never happens.
PRESETS = [
    "iiiil.ai",
    "epicworldaiart",
    "art.ai.future",
    "aicccreatorshub",
    "echoesmag.ai",
]

# Pre-selected on a new post when nothing else is remembered. The window to
# set collaborators is tiny — a cloud-scheduled post is handed to the Pi
# within seconds of being created, and from then on the container is built
# there and the field is read-only — so the default has to be right before
# the post is created, not correctable afterwards.
DEFAULT_COLLABORATORS = ["iiiil.ai", "echoesmag.ai", "art.ai.future"]

# Instagram usernames: letters, digits, periods and underscores, up to 30 chars.
_USERNAME_RE = re.compile(r"^[A-Za-z0-9._]{1,30}$")


def normalize(raw: list[str] | None, limit: int = MAX_COLLABORATORS) -> list[str] | None:
    """
    Clean a user-supplied collaborator list into what the Graph API expects.

    Strips a leading "@" and surrounding whitespace, drops blanks, and removes
    case-insensitive duplicates while keeping the given order. Returns None for
    an empty result so callers can store SQL NULL rather than an empty array.

    Raises ValueError on an invalid username or on more than `limit`
    entries — both are user input errors the router surfaces as HTTP 400.
    """
    if not raw:
        return None

    cleaned: list[str] = []
    seen: set[str] = set()
    for entry in raw:
        name = (entry or "").strip().lstrip("@").strip()
        if not name:
            continue
        if not _USERNAME_RE.match(name):
            raise ValueError(
                f"{name!r} is not a valid Instagram username "
                "(letters, digits, '.' and '_' only, max 30 characters)"
            )
        if name.casefold() in seen:
            continue
        seen.add(name.casefold())
        cleaned.append(name)

    if not cleaned:
        return None
    if len(cleaned) > limit:
        raise ValueError(
            f"At most {limit} collaborators per post "
            f"(got {len(cleaned)})"
        )
    return cleaned


def container_field(names: list[str] | None) -> dict[str, str]:
    """
    The `collaborators` entry for a media-container payload, or `{}` when there
    is nothing to tag. Spread into the container dict:

        data = {"image_url": …, "caption": …, **container_field(names)}

    Never spread this into a carousel *child* payload — see the module docstring.
    """
    if not names:
        return {}
    return {"collaborators": json.dumps(names)}
