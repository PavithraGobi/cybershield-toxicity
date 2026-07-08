"""
core/review_queue.py — Human review queue (v3 spec items 1.6-1.7).

Append-only JSONL, not a database. At the scale this project runs at
(hundreds, maybe low thousands of comments), a flat file that's
trivially inspectable with `cat data/review_queue.jsonl | jq` is more
honest about the actual scale than reaching for SQLite - see the v3
spec's own reasoning on this. If this project ever needs concurrent
writers or queries beyond "give me all unreviewed rows," that's the
signal to actually move to a database, not before.

Concurrency note: append (`enqueue`) is safe for Streamlit's
single-process, mostly-single-user usage pattern this app runs under.
`mark_reviewed` rewrites the whole file, which is NOT safe against two
simultaneous reviewers - acceptable for a research/student project with
one reviewer at a time, called out here so it's not mistaken for
production-multi-reviewer-safe.

Schema per line (one JSON object per line):
    {
        "id": "<uuid>",                  # stable id, used by mark_reviewed
        "text": "<original comment text>",
        "verdict": "review_needed",      # always this value when enqueued -
                                          # see enqueue()'s guard
        "toxic_confidence": 0.333,
        "categories": {...},             # same shape as Predictor.predict()'s
                                          # "categories" field, so the review
                                          # UI can show per-category evidence
        "queued_at": "<ISO8601 UTC>",
        "reviewed": false,
        "human_label": null,             # "toxic" | "clean" | None (unset)
        "reviewed_at": null,
    }
"""

import json
import os
import uuid
import datetime

QUEUE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "review_queue.jsonl")


def _utcnow_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def enqueue(result: dict) -> dict | None:
    """Append a Predictor.predict()-shaped result to the review queue,
    but ONLY if its verdict is "review_needed" - this is the single
    guard that keeps the queue from filling up with clean/toxic rows
    that don't need a human, called from
    core/inference_pipeline.py's analyze() unconditionally (the guard
    lives here, not at every call site, so a caller can't forget it).

    Returns the queue entry that was written, or None if this result
    didn't qualify (so callers can tell the difference between
    "enqueued" and "skipped" without re-checking verdict themselves).
    """
    if result.get("verdict") != "review_needed":
        return None

    entry = {
        "id": str(uuid.uuid4()),
        "text": result.get("text"),
        "verdict": result.get("verdict"),
        "toxic_confidence": result.get("toxic_confidence"),
        "categories": result.get("categories", {}),
        "queued_at": _utcnow_iso(),
        "reviewed": False,
        "human_label": None,
        "reviewed_at": None,
    }

    os.makedirs(os.path.dirname(QUEUE_PATH), exist_ok=True)
    with open(QUEUE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    return entry


def load_queue(include_reviewed: bool = False) -> list:
    """Read every entry from the JSONL file.

    include_reviewed=False (default) returns only rows still awaiting
    a human decision - this is what the review UI's main table should
    show. Pass True to see the full history, e.g. for the future
    active-learning use case the README's own "Future Work #1"
    describes (re-training on human-corrected labels needs the
    reviewed rows too, not just the pending ones).

    Returns [] if the queue file doesn't exist yet, rather than
    raising - an empty queue is a normal, expected state (e.g. right
    after a fresh install, or if every prediction so far has been
    confidently clean/toxic), not an error condition.
    """
    if not os.path.exists(QUEUE_PATH):
        return []

    rows = []
    with open(QUEUE_PATH, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A single corrupted line (e.g. from a crash mid-write)
                # shouldn't take down the whole queue - skip it and
                # keep reading the rest, but say so loudly rather than
                # silently dropping data with no trace.
                print(f"[review_queue] WARNING: skipping unparseable "
                      f"line {line_no} in {QUEUE_PATH}")

    if include_reviewed:
        return rows
    return [r for r in rows if not r.get("reviewed", False)]


def mark_reviewed(entry_id: str, human_label: str) -> bool:
    """Mark one queue entry as reviewed, recording the human's
    decision. human_label must be "toxic" or "clean" - this is the
    correction signal a future active-learning step (README's own
    "Future Work #1") would train on, so it's deliberately restricted
    to the same two values the rest of the system already uses for a
    final decision, not an open string field.

    Rewrites the entire JSONL file (read all rows, update the matching
    one, write all rows back) - see module docstring's concurrency
    note. Returns True if an entry with this id was found and updated,
    False if no matching id exists (e.g. already reviewed and the
    queue UI's cached view is stale - the caller should re-load and
    show the user nothing changed, not silently no-op).
    """
    if human_label not in ("toxic", "clean"):
        raise ValueError(
            f"human_label must be 'toxic' or 'clean', got {human_label!r}"
        )

    rows = load_queue(include_reviewed=True)
    found = False
    for row in rows:
        if row.get("id") == entry_id:
            row["reviewed"] = True
            row["human_label"] = human_label
            row["reviewed_at"] = _utcnow_iso()
            found = True
            break

    if not found:
        return False

    with open(QUEUE_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    return True


def queue_stats() -> dict:
    """Quick counts for a dashboard header - total queued, pending,
    reviewed - without the caller needing to know the JSONL schema."""
    rows = load_queue(include_reviewed=True)
    pending = sum(1 for r in rows if not r.get("reviewed", False))
    reviewed = len(rows) - pending
    return {
        "total": len(rows),
        "pending": pending,
        "reviewed": reviewed,
    }


if __name__ == "__main__":
    # Smoke test - run directly to sanity-check the queue file format
    # without needing the full Streamlit app running.
    sample_result = {
        "text": "Nee romba kevalama pesura da, vaai moodi po",
        "verdict": "review_needed",
        "toxic_confidence": 0.167,
        "categories": {
            "insult": {"predicted": 1, "probability": 0.571, "reliable": True},
        },
    }
    entry = enqueue(sample_result)
    print("Enqueued:", entry)
    print("Queue stats:", queue_stats())
    print("Pending rows:", load_queue())

    if entry:
        ok = mark_reviewed(entry["id"], "toxic")
        print(f"mark_reviewed succeeded: {ok}")
        print("Queue stats after review:", queue_stats())
