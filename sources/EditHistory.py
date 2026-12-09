"""Undo / redo for annotation edits.

Every edit rewrites one or two small files (detections.json, custom_tags.json).
Before an edit, the content of those files is kept; undo puts it back and
redo puts back the content undo replaced. Annotated image copies are redrawn
by the caller from the restored detections.
"""

import time
from pathlib import Path

MERGE_SECONDS = 2.0


def snapshot(paths):
    """Content of each file (None when it does not exist), keyed by path."""
    state = {}
    for path in paths:
        path = Path(path)
        state[str(path)] = path.read_bytes() if path.exists() else None
    return state


def restore(state):
    for path, content in state.items():
        path = Path(path)
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


class EditHistory:
    def __init__(self, limit=200):
        self.limit = limit
        self.undo_steps = []
        self.redo_steps = []

    def record(self, label, paths, images=(), merge_key=None):
        """Keep the files' current content before they are changed.

        Edits with the same merge_key made within MERGE_SECONDS of each other
        (typing in a field, clicking a count up) form one step.
        """
        now = time.monotonic()
        if merge_key and self.undo_steps and not self.redo_steps:
            last = self.undo_steps[-1]
            if last["merge_key"] == merge_key and now - last["time"] < MERGE_SECONDS:
                last["time"] = now
                return
        self.undo_steps.append({
            "label": label,
            "files": snapshot(paths),
            "images": [str(Path(i)) for i in images],
            "merge_key": merge_key,
            "time": now,
        })
        del self.undo_steps[:-self.limit]
        self.redo_steps.clear()

    def undo(self):
        return self.move(self.undo_steps, self.redo_steps)

    def redo(self):
        return self.move(self.redo_steps, self.undo_steps)

    def move(self, source, target):
        if not source:
            return None
        step = source.pop()
        current = snapshot(step["files"])
        restore(step["files"])
        target.append({**step, "files": current, "merge_key": None})
        return step

    def can_undo(self):
        return bool(self.undo_steps)

    def can_redo(self):
        return bool(self.redo_steps)

    def next_undo_label(self):
        return self.undo_steps[-1]["label"] if self.undo_steps else ""

    def next_redo_label(self):
        return self.redo_steps[-1]["label"] if self.redo_steps else ""
