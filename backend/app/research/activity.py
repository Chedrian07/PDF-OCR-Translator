"""Cancel pending asyncio work from synchronous policy and document handlers."""

import asyncio
from threading import Lock


class Activity:
    def __init__(self):
        self.lock = Lock()
        self.pending = {}

    def track(self, doc, task: asyncio.Task):
        scope = (doc["document_id"], doc["epoch"], doc["revision_id"])
        with self.lock:
            self.pending[task] = scope
        task.add_done_callback(self._finished)

    def _finished(self, task):
        with self.lock:
            self.pending.pop(task, None)

    def interrupt(self, did, epoch, *, revision=None):
        """Only target work covered by the committed transition, never a later restore."""
        with self.lock:
            targets = [
                task
                for task, (document, started, source) in self.pending.items()
                if document == did
                and started <= epoch
                and (revision is None or source == revision)
            ]
        for task in targets:
            loop = task.get_loop()
            try:
                loop.call_soon_threadsafe(_cancel, task)
            except RuntimeError:
                if not loop.is_closed():
                    raise


def _cancel(task):
    if not task.done() and not task.cancelling():
        task.cancel()
