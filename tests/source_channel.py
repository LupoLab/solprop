# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Serve the TDSE binding's provider in this process, through the worker's codec.

The binding talks to its provider through a worker process (SEP 49 section 6.5). Tests
whose fake providers are built and altered in the test itself serve them here instead,
on the in-process channel a law runs on (SEP 64): the same adapter, every request and
reply encoded to the protocol's bytes and decoded again, but no process. The worker
itself is tested with an importable provider in ``tests/driver/test_source_worker.py``.
"""

from solprop.driver import _pyroraptor, tdse
from solprop.driver._in_process import InProcessChannel


class InProcessWorker(InProcessChannel):
    """An in-process channel that remembers what it was asked."""

    def __init__(self, make=_pyroraptor.make_adapter):
        self.requests = []
        # The fakes return more than a prepared shape's bound admits.
        super().__init__(make, 1 << 34)

    def request(self, kind, value=None):
        if self.alive:
            self.requests.append(kind)
        return super().request(kind, value)

    @property
    def closed(self):
        return not self.alive


def in_process(monkeypatch):
    """Make the binding serve its provider in this process; return the workers made."""
    workers = []

    def open_provider(**options):
        del options
        worker = InProcessWorker()
        workers.append(worker)
        return worker

    monkeypatch.setattr(tdse, "_open_provider", open_provider)
    return workers


def install(monkeypatch, provider):
    """Serve `provider` as the binding's provider, in this process; return it."""
    monkeypatch.setattr(_pyroraptor, "_load_provider", lambda: provider)
    in_process(monkeypatch)
    return provider
