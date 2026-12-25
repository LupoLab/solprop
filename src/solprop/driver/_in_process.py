# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Serve a source adapter in solprop's own process, through the worker's codec (SEP 64).

:class:`InProcessChannel` stands where the binding holds a worker
(``solprop.driver._source_worker.Worker``): the same adapter protocol, every request and
reply encoded to the protocol's bytes and decoded again, but no process. The atom so
sees what a worker's would, and cannot reach solprop's arrays. It cannot be killed: a
stop takes effect between calls, which its owner polls for.
"""

import io
from collections.abc import Callable, Mapping
from typing import cast

from solprop.driver._source_worker import (
    CONTROL_LIMIT,
    Adapter,
    RemoteError,
    WorkerError,
    error_report,
    read_message,
    write_message,
)

__all__ = ["InProcessChannel"]


class InProcessChannel:
    """A worker's request protocol, its adapter served in this process.

    As a worker, it is never used again after a failure or an interruption; its owner
    makes another.

    - ``make``: builds the adapter; what it raises is reported as a worker's failed
      start is.
    - ``limit``: the bound on any frame either way, bytes.
    """

    def __init__(self, make: Callable[[], Adapter], limit: int = CONTROL_LIMIT) -> None:
        self._limit = limit
        self._closed = False
        try:
            self._adapter = make()
            identity = self._round_trip(self._adapter.identity())
        except Exception as error:
            raise _remote(error, None) from error
        self.identity = cast("Mapping[str, object]", identity)

    def _round_trip(
        self,
        value: object,
        computed: Callable[[object], Mapping[str, object]] | None = None,
    ) -> object:
        """Return `value` as the other end of a pipe would read it."""
        buffer = io.BytesIO()
        write_message(buffer.write, "reply", value, computed)
        buffer.seek(0)
        message = read_message(buffer.read, self._limit)
        assert message is not None
        return message[1]

    def request(self, kind: str, value: object = None) -> object:
        """Serve one request and return the adapter's reply."""
        if self._closed:
            msg = "the source worker is not running"
            raise WorkerError(msg)
        try:
            sent = self._round_trip(value)
            try:
                reply = self._adapter.handle(kind, sent)
            except Exception as error:
                raise _remote(error, self._adapter) from error
            return self._round_trip(reply, self._adapter.computed)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Release the adapter; repeated calls are harmless."""
        if not self._closed:
            self._closed = True
            self._adapter.close()

    def kill(self) -> None:
        """Release the adapter: there is no process to kill."""
        self.close()

    @property
    def alive(self) -> bool:
        """Whether the channel may take a request."""
        return not self._closed


def _remote(error: Exception, adapter: Adapter | None) -> RemoteError:
    """Return an adapter's exception as a worker would have reported it."""
    report = error_report(error, adapter)
    return RemoteError(
        report["type"], report["message"], report["classification"], report["traceback"]
    )
