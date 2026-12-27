"""Thread safety and iterator life cycle of BinTableFile. The tests exercise the installed extension."""
import copy
import io
import os
import subprocess
import sys
import sysconfig
import tempfile
from collections import Counter
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event, Thread
from typing import IO, Callable, ContextManager, Iterator, List, Optional, Tuple, TypeVar
from unittest import TestCase, skipUnless

from bintablefile import BinTableFile, create_stream_opener

Opener = Callable[..., ContextManager[IO[bytes]]]
IntPair = Tuple[int, int]
Operation = Callable[[BinTableFile], object]
Reader = Callable[[BinTableFile], Iterator[IntPair]]
Result = TypeVar("Result")

COLUMNS = ("value", "negated")
RECORDS: List[IntPair] = [(value, -value) for value in range(10)]
RECORD_SIZE = 16  # two int columns
METADATA = {"source": "sensor"}
THREAD_TIMEOUT_SEC = 30
# How long a second thread gets to show that it does not wait for the lock. A correct table always consumes all of it.
BLOCKED_SEC = 0.1
READERS: List[Tuple[str, Reader]] = [("iteration", iter), ("slice", lambda table: table[0:len(RECORDS)])]

_GIL_PROBE = """
import sys
import msgpack
import numpy
import pandas
import pydantic.v1
import pyxtension
assert not sys._is_gil_enabled(), "A dependency enabled the GIL"
from bintablefile import BinTableFile
assert not sys._is_gil_enabled(), "bintablefile enabled the GIL"
"""


class _GatedReadFile:
    """A file whose reads wait at the gate."""

    __slots__ = ("_file", "_wait_at_gate")

    def __init__(self, file: IO[bytes], wait_at_gate: Callable[[], None]) -> None:
        self._file = file
        self._wait_at_gate = wait_at_gate

    def read(self, size: int = -1) -> bytes:
        self._wait_at_gate()
        return self._file.read(size)

    def seek(self, position: int, whence: int = io.SEEK_SET) -> int:
        return self._file.seek(position, whence)

    def tell(self) -> int:
        return self._file.tell()


class _GateOpener:
    """
    Blocks the first opening of the armed mode until release is set. The phase says where it blocks:
    before the file is opened ("open"), at its reads ("read") or before it is closed ("close").
    """

    __slots__ = ("_armed", "entered", "release", "progressed")

    def __init__(self) -> None:
        self._armed: Optional[Tuple[str, str]] = None
        self.entered = Event()
        self.release = Event()
        self.progressed = Event()  # another thread reached the opener or finished while the gate was closed

    def arm(self, mode: str, phase: str) -> None:
        self._armed = (mode, phase)

    def _wait_at_gate(self) -> None:
        self.entered.set()
        if not self.release.wait(THREAD_TIMEOUT_SEC):
            raise TimeoutError("The gate was never released")

    @contextmanager
    def __call__(self, fpath: Path, mode: str) -> Iterator[IO[bytes]]:
        if self.entered.is_set() and not self.release.is_set():
            self.progressed.set()
        phase = None
        if self._armed is not None and self._armed[0] == mode:
            phase, self._armed = self._armed[1], None
        if phase == "open":
            self._wait_at_gate()
        with open(fpath, mode) as file:
            yield _GatedReadFile(file, self._wait_at_gate) if phase == "read" else file
            if phase == "close":
                self._wait_at_gate()


class _ThreadedTestCase(TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="test_BTF_concurrency_")
        self.addCleanup(self._tmp_dir.cleanup)
        self.fpath = Path(self._tmp_dir.name) / "table.binary"

    def _start(self, operation: Callable[[], Result]) -> "Future[Result]":
        """Runs the operation on a daemon thread, so that a deadlock fails the test instead of hanging it."""
        future: "Future[Result]" = Future()

        def run() -> None:
            try:
                future.set_result(operation())
            except BaseException as error:
                future.set_exception(error)

        thread = Thread(target=run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, THREAD_TIMEOUT_SEC)
        return future

    def _make_table(
        self, records: List[IntPair] = RECORDS, opener: Opener = open, buf_size: int = 4 * RECORD_SIZE
    ) -> BinTableFile:
        self.fpath.unlink(missing_ok=True)
        table = BinTableFile(self.fpath, (int, int), COLUMNS, metadata=METADATA, opener=opener, buf_size=buf_size)
        table.extend(records)
        table.flush()
        return table


@skipUnless(sysconfig.get_config_var("Py_GIL_DISABLED"), "Requires a free-threaded CPython build")
class TestFreeThreadedImport(TestCase):
    def test_import_keeps_gil_disabled(self) -> None:
        env = {name: value for name, value in os.environ.items() if name != "PYTHON_GIL"}
        command = [sys.executable, "-W", "error::RuntimeWarning", "-c", _GIL_PROBE]

        with tempfile.TemporaryDirectory() as neutral_dir:
            probe = subprocess.run(command, cwd=neutral_dir, env=env, capture_output=True, text=True, timeout=60)

        self.assertEqual(probe.returncode, 0, probe.stderr)


class TestLocking(_ThreadedTestCase):
    """One thread is stopped inside the opener; a second one must wait for it."""

    def _make_gated_table(self, opener: _GateOpener) -> BinTableFile:
        """A table opened from the header alone, so that reading its metadata opens the file."""
        self._make_table(opener=opener)
        return BinTableFile(self.fpath, opener=opener, buf_size=4 * RECORD_SIZE)

    def _assert_second_waits(self, gate: _GateOpener, first: Callable[[], object], second: Callable[[], object]) -> None:
        started = Event()

        def run_second() -> None:
            started.set()
            try:
                second()
            finally:
                gate.progressed.set()

        first_done = self._start(first)
        first_done.add_done_callback(lambda _: gate.entered.set())  # don't wait for the gate if the operation failed before it
        try:
            self.assertTrue(gate.entered.wait(THREAD_TIMEOUT_SEC), "the first operation never reached the gate")
            if first_done.done():
                first_done.result()
                self.fail("the first operation ended without reaching the gate")
            second_done = self._start(run_second)
            self.assertTrue(started.wait(THREAD_TIMEOUT_SEC))
            self.assertFalse(gate.progressed.wait(BLOCKED_SEC), "the second thread did not wait for the lock")
        finally:
            gate.release.set()
        first_done.result(THREAD_TIMEOUT_SEC)
        second_done.result(THREAD_TIMEOUT_SEC)

    def test_every_operation_waits_while_a_flush_is_running(self) -> None:
        open_readers: List[Iterator[IntPair]] = []

        def prepare_next_block(read: Reader, consumed: int) -> Callable[[BinTableFile], Callable[[], object]]:
            def prepare(table: BinTableFile) -> Callable[[], object]:
                reader = read(table)
                open_readers.append(reader)
                for _ in range(consumed):
                    next(reader)
                return lambda: next(reader)

            return prepare

        def prepare_cached_metadata(table: BinTableFile) -> Callable[[], object]:
            _ = table.metadata
            return lambda: table.metadata

        operations: List[Tuple[str, Callable[[BinTableFile], Callable[[], object]]]] = [
            ("append", lambda table: lambda: table.append((100, -100))),
            ("flush", lambda table: table.flush),
            ("truncate", lambda table: lambda: table.truncate(100)),
            ("as_df", lambda table: table.as_df),
            ("len", lambda table: lambda: len(table)),
            ("index", lambda table: lambda: table[0]),
            ("metadata", lambda table: lambda: table.metadata),
            ("cached metadata", prepare_cached_metadata),
            ("copy", lambda table: lambda: copy.copy(table)),
            ("first iteration step", lambda table: lambda: next(iter(table))),
            ("first slice step", lambda table: lambda: next(table[0:2])),
            ("next iteration block", prepare_next_block(READERS[0][1], 4)),  # a block has 4 records
            ("next slice block", prepare_next_block(READERS[1][1], 5)),  # a block has 5 records
        ]
        for name, prepare in operations:
            with self.subTest(second=name):
                opener = _GateOpener()
                table = self._make_gated_table(opener)
                second = prepare(table)
                opener.arm("ab", "open")

                try:
                    self._assert_second_waits(opener, table.flush, second)
                finally:
                    while open_readers:  # Windows can't delete a file that a suspended reader keeps open
                        open_readers.pop().close()

    def test_append_waits_while_any_other_operation_is_inside_the_opener(self) -> None:
        operations: List[Tuple[str, str, Tuple[str, ...], Operation]] = [
            ("flush", "ab", ("open", "close"), lambda table: table.flush()),
            ("index", "rb", ("open", "close"), lambda table: table[0]),
            ("len", "rb", ("open", "close"), len),
            ("as_df", "rb", ("open", "close"), lambda table: table.as_df()),
            ("metadata", "rb", ("open", "close"), lambda table: table.metadata),
            ("truncate", "r+", ("open", "close"), lambda table: table.truncate(8)),
            ("iteration", "rb", ("open", "read"), lambda table: next(iter(table))),
            ("slice", "rb", ("open", "read"), lambda table: next(table[0:2])),
        ]
        for name, mode, phases, operation in operations:
            for phase in phases:
                with self.subTest(first=name, phase=phase):
                    opener = _GateOpener()
                    table = self._make_gated_table(opener)
                    opener.arm(mode, phase)

                    self._assert_second_waits(opener, lambda: operation(table), lambda: table.append((100, -100)))

    def test_record_appended_during_a_flush_is_kept(self) -> None:
        opener = _GateOpener()
        table = self._make_gated_table(opener)
        table.append((100, -100))
        opener.arm("ab", "close")

        self._assert_second_waits(opener, table.flush, lambda: table.append((101, -101)))
        table.flush()

        self.assertEqual(list(BinTableFile(self.fpath)), RECORDS + [(100, -100), (101, -101)])

    def test_second_metadata_reader_waits_and_gets_the_value(self) -> None:
        for phase in ("open", "read", "close"):
            with self.subTest(phase=phase):
                opener = _GateOpener()
                table = self._make_gated_table(opener)
                values = []
                opener.arm("rb", phase)

                def read_metadata() -> None:
                    values.append(table.metadata)

                self._assert_second_waits(opener, read_metadata, read_metadata)

                self.assertEqual(values, [METADATA, METADATA])


class TestConcurrentAppends(_ThreadedTestCase):
    def test_every_appended_record_is_stored_exactly_once(self) -> None:
        nr_writers, records_per_writer = 4, 200
        for name, opener in (("plain file", open), ("stream", create_stream_opener(io.BytesIO()))):
            with self.subTest(storage=name):
                self.fpath.unlink(missing_ok=True)
                table = BinTableFile(self.fpath, (int, int), COLUMNS, opener=opener, buf_size=2 * RECORD_SIZE)
                start = Barrier(nr_writers, timeout=THREAD_TIMEOUT_SEC)

                def append_records(writer_id: int) -> None:
                    start.wait()
                    for sequence in range(records_per_writer):
                        value = writer_id * records_per_writer + sequence
                        table.append((value, -value))

                writers = [self._start(lambda number=number: append_records(number)) for number in range(nr_writers)]
                for writer in writers:
                    writer.result(THREAD_TIMEOUT_SEC)
                table.flush()

                stored = Counter(BinTableFile(self.fpath, opener=opener))
                appended = range(nr_writers * records_per_writer)
                self.assertEqual(stored, Counter((value, -value) for value in appended))


class TestOverlappingReads(_ThreadedTestCase):
    def test_table_stays_usable_after_as_df(self) -> None:
        table = self._make_table()

        table.as_df()
        second_df = table.as_df()

        self.assertEqual(second_df["value"].tolist(), [value for value, _ in RECORDS])
        self.assertEqual(table[0], RECORDS[0])

    def test_table_stays_usable_after_an_abandoned_loop(self) -> None:
        for name, read in READERS:
            with self.subTest(reader=name):
                table = self._make_table()

                for _ in read(table):
                    break

                self.assertEqual(table[0], RECORDS[0])
                self.assertEqual(len(table), len(RECORDS))
                table.append((100, -100))
                table.flush()
                self.assertEqual(list(table), RECORDS + [(100, -100)])

    def test_two_readers_of_one_table_advance_independently(self) -> None:
        for name, opener in (("plain file", open), ("stream", create_stream_opener(io.BytesIO()))):
            with self.subTest(storage=name):
                table = self._make_table(opener=opener, buf_size=RECORD_SIZE)

                self.assertEqual(list(zip(table, table)), list(zip(RECORDS, RECORDS)))
                self.assertEqual(list(zip(table[0:10], table[3:10])), list(zip(RECORDS, RECORDS[3:])))

    def test_readers_on_several_threads_get_every_record(self) -> None:
        records = [(value, -value) for value in range(300)]
        for name, opener in (("plain file", open), ("stream", create_stream_opener(io.BytesIO()))):
            with self.subTest(storage=name):
                table = self._make_table(records=records, opener=opener, buf_size=RECORD_SIZE)
                start = Barrier(4, timeout=THREAD_TIMEOUT_SEC)

                def read_all() -> List[IntPair]:
                    start.wait()
                    return list(table)

                readers = [self._start(read_all) for _ in range(4)]

                for reader in readers:
                    self.assertEqual(reader.result(THREAD_TIMEOUT_SEC), records)

    def test_index_and_flush_during_iteration_leave_the_reader_in_place(self) -> None:
        temporary_file = tempfile.TemporaryFile()
        self.addCleanup(temporary_file.close)
        for stream_name, stream in (("BytesIO", io.BytesIO()), ("TemporaryFile", temporary_file)):
            for reader_name, read in READERS:
                with self.subTest(stream=stream_name, reader=reader_name):
                    stream.seek(0)
                    stream.truncate()
                    table = self._make_table(opener=create_stream_opener(stream), buf_size=RECORD_SIZE)
                    seen = []

                    for record in read(table):
                        seen.append(record)
                        self.assertEqual(table[0], RECORDS[0])
                        if len(seen) == 3:
                            table.append((100, -100))
                            table.flush()

                    self.assertEqual(seen[:len(RECORDS)], RECORDS)
                    self.assertIn(seen[len(RECORDS):], ([], [(100, -100)]))
                    self.assertEqual(list(table), RECORDS + [(100, -100)])


class TestTruncateDuringIteration(_ThreadedTestCase):
    def test_active_reader_raises_after_a_truncate(self) -> None:
        for name, read in READERS:
            with self.subTest(reader=name):
                table = self._make_table(buf_size=RECORD_SIZE)
                reader = read(table)
                next(reader)

                table.truncate(1)

                with self.assertRaises(RuntimeError):
                    list(reader)
                self.assertEqual(list(table), RECORDS[:1])

    def test_reader_started_after_a_truncate_returns_the_remaining_records(self) -> None:
        for name, read in READERS:
            with self.subTest(reader=name):
                table = self._make_table(buf_size=RECORD_SIZE)
                reader = read(table)

                table.truncate(3)

                self.assertEqual(list(reader), RECORDS[:3])

    def test_truncate_that_removes_nothing_leaves_the_reader_alone(self) -> None:
        for name, read in READERS:
            with self.subTest(reader=name):
                table = self._make_table(buf_size=RECORD_SIZE)
                reader = read(table)
                first = next(reader)

                table.truncate(len(RECORDS))

                self.assertEqual([first] + list(reader), RECORDS)


class TestShortMetadata(_ThreadedTestCase):
    def test_every_read_of_short_metadata_raises(self) -> None:
        self._make_table(records=[])
        os.truncate(self.fpath, self.fpath.stat().st_size - 1)
        table = BinTableFile(self.fpath, opener=open)

        for attempt in ("first", "second"):
            with self.subTest(attempt=attempt):
                with self.assertRaises(ValueError):
                    _ = table.metadata
