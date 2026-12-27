"""Where and how BinTableFile writes: plain files, streams, .gz and custom openers, failed writes and existing files."""
import gzip
import io
import tempfile
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import IO, Callable, ContextManager, Dict, Iterator, List, Optional, Tuple, Union
from unittest import TestCase

import numpy as np
import pandas as pd
from pyxtension import ValidateError

from bintablefile import BinTableFile, create_stream_opener, open_by_extension

Opener = Callable[..., ContextManager[IO[bytes]]]
IntPair = Tuple[int, int]
Metadata = Dict[str, str]

COLUMNS = ("value", "negated")
STORED: List[IntPair] = [(1, -1), (2, -2), (3, -3)]
PENDING: List[IntPair] = [(4, -4), (5, -5)]
METADATA: Metadata = {"source": "sensor"}

# Written by v2.2.5: two records of int, bool, float and Decimal columns with metadata
FILE_OF_V2_2_5 = (
    b"eSAMbin\x03\x1a\x00\x00\x00\x00\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff\x07\x00\x00\x00\x00\x00\x00\x00"
    b"\x16\x00\x00\x00\x00\x00\x00\x00\x0f\x00\x00\x00\x00\x00\x00\x00a,b,c,dint,bool,float,Decimal\x81\xa6source\xa6v2.2.5"
    b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\xf8?\x00\xa0\x85\xf5\x1e\x95\xb6\x01\x10"
    b"\xfe\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\xd0\xbf\x00\x00v\xa2\x87\xba\x9c\xfe\x14"
)


class _HalfWritingFile:
    """Writes every block in full except the failing one, which it writes by half before raising."""

    __slots__ = ("_file", "_writes_before_failure", "_error")

    def __init__(self, file: IO[bytes], failing_write: int, error: BaseException) -> None:
        self._file = file
        self._writes_before_failure = failing_write - 1
        self._error = error

    def write(self, data: bytes) -> int:
        if self._writes_before_failure:
            self._writes_before_failure -= 1
            return self._file.write(data)
        self._file.write(bytes(data[:len(data) // 2]))
        raise self._error

    def tell(self) -> int:
        return self._file.tell()

    def truncate(self, size: int) -> int:
        return self._file.truncate(size)


class _FailingOpener:
    """
    Fails once, at the first write-mode opening after arm(): at the opening itself ("open"), at the n-th write (an int)
    or while closing ("close"). With a failing undo, the next opening fails too.
    """

    __slots__ = ("_inner", "_failure", "_fails_undo", "_undo_pending", "error")

    def __init__(self, inner: Opener) -> None:
        self._inner = inner
        self._failure: Optional[Union[str, int]] = None
        self._fails_undo = False
        self._undo_pending = False
        self.error: BaseException = OSError("Simulated write failure")

    def arm(self, failure: Union[str, int], error: Optional[BaseException] = None, fails_undo: bool = False) -> None:
        self._failure = failure
        self._fails_undo = fails_undo
        if error is not None:
            self.error = error

    @contextmanager
    def __call__(self, fpath: Path, mode: str) -> Iterator[IO[bytes]]:
        if self._undo_pending:
            self._undo_pending = False
            raise OSError("Simulated undo failure")
        failure = None
        if mode in ("wb", "ab") and self._failure is not None:
            failure, self._failure = self._failure, None
            self._undo_pending = self._fails_undo
        if failure == "open":
            raise self.error
        with self._inner(fpath, mode=mode) as file:
            yield _HalfWritingFile(file, failure, self.error) if isinstance(failure, int) else file
        if failure == "close":
            raise self.error


class _ObjectStore:
    """An object storage opener: nothing exists on the local disk."""

    __slots__ = ("objects", "_read_error")

    def __init__(self, read_error: Callable[[str], Exception]) -> None:
        self.objects: Dict[str, bytes] = {}
        self._read_error = read_error

    @contextmanager
    def __call__(self, fpath: Path, mode: str) -> Iterator[IO[bytes]]:
        key = str(fpath)
        if mode == "rb":
            if key not in self.objects:
                raise self._read_error(key)
            yield io.BytesIO(self.objects[key])
            return
        buffer = io.BytesIO(b"" if mode == "wb" else self.objects[key])
        if mode == "ab":
            buffer.seek(0, io.SEEK_END)
        yield buffer
        self.objects[key] = buffer.getvalue()


class _WriteOnlyStore(_ObjectStore):
    """Reading is not supported at all."""

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__(io.UnsupportedOperation)

    @contextmanager
    def __call__(self, fpath: Path, mode: str) -> Iterator[IO[bytes]]:
        if mode == "rb":
            raise io.UnsupportedOperation("write-only storage")
        with super().__call__(fpath, mode) as file:
            yield file


class _Count(int):
    pass


class _Ratio(float):
    pass


class _Price(Decimal):
    pass


class _FileFailingAfterAnotherWriter:
    """Lets another writer finish first, then writes only the first written_bytes of its own data and raises."""

    __slots__ = ("_file", "_other_write", "_written_bytes")

    def __init__(self, file: IO[bytes], other_write: Callable[[], None], written_bytes: int) -> None:
        self._file = file
        self._other_write = other_write
        self._written_bytes = written_bytes

    def write(self, data: bytes) -> int:
        self._other_write()
        self._file.write(bytes(data[:self._written_bytes]))
        raise OSError("Simulated write failure")

    def tell(self) -> int:
        return self._file.tell()


class _InterleavedOpener:
    """A plain file opener; after arm(), the next append fails once another writer has appended to the same file."""

    __slots__ = ("_armed",)

    def __init__(self) -> None:
        self._armed: Optional[Tuple[Callable[[], None], int]] = None

    def arm(self, other_write: Callable[[], None], written_bytes: int) -> None:
        self._armed = (other_write, written_bytes)

    @contextmanager
    def __call__(self, fpath: Path, mode: str) -> Iterator[IO[bytes]]:
        with open(fpath, mode) as file:
            if mode == "ab" and self._armed is not None:
                (other_write, written_bytes), self._armed = self._armed, None
                yield _FileFailingAfterAnotherWriter(file, other_write, written_bytes)
            else:
                yield file


class _FileWithoutTell:
    __slots__ = ("_file",)

    def __init__(self, file: IO[bytes]) -> None:
        self._file = file

    def write(self, data: bytes) -> int:
        return self._file.write(data)


class _FileWithUnimplementedTell(_FileWithoutTell):
    __slots__ = ()

    def tell(self) -> int:
        raise NotImplementedError("This handle has no position")


def _make_write_wrapping_opener(write_handle: Callable[[IO[bytes]], _FileWithoutTell]) -> Opener:
    """A plain file opener whose handles for writing are wrapped in write_handle."""

    @contextmanager
    def open_file(fpath: Path, mode: str) -> Iterator[IO[bytes]]:
        with open(fpath, mode) as file:
            yield file if mode == "rb" else write_handle(file)

    return open_file


@contextmanager
def _open_write_only(fpath: Path, mode: str) -> Iterator[IO[bytes]]:
    if mode == "rb":
        raise io.UnsupportedOperation("write-only opener")
    with open(fpath, mode) as file:
        yield file


class _StorageTestCase(TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="test_BTF_storage_")
        self.addCleanup(self._tmp_dir.cleanup)
        self.dir = Path(self._tmp_dir.name)
        self.fpath = self.dir / "table.binary"

    @staticmethod
    def _make_table(fpath: Path, opener: Opener = open_by_extension, metadata: Optional[Metadata] = METADATA,
                    buf_size: int = 4096) -> BinTableFile:
        return BinTableFile(fpath, (int, int), COLUMNS, metadata=metadata, opener=opener, buf_size=buf_size)

    def _write(self, table: BinTableFile, records: List[IntPair]) -> None:
        table.extend(records)
        table.flush()

    @staticmethod
    def _read(fpath: Path, opener: Opener = open_by_extension) -> List[IntPair]:
        return list(BinTableFile(fpath, opener=opener))


class TestStreams(_StorageTestCase):
    def setUp(self) -> None:
        super().setUp()
        temporary_file = tempfile.TemporaryFile()
        self.addCleanup(temporary_file.close)
        self.streams: List[Tuple[str, IO[bytes]]] = [("BytesIO", io.BytesIO()), ("TemporaryFile", temporary_file)]

    def test_one_flush_to_a_stream_is_readable(self) -> None:
        for name, stream in self.streams:
            with self.subTest(stream=name):
                opener = create_stream_opener(stream)

                self._write(self._make_table(self.fpath, opener), STORED)

                self.assertEqual(self._read(self.fpath, opener), STORED)

    def test_second_flush_keeps_the_header_and_the_first_records(self) -> None:
        for name, stream in self.streams:
            with self.subTest(stream=name):
                opener = create_stream_opener(stream)
                table = self._make_table(self.fpath, opener)

                self._write(table, STORED)
                self._write(table, PENDING)

                self.assertEqual(self._read(self.fpath, opener), STORED + PENDING)
                self.assertEqual(BinTableFile(self.fpath, opener=opener).metadata, METADATA)

    def test_second_instance_appends_to_a_non_empty_stream(self) -> None:
        for name, stream in self.streams:
            with self.subTest(stream=name):
                opener = create_stream_opener(stream)
                self._write(self._make_table(self.fpath, opener), STORED)

                self._write(self._make_table(self.fpath, opener), PENDING)

                self.assertEqual(self._read(self.fpath, opener), STORED + PENDING)

    def test_local_path_does_not_decide_whether_the_stream_is_empty(self) -> None:
        unrelated_file = self.dir / "unrelated"
        unrelated_file.write_bytes(b"unrelated content")
        for name, fpath in (("current directory", Path("")), ("unrelated file", unrelated_file)):
            with self.subTest(fpath=name):
                opener = create_stream_opener(io.BytesIO())
                table = self._make_table(fpath, opener)

                self._write(table, STORED)
                self._write(table, PENDING)

                self.assertEqual(self._read(fpath, opener), STORED + PENDING)
        self.assertEqual(unrelated_file.read_bytes(), b"unrelated content")

    def test_second_instance_with_other_column_types_raises_and_leaves_the_stream_unchanged(self) -> None:
        for name, stream in self.streams:
            with self.subTest(stream=name):
                opener = create_stream_opener(stream)
                self._write(self._make_table(self.fpath, opener), STORED)
                stream.seek(0)
                content = stream.read()
                table = BinTableFile(self.fpath, record_format=(int, float), columns=COLUMNS, opener=opener)

                with self.assertRaises(ValueError):
                    self._write(table, [(6, 1.0)])

                stream.seek(0)
                self.assertEqual(stream.read(), content)


class TestExistingContent(_StorageTestCase):
    def test_empty_existing_file_gets_a_header(self) -> None:
        for name in ("table.binary", "table.gz"):
            with self.subTest(file=name):
                fpath = self.dir / name
                with open_by_extension(fpath, mode="wb"):
                    pass

                self._write(self._make_table(fpath), STORED)

                self.assertEqual(self._read(fpath), STORED)

    def test_second_instance_appends_to_an_existing_file(self) -> None:
        for name in ("table.binary", "table.gz"):
            with self.subTest(file=name):
                fpath = self.dir / name
                self._write(self._make_table(fpath), STORED)

                self._write(self._make_table(fpath), PENDING)

                self.assertEqual(self._read(fpath), STORED + PENDING)

    def test_opener_that_cannot_read_a_missing_object_creates_the_table(self) -> None:
        for name, store in (("write-only", _WriteOnlyStore()), ("KeyError", _ObjectStore(KeyError))):
            with self.subTest(opener=name):
                self._write(self._make_table(self.fpath, store), STORED)

                reader = _ObjectStore(KeyError)
                reader.objects.update(store.objects)
                self.assertEqual(self._read(self.fpath, reader), STORED)

    def test_second_flush_to_a_custom_opener_appends(self) -> None:
        for name, store in (("write-only", _WriteOnlyStore()), ("KeyError", _ObjectStore(KeyError))):
            with self.subTest(opener=name):
                table = self._make_table(self.fpath, store)

                self._write(table, STORED)
                self._write(table, PENDING)

                reader = _ObjectStore(KeyError)
                reader.objects.update(store.objects)
                self.assertEqual(self._read(self.fpath, reader), STORED + PENDING)

    def test_columns_of_builtin_subclasses_reopen_their_own_file(self) -> None:
        record_format, columns = (_Count, _Ratio, _Price), ("count", "ratio", "price")
        stored = [(1, 0.5, Decimal("1.25")), (-2, -1.5, Decimal("-3"))]
        added = (3, 2.5, Decimal("0.001"))
        writer = BinTableFile(self.fpath, record_format=record_format, columns=columns, metadata=METADATA)
        for record in stored:
            writer.append(record)
        writer.flush()
        reads: List[Tuple[str, Callable[[BinTableFile], object], object]] = [
            ("iteration", list, stored),
            ("index", lambda table: [table[0], table[-1]], stored),
        ]
        for name, read, expected in reads:
            with self.subTest(read=name):
                table = BinTableFile(self.fpath, record_format=record_format, columns=columns, metadata=METADATA)

                self.assertEqual(read(table), expected)
        with self.subTest(write="append and flush"):
            table = BinTableFile(self.fpath, record_format=record_format, columns=columns, metadata=METADATA)

            table.append(added)
            table.flush()

            self.assertEqual(list(table), stored + [added])

    def test_handle_without_a_position_can_append_repeatedly(self) -> None:
        for name, write_handle in (("no tell()", _FileWithoutTell), ("tell() not implemented", _FileWithUnimplementedTell)):
            with self.subTest(handle=name):
                self.fpath.unlink(missing_ok=True)
                table = self._make_table(self.fpath, _make_write_wrapping_opener(write_handle))

                for record in STORED:
                    self._write(table, [record])

                self.assertEqual(self._read(self.fpath), STORED)

    def test_file_emptied_from_outside_gets_a_header_again(self) -> None:
        fresh_path = self.dir / "fresh.binary"
        self._write(self._make_table(fresh_path), PENDING)
        table = self._make_table(self.fpath)
        self._write(table, STORED)
        self.fpath.write_bytes(b"")

        self._write(table, PENDING)

        self.assertEqual(self.fpath.read_bytes(), fresh_path.read_bytes())

    def test_constructor_of_an_explicit_table_opens_nothing(self) -> None:
        opened = []

        def record_opening(*args: object, **kwargs: object) -> ContextManager[IO[bytes]]:
            opened.append(args)
            return open(self.fpath, "rb")

        self._make_table(self.fpath, record_opening)

        self.assertEqual(opened, [])

    def test_save_df_table_accepts_append_and_truncate(self) -> None:
        BinTableFile.save_df(pd.DataFrame({"value": [1, 2, 3], "negated": [-1, -2, -3]}), self.fpath)
        table = BinTableFile(self.fpath, record_format=(np.int64, np.int64), columns=COLUMNS)

        self._write(table, PENDING)

        self.assertEqual(list(table), STORED + PENDING)
        table.truncate(2)
        self.assertEqual(list(table), STORED[:2])

    def test_file_written_by_v2_2_5_is_readable(self) -> None:
        self.fpath.write_bytes(FILE_OF_V2_2_5)

        table = BinTableFile(self.fpath)

        self.assertEqual(table.columns, ("a", "b", "c", "d"))
        self.assertEqual(table.metadata, {"source": "v2.2.5"})
        self.assertEqual(list(table), [(1, True, 1.5, Decimal("12.345")), (-2, False, -0.25, Decimal("-0.001"))])


class TestFailedWrite(_StorageTestCase):
    def _make_storage(self, kind: str) -> Tuple[Path, _FailingOpener, Callable[[], bytes]]:
        """A fresh storage of the given kind: its path, its opener and a function returning its raw content."""
        if kind == "stream":
            stream = io.BytesIO()
            return self.fpath, _FailingOpener(create_stream_opener(stream)), stream.getvalue
        fpath = self.dir / ("table.gz" if kind == "gz" else "table.binary")
        fpath.unlink(missing_ok=True)
        return fpath, _FailingOpener(open_by_extension), lambda: fpath.read_bytes() if fpath.exists() else b""

    def _assert_fails_then_retry_stores_once(
        self, kind: str, is_new: bool, failure: Union[str, int], error: BaseException
    ) -> None:
        fpath, opener, read_content = self._make_storage(kind)
        table = self._make_table(fpath, opener)
        stored = [] if is_new else STORED
        if not is_new:
            self._write(table, stored)
        content = read_content()
        table.extend(PENDING)
        opener.arm(failure, error)

        with self.assertRaises(type(error)) as raised:
            table.flush()

        self.assertIs(raised.exception, error)
        if kind != "gz":
            self.assertEqual(read_content(), content)
        elif is_new and failure != "open":
            self.assertEqual(gzip.decompress(read_content()), b"")
        table.flush()
        self.assertEqual(self._read(fpath, opener), stored + PENDING)
        self.assertEqual(BinTableFile(fpath, opener=opener).metadata, METADATA)

    def test_retry_after_a_failure_stores_every_record_once(self) -> None:
        # A new table writes header, metadata and records; an append writes the records only
        cases = [(kind, True, failure) for kind in ("plain", "stream", "gz") for failure in ("open", 1, 3, "close")]
        cases += [(kind, False, failure) for kind in ("plain", "stream") for failure in ("open", 1, "close")]
        cases += [("gz", False, "open")]
        for kind, is_new, failure in cases:
            with self.subTest(storage=kind, new=is_new, failure=failure):
                self._assert_fails_then_retry_stores_once(kind, is_new, failure, OSError("Simulated write failure"))

    def test_retry_with_a_write_only_opener_writes_one_header(self) -> None:
        fresh_path = self.dir / "fresh.binary"
        self._write(self._make_table(fresh_path), PENDING)
        for failure in ("open", 1, 3, "close"):  # a new table writes header, metadata and records
            with self.subTest(failure=failure):
                self.fpath.unlink(missing_ok=True)
                opener = _FailingOpener(_open_write_only)
                table = self._make_table(self.fpath, opener)
                table.extend(PENDING)
                opener.arm(failure)
                with self.assertRaises(OSError):
                    table.flush()

                table.flush()

                self.assertEqual(self.fpath.read_bytes(), fresh_path.read_bytes())

    def test_failed_append_keeps_the_records_of_another_writer(self) -> None:
        other_records = [(10, -10), (11, -11)]
        own_records = [(20, -20), (21, -21), (22, -22)]
        for written_bytes in (0, 24, 48):  # nothing, one record and a half, every record
            with self.subTest(written_bytes=written_bytes):
                self.fpath.unlink(missing_ok=True)
                opener = _InterleavedOpener()
                table = self._make_table(self.fpath, opener)
                self._write(table, STORED)
                other_table = self._make_table(self.fpath)
                after_other: List[bytes] = []

                def write_from_other_table() -> None:
                    self._write(other_table, other_records)
                    after_other.append(self.fpath.read_bytes())

                opener.arm(write_from_other_table, written_bytes)
                table.extend(own_records)

                with self.assertRaises(OSError):
                    table.flush()

                content = self.fpath.read_bytes()
                self.assertEqual(content[:len(after_other[0])], after_other[0])
                try:
                    table.flush()
                except IOError:
                    self.assertEqual(self.fpath.read_bytes(), content)
                else:
                    self.assertEqual(self._read(self.fpath), STORED + other_records + own_records)

    def test_interrupted_write_is_undone(self) -> None:
        for is_new in (True, False):
            with self.subTest(new=is_new):
                self._assert_fails_then_retry_stores_once("plain", is_new, 1, KeyboardInterrupt())

    def test_flush_raises_io_error_when_the_failed_write_cannot_be_undone(self) -> None:
        cases = [("gz", 1, False), ("gz", "close", False), ("plain", 1, True), ("stream", 1, True)]
        for kind, failure, fails_undo in cases:
            with self.subTest(storage=kind, failure=failure):
                fpath, opener, read_content = self._make_storage(kind)
                table = self._make_table(fpath, opener)
                self._write(table, STORED)
                table.extend(PENDING)
                opener.arm(failure, fails_undo=fails_undo)
                with self.assertRaises(OSError) as raised:
                    table.flush()
                self.assertIs(raised.exception, opener.error)
                content = read_content()

                for attempt in ("first retry", "second retry"):
                    with self.assertRaises(IOError, msg=attempt) as retried:
                        table.flush()
                    self.assertIsNot(retried.exception, opener.error)
                    self.assertEqual(read_content(), content)

    def test_flush_refuses_to_append_after_a_partial_record(self) -> None:
        for kind in ("plain", "stream"):
            for is_writer in (True, False):
                with self.subTest(storage=kind, table_wrote_the_file=is_writer):
                    fpath, opener, read_content = self._make_storage(kind)
                    table = self._make_table(fpath, opener)
                    self._write(table, STORED)
                    with opener(fpath, mode="ab") as file:
                        file.write(b"\x01")
                    content = read_content()
                    if not is_writer:
                        table = self._make_table(fpath, opener)
                    table.extend(PENDING)

                    with self.assertRaisesRegex(IOError, "corrupted"):
                        table.flush()

                    self.assertEqual(read_content(), content)

    def test_flush_refuses_to_append_to_a_file_cut_inside_the_header(self) -> None:
        table = self._make_table(self.fpath)
        self._write(table, [])
        content = self.fpath.read_bytes()[:-1]
        self.fpath.write_bytes(content)
        table.extend(PENDING)

        with self.assertRaisesRegex(IOError, "corrupted"):
            table.flush()

        self.assertEqual(self.fpath.read_bytes(), content)

    def test_append_that_raises_does_not_keep_the_record(self) -> None:
        for kind, is_new in (("plain", True), ("plain", False), ("stream", True), ("stream", False), ("gz", True)):
            with self.subTest(storage=kind, new=is_new):
                fpath, opener, _ = self._make_storage(kind)
                table = self._make_table(fpath, opener, buf_size=32)  # two records
                stored = [] if is_new else STORED[:2]
                for record in stored:
                    table.append(record)
                table.append(PENDING[0])
                opener.arm(1)
                with self.assertRaises(OSError):
                    table.append(PENDING[1])

                table.append(PENDING[1])
                table.flush()

                self.assertEqual(self._read(fpath, opener), stored + PENDING)


class TestDeletedFile(_StorageTestCase):
    def test_flush_of_a_header_opened_table_does_not_create_the_file(self) -> None:
        self._write(self._make_table(self.fpath), STORED)
        table = BinTableFile(self.fpath)
        self.fpath.unlink()
        table.extend(PENDING)

        for attempt in ("first", "retry"):
            with self.subTest(attempt=attempt):
                with self.assertRaises(ValidateError):
                    table.flush()

                self.assertFalse(self.fpath.exists())

    def test_flush_after_the_metadata_was_read_recreates_the_exact_file(self) -> None:
        self._write(self._make_table(self.fpath), PENDING)
        expected_content = self.fpath.read_bytes()
        self.fpath.unlink()
        self._write(self._make_table(self.fpath), STORED)
        table = BinTableFile(self.fpath)
        self.assertEqual(table.metadata, METADATA)
        self.fpath.unlink()

        self._write(table, PENDING)

        self.assertEqual(self.fpath.read_bytes(), expected_content)


class TestStoredHeaderDiffers(_StorageTestCase):
    """An explicit table on a file whose header has another length than the one the arguments describe."""

    OTHER_METADATA: Tuple[Optional[Metadata], ...] = (None, {"source": "a much longer description of the sensor"})

    def _make_stored_file(self) -> None:
        self.fpath.unlink(missing_ok=True)
        self._write(self._make_table(self.fpath), STORED)

    def test_first_read_skips_the_stored_metadata(self) -> None:
        reads: List[Tuple[str, Callable[[BinTableFile], object], object]] = [
            ("len", len, 3),
            ("first index", lambda table: table[0], STORED[0]),
            ("last index", lambda table: table[-1], STORED[-1]),
            ("iteration", list, STORED),
            ("slice", lambda table: list(table[1:]), STORED[1:]),
            ("as_df", lambda table: table.as_df()["value"].tolist(), [1, 2, 3]),
        ]
        self._make_stored_file()
        for metadata in self.OTHER_METADATA:
            for name, read, expected in reads:
                with self.subTest(metadata=metadata, read=name):
                    table = self._make_table(self.fpath, metadata=metadata)

                    self.assertEqual(read(table), expected)

    def test_first_write_keeps_the_stored_records(self) -> None:
        for metadata in self.OTHER_METADATA:
            with self.subTest(metadata=metadata, write="flush"):
                self._make_stored_file()

                self._write(self._make_table(self.fpath, metadata=metadata), PENDING)

                self.assertEqual(self._read(self.fpath), STORED + PENDING)
                self.assertEqual(BinTableFile(self.fpath).metadata, METADATA)
            with self.subTest(metadata=metadata, write="truncate"):
                self._make_stored_file()

                self._make_table(self.fpath, metadata=metadata).truncate(2)

                self.assertEqual(self._read(self.fpath), STORED[:2])

    def test_int_and_int64_columns_are_interchangeable(self) -> None:
        self._make_stored_file()
        table = BinTableFile(self.fpath, record_format=(np.int64, int), columns=COLUMNS)

        self._write(table, PENDING)

        self.assertEqual(list(table), STORED + PENDING)
        self.assertEqual(self._read(self.fpath), STORED + PENDING)

    def test_save_df_table_opened_with_int_columns_accepts_append_and_truncate(self) -> None:
        # save_df stores "int64" as the type name, so its header is longer than the one built for int columns
        BinTableFile.save_df(pd.DataFrame({"value": [1, 2, 3], "negated": [-1, -2, -3]}), self.fpath)
        table = self._make_table(self.fpath, metadata=None)

        self._write(table, PENDING)

        self.assertEqual(list(table), STORED + PENDING)
        table.truncate(2)
        self.assertEqual(list(table), STORED[:2])

    def test_other_column_types_raise_and_leave_the_file_unchanged(self) -> None:
        cases = [("int,int as int,float", (int, int), STORED, (int, float), (6, 1.0)),
                 ("Decimal as int,int8", (Decimal,), [(Decimal("1.5"),)], (int, np.int8), (6, 1))]
        for name, stored_types, records, explicit_types, record in cases:
            self.fpath.unlink(missing_ok=True)
            writer = BinTableFile(self.fpath, record_format=stored_types, columns=COLUMNS[:len(stored_types)])
            for stored_record in records:
                writer.append(stored_record)
            writer.flush()
            content = self.fpath.read_bytes()
            operations: List[Tuple[str, Callable[[BinTableFile], object]]] = [
                ("len", len),
                ("index", lambda table: table[0]),
                ("iteration", list),
                ("slice", lambda table: list(table[0:1])),
                ("as_df", lambda table: table.as_df()),
                ("flush", lambda table: self._write(table, [record])),
                ("truncate", lambda table: table.truncate(0)),
            ]
            for operation_name, operation in operations:
                with self.subTest(columns=name, operation=operation_name):
                    table = BinTableFile(self.fpath, record_format=explicit_types, columns=("first", "second"))

                    with self.assertRaises(ValueError):
                        operation(table)

                    self.assertEqual(self.fpath.read_bytes(), content)
