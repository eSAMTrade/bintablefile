"""Indexing, slicing, truncation, sequence behaviour, buffer sizes and decoding of BinTableFile."""
import copy
import gc
import os
import pickle
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from decimal import Decimal, localcontext
from pathlib import Path
from typing import IO, Callable, Dict, Iterator, List, Optional, Tuple
from unittest import TestCase, skipUnless

import numpy as np
import pandas as pd

from bintablefile import BinTableFile

IntPair = Tuple[int, int]
Metadata = Dict[str, str]

COLUMNS = ("value", "negated")
RECORDS: List[IntPair] = [(value, -value) for value in range(7)]
RECORD_SIZE = 16  # two int columns
METADATA: Metadata = {"source": "sensor"}
MAX_IO_CALLS = 200  # far above what a few records need; a loop that makes no progress reaches it at once
RESIDENT_MEMORY = Path("/proc/self/statm")


class _LimitedIoFile:
    """
    Raises after MAX_IO_CALLS reads and writes, so that an endless loop fails instead of hanging the suite.
    A thread with a timeout can't do that: a compiled loop doesn't release the GIL.
    """

    __slots__ = ("_file", "_calls")

    def __init__(self, file: IO[bytes]) -> None:
        self._file = file
        self._calls = 0

    def _count_call(self) -> None:
        self._calls += 1
        if self._calls > MAX_IO_CALLS:
            raise RuntimeError("The operation does not end")

    def read(self, size: int = -1) -> bytes:
        self._count_call()
        return self._file.read(size)

    def write(self, data: bytes) -> int:
        self._count_call()
        return self._file.write(data)

    def seek(self, position: int, whence: int = 0) -> int:
        return self._file.seek(position, whence)

    def tell(self) -> int:
        return self._file.tell()

    def flush(self) -> None:
        self._file.flush()


@contextmanager
def _open_with_limited_io(fpath: Path, mode: str) -> Iterator[_LimitedIoFile]:
    with open(fpath, mode) as file:
        yield _LimitedIoFile(file)


class _RecordsTestCase(TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="test_BTF_records_")
        self.addCleanup(self._tmp_dir.cleanup)
        self.fpath = Path(self._tmp_dir.name) / "table.binary"

    def _make_table(self, records: List[IntPair] = RECORDS, metadata: Optional[Metadata] = None,
                    buf_size: int = 2 * RECORD_SIZE) -> BinTableFile:
        self.fpath.unlink(missing_ok=True)
        table = BinTableFile(self.fpath, record_format=(int, int), columns=COLUMNS, metadata=metadata, buf_size=buf_size)
        for record in records:
            table.append(record)
        table.flush()
        return table

    def _read_stored(self) -> List[IntPair]:
        return list(BinTableFile(self.fpath))


class TestMetadataOffsets(_RecordsTestCase):
    def test_reads_return_the_stored_records_with_and_without_metadata(self) -> None:
        for metadata in (None, METADATA):
            self._make_table(metadata=metadata)
            tables = (("explicit", BinTableFile(self.fpath, record_format=(int, int), columns=COLUMNS, metadata=metadata)),
                      ("from header", BinTableFile(self.fpath)))
            for opened, table in tables:
                with self.subTest(metadata=metadata, opened=opened):
                    self.assertEqual([table[i] for i in range(len(RECORDS))], RECORDS)
                    self.assertEqual(table[-1], RECORDS[-1])
                    self.assertEqual(list(table[1:4]), RECORDS[1:4])
                    self.assertEqual(list(table[-2:]), RECORDS[-2:])
                    self.assertEqual(len(table), len(RECORDS))
                    self.assertEqual(list(table), RECORDS)
                    self.assertEqual(table.as_df()["negated"].tolist(), [negated for _, negated in RECORDS])

    def test_save_df_table_with_metadata_reads_by_index_and_slice(self) -> None:
        BinTableFile.save_df(pd.DataFrame(RECORDS, columns=list(COLUMNS)), self.fpath, metadata=METADATA)
        table = BinTableFile(self.fpath)

        self.assertEqual([table[i] for i in range(len(RECORDS))], RECORDS)
        self.assertEqual(table[-1], RECORDS[-1])
        for part in (slice(None), slice(1, 4), slice(-2, None), slice(1, None, 2)):
            with self.subTest(part=part):
                self.assertEqual(list(table[part]), RECORDS[part])

    def test_truncate_keeps_the_first_records_with_and_without_metadata(self) -> None:
        for metadata in (None, METADATA):
            with self.subTest(metadata=metadata):
                table = self._make_table(metadata=metadata)

                table.truncate(3)

                self.assertEqual(self._read_stored(), RECORDS[:3])
                self.assertEqual(BinTableFile(self.fpath).metadata, metadata)


class TestIndex(_RecordsTestCase):
    def test_index_inside_the_table_returns_that_record(self) -> None:
        table = self._make_table()
        for index in (0, len(RECORDS) - 1, -1, -len(RECORDS)):
            with self.subTest(index=index):
                self.assertEqual(table[index], RECORDS[index])

    def test_index_outside_the_table_raises_index_error(self) -> None:
        for records, indexes in ((RECORDS, (len(RECORDS), -len(RECORDS) - 1, -len(RECORDS) - 2, 10 ** 10)), ([], (0, -1))):
            for metadata in (None, METADATA):
                table = self._make_table(records=records, metadata=metadata)
                for index in indexes:
                    with self.subTest(records=len(records), metadata=metadata, index=index):
                        with self.assertRaises(IndexError):
                            _ = table[index]

    def test_narrow_numpy_index_does_not_overflow(self) -> None:
        records = [(value, -value) for value in range(120)]
        table = self._make_table(records=records, buf_size=4096)
        for index in (np.int8(100), np.int8(-100)):
            with self.subTest(index=index):
                self.assertEqual(table[index], records[int(index)])

    def test_non_integer_index_raises_type_error(self) -> None:
        table = self._make_table()

        with self.assertRaises(TypeError):
            _ = table[1.0]

    def test_partial_last_record_raises_io_error(self) -> None:
        table = self._make_table()
        with open(self.fpath, "ab") as file:
            file.write(b"\x01")

        with self.assertRaisesRegex(IOError, "corrupted"):
            _ = table[len(RECORDS)]


class TestSlice(_RecordsTestCase):
    BOUNDS = (None, -10, -len(RECORDS), -3, -1, 0, 2, len(RECORDS), len(RECORDS) + 3)

    def test_slice_matches_the_same_slice_of_a_list(self) -> None:
        for metadata in (None, METADATA):
            table = self._make_table(metadata=metadata)
            for start in self.BOUNDS:
                for stop in self.BOUNDS:
                    for step in (None, 1, 2, 3):
                        with self.subTest(metadata=metadata, start=start, stop=stop, step=step):
                            self.assertEqual(list(table[start:stop:step]), RECORDS[start:stop:step])

    def test_step_below_one_raises_value_error(self) -> None:
        table = self._make_table()
        for step in (0, -1, -2):
            with self.subTest(step=step):
                with self.assertRaises(ValueError):
                    list(table[::step])

    def test_huge_bounds_are_clamped_to_the_table(self) -> None:
        table = self._make_table()
        for bounds in (slice(0, 10 ** 10), slice(-10 ** 10, None), slice(None, 10 ** 18)):
            with self.subTest(bounds=bounds):
                self.assertEqual(list(table[bounds]), RECORDS)

    def test_empty_slice_is_empty(self) -> None:
        table = self._make_table()

        self.assertEqual(list(table[5:5]), [])


class TestTruncate(_RecordsTestCase):
    def test_negative_count_raises_and_leaves_the_file_unchanged(self) -> None:
        for metadata in (None, METADATA):
            with self.subTest(metadata=metadata):
                table = self._make_table(metadata=metadata)
                content = self.fpath.read_bytes()

                with self.assertRaises(ValueError):
                    table.truncate(-1)

                self.assertEqual(self.fpath.read_bytes(), content)

    def test_count_of_at_least_the_length_leaves_the_file_unchanged(self) -> None:
        table = self._make_table()
        content = self.fpath.read_bytes()
        for count in (len(RECORDS), len(RECORDS) + 1):
            with self.subTest(count=count):
                table.truncate(count)

                self.assertEqual(self.fpath.read_bytes(), content)

    def test_zero_removes_every_record(self) -> None:
        table = self._make_table(metadata=METADATA)

        table.truncate(0)

        self.assertEqual(self._read_stored(), [])
        self.assertEqual(BinTableFile(self.fpath).metadata, METADATA)

    def test_non_integer_count_raises_type_error(self) -> None:
        table = self._make_table()

        with self.assertRaises(TypeError):
            table.truncate(2.0)


class TestSequence(_RecordsTestCase):
    def test_search_operations_read_the_stored_records(self) -> None:
        table = self._make_table()

        self.assertIsInstance(table, Sequence)
        self.assertNotIsInstance(table, list)
        self.assertIn(RECORDS[3], table)
        self.assertNotIn((3, 3), table)
        self.assertEqual(table.count(RECORDS[3]), 1)
        self.assertEqual(table.index(RECORDS[3]), 3)
        with self.assertRaises(ValueError):
            table.index((3, 3))
        self.assertEqual(list(reversed(table)), RECORDS[::-1])
        self.assertNotEqual(table, [])

    def test_list_operators_raise_type_error(self) -> None:
        table = self._make_table()
        operations: List[Tuple[str, Callable[[], object]]] = [
            ("list + table", lambda: [(0, 0)] + table),
            ("table + list", lambda: table + [(0, 0)]),
            ("table * 2", lambda: table * 2),
            ("table < list", lambda: table < [(0, 0)]),
        ]
        for name, operation in operations:
            with self.subTest(operation=name):
                with self.assertRaises(TypeError):
                    operation()

    def test_list_mutators_do_not_exist(self) -> None:
        table = self._make_table()
        for name in ("insert", "pop", "remove", "clear", "sort", "reverse", "copy"):
            with self.subTest(method=name):
                self.assertFalse(hasattr(table, name))

    def test_list_can_be_extended_with_a_table(self) -> None:
        table = self._make_table()
        collected = [(100, -100)]
        same_list = collected

        collected += table

        self.assertIs(collected, same_list)
        self.assertEqual(collected, [(100, -100)] + RECORDS)

    def test_in_place_add_appends_to_the_same_table(self) -> None:
        table = self._make_table()
        same_table = table

        table += [(100, -100)]
        table.flush()

        self.assertIs(table, same_table)
        self.assertEqual(self._read_stored(), RECORDS + [(100, -100)])

    def test_extending_a_table_with_itself_doubles_it(self) -> None:
        for buf_size in (RECORD_SIZE, 100 * RECORD_SIZE):
            with self.subTest(buf_size=buf_size):
                self._make_table()
                table = BinTableFile(self.fpath, opener=_open_with_limited_io, buf_size=buf_size)

                table.extend(table)
                table.flush()

                self.assertEqual(self._read_stored(), RECORDS + RECORDS)

    def test_extend_keeps_the_records_accepted_before_an_error(self) -> None:
        table = self._make_table(records=[])

        with self.assertRaises(ValueError):
            table.extend([(1, -1), (2, -2), ("three", -3)])
        table.flush()

        self.assertEqual(self._read_stored(), [(1, -1), (2, -2)])


class TestBufferSize(_RecordsTestCase):
    def test_any_buffer_size_writes_and_reads_every_record(self) -> None:
        for buf_size in (0, 1, -RECORD_SIZE, RECORD_SIZE):
            with self.subTest(buf_size=buf_size):
                self._make_table(buf_size=buf_size)
                table = BinTableFile(self.fpath, opener=_open_with_limited_io, buf_size=buf_size)

                self.assertEqual(list(table), RECORDS)
                self.assertEqual(list(table[1:]), RECORDS[1:])

    def test_save_df_rejects_a_buffer_size_below_one(self) -> None:
        df = pd.DataFrame({"value": [1, 2, 3]})
        for buf_size in (0, -1):
            with self.subTest(buf_size=buf_size):
                with self.assertRaises(ValueError):
                    BinTableFile.save_df(df, self.fpath, opener=_open_with_limited_io, buf_size=buf_size)

    def test_save_df_writes_every_row_with_a_buffer_of_one_record(self) -> None:
        df = pd.DataFrame({"value": [1, 2, 3]})

        BinTableFile.save_df(df, self.fpath, buf_size=1)

        self.assertEqual(self._read_stored(), [(1,), (2,), (3,)])


class TestDecoding(_RecordsTestCase):
    @skipUnless(RESIDENT_MEMORY.exists(), "Reads the resident memory size from /proc")
    def test_repeated_as_df_does_not_accumulate_memory(self) -> None:
        nr_records, repeats = 100_000, 100  # an unreleased 800 kB buffer per call adds up to 80 MB
        BinTableFile.save_df(pd.DataFrame({"value": np.arange(nr_records)}), self.fpath)
        for _ in range(5):
            BinTableFile(self.fpath).as_df()
        gc.collect()
        before = int(RESIDENT_MEMORY.read_text().split()[1])

        for _ in range(repeats):
            BinTableFile(self.fpath).as_df()  # a new table each time, so that only the memory is under test
        gc.collect()

        grown_bytes = (int(RESIDENT_MEMORY.read_text().split()[1]) - before) * os.sysconf("SC_PAGE_SIZE")
        self.assertLess(grown_bytes, 30_000_000)

    def test_as_df_of_an_empty_table_is_empty(self) -> None:
        table = self._make_table(records=[])

        df = table.as_df()

        self.assertEqual(list(df.columns), list(COLUMNS))
        self.assertEqual(len(df), 0)

    def test_as_df_with_duplicate_columns_raises(self) -> None:
        table = BinTableFile(self.fpath, record_format=(int, int), columns=("a", "a"))
        table.append((1, 2))
        table.flush()

        with self.assertRaises(ValueError):
            table.as_df()


class TestDecimalPrecision(_RecordsTestCase):
    VALUES = [Decimal("1234567.89012345678"), Decimal("-0.000123456789012345678"), Decimal("0")]

    def _make_decimal_table(self, values: List[Decimal]) -> None:
        table = BinTableFile(self.fpath, record_format=(Decimal,), columns=("price",))
        for value in values:
            table.append((value,))
        table.flush()

    def _read_prices(self) -> List[Decimal]:
        table = BinTableFile(self.fpath)
        return [price for (price,) in table]

    def test_low_context_precision_on_write_does_not_round_the_stored_value(self) -> None:
        with localcontext() as context:
            context.prec = 6
            self._make_decimal_table(self.VALUES)

        self.assertEqual(self._read_prices(), self.VALUES)

    def test_low_context_precision_on_read_does_not_round_the_value(self) -> None:
        self._make_decimal_table(self.VALUES)

        with localcontext() as context:
            context.prec = 6
            prices = self._read_prices()
            first_price = BinTableFile(self.fpath)[0]

        self.assertEqual(prices, self.VALUES)
        self.assertEqual(first_price, (self.VALUES[0],))

    def test_thirty_digit_value_is_rounded_once_to_18_digits(self) -> None:
        # Rounding to the default 28 digits first turns the tail into ...677.5, which then rounds up to ...678
        self._make_decimal_table([Decimal("123456789012345677.499999999999")])

        self.assertEqual(self._read_prices(), [Decimal("123456789012345677")])


class TestCopy(_RecordsTestCase):
    def _make_limited_table(self, records: List[IntPair], buf_size: int) -> BinTableFile:
        """A copy that reads the records while appending them to the same file never ends without the I/O limit."""
        self._make_table(records=records, metadata=METADATA)
        return BinTableFile(self.fpath, opener=_open_with_limited_io, buf_size=buf_size)

    def test_copy_leaves_pending_records_with_the_original(self) -> None:
        for name, make_copy in (("copy", copy.copy), ("deepcopy", copy.deepcopy)):
            with self.subTest(how=name):
                table = self._make_limited_table(RECORDS[:3], buf_size=100 * RECORD_SIZE)
                table.append(RECORDS[3])

                duplicate = make_copy(table)
                duplicate.append(RECORDS[4])
                table.flush()
                duplicate.flush()

                self.assertEqual(self._read_stored(), RECORDS[:5])

    def test_copy_of_a_stored_table_reads_the_same_records(self) -> None:
        table = self._make_limited_table(RECORDS, buf_size=2 * RECORD_SIZE)
        _ = table.as_named_tuple(RECORDS[0])
        for name, make_copy in (("copy", copy.copy), ("deepcopy", copy.deepcopy), ("pickle", self._pickle_round_trip)):
            with self.subTest(how=name):
                duplicate = make_copy(table)

                self.assertEqual(list(duplicate), RECORDS)
                self.assertEqual(duplicate.metadata, METADATA)
                self.assertEqual(duplicate.as_named_tuple(RECORDS[1])._asdict(), {"value": 1, "negated": -1})

    def test_unpickled_table_appends_to_the_same_file(self) -> None:
        duplicate = self._pickle_round_trip(self._make_limited_table(RECORDS, buf_size=2 * RECORD_SIZE))

        duplicate.append((100, -100))
        duplicate.flush()

        self.assertEqual(self._read_stored(), RECORDS + [(100, -100)])

    @staticmethod
    def _pickle_round_trip(table: BinTableFile) -> BinTableFile:
        content = pickle.dumps(table)
        return pickle.loads(content)
