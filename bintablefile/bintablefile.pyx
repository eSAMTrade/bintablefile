# cython: language_level=3, boundscheck=False, binding=False, wraparound=False, initializedcheck=False, cdivision=True, c_string_type=bytes, c_string_encoding=ascii, nonecheck=False, overflowcheck=False, freethreading_compatible=True

import gzip
import io
import itertools
import operator
import struct
import sys
import threading
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager, suppress
from decimal import Context, Decimal, MAX_EMAX, MAX_PREC, MIN_EMIN
from pathlib import Path
from typing import (
    IO, Iterable,
    Optional,
    Generator,
    Tuple,
    Union,
    Iterator,
    Any,
    TypeVar,
    Dict,
    Type,
    NamedTuple, List, SupportsIndex)

import cython
import msgpack
import numpy as np
import pandas as pd
from libc.string cimport memcpy

try:
    # pydantic 2.x is not backward compatible with pydantic 1.x, so we try to import v1 first, and if it fails, then means we have v1 version already
    from pydantic.v1 import BaseModel, Extra, validator, PositiveInt, conint, validate_arguments
except ImportError:
    from pydantic import BaseModel, Extra, validator, PositiveInt, conint, validate_arguments
from pyxtension import validate
from typing import Callable

_K = TypeVar('_K')
RecType = TypeVar("RecType", int, Decimal, float, bool, np.int64, np.float64, np.bool_)
RecTypeType = Union[Type[int], Type[float], Type[Decimal], Type[bool], Type[np.int64], Type[np.int8], Type[np.float64], Type[np.bool_]]
Record = Tuple[RecType, ...]

# Shared by threads: scaleb() is exact in it, so it raises no flags
_EXACT_CONTEXT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN)

def open_by_extension(file: Path, *args, **kwargs) -> IO:
    if not isinstance(file, Path):
        file = Path(file)
    if file.suffix == ".gz":
        return gzip.open(file, *args, **kwargs)
    elif file.suffix == ".dz":
        from idzip import IdzipFile
        return IdzipFile(file, *args, **kwargs)
    else:
        return open(file, *args, **kwargs)

def create_stream_opener(stream: io.BytesIO) -> Callable[[Any, ...], IO]:
    @contextmanager
    def managed_resource(*args, mode: str = "rb", **kwds) -> Generator[io.BufferedIOBase, None, None]:
        mode_set = frozenset(mode)
        validate(not mode_set - frozenset("abrwx+"), f"Invalid mode {mode}", ValueError)
        writeable = False
        if 'a' in mode_set:
            validate(frozenset('rw').isdisjoint(mode_set), f"Invalid mode {mode}", ValueError)
            stream.seek(0, io.SEEK_END)
            writeable = True
        elif 'w' in mode_set:
            stream.seek(0)
            stream.truncate()
            writeable = True
        elif '+' in mode_set:
            validate('r' in mode_set, "Can't open stream for writing without read access", ValueError)
            stream.seek(0)
            writeable = True
        elif 'x' in mode_set:
            validate(stream.tell() == 0, "Can't open stream for writing without read access", ValueError)
            stream.seek(0)
            writeable = True
        else:
            validate('r' in mode_set, "Invalid mode", ValueError)
            stream.seek(0)

        try:
            yield stream
            if writeable:
                stream.flush()
        finally:
            pass
    return managed_resource


class _RecordStructure(BaseModel):
    start_idxes: np.ndarray  # starts of the item within the record
    sizes: np.ndarray  # size of every item of the record
    biggest_item_size: PositiveInt  # the size of the biggest item of the record

    # annotations are necessary for Cython to work
    # https://stackoverflow.com/questions/56079419/using-dataclasses-with-cython
    __annotations__ = {
        'start_idxes':       np.ndarray,
        'sizes':             np.ndarray,
        'biggest_item_size': PositiveInt,
    }

    class Config:
        allow_mutation = False
        extra = Extra.forbid
        arbitrary_types_allowed = True

    @staticmethod
    def from_record_format(record_format: Tuple[RecTypeType, ...]) -> '_RecordStructure':
        nr_columns = len(record_format)
        start_idxes = np.empty(shape=nr_columns, dtype=np.int32)
        sizes = np.empty(nr_columns, dtype=np.int32)
        index: cython.int = 0
        cdef int biggest_item_size = 0
        for i in range(nr_columns):
            _type = record_format[i]
            start_idxes[i] = index
            if issubclass(_type, bool):
                sz = 1
            elif issubclass(_type, np.int8):
                sz = 1
            elif issubclass(_type, (int, np.int64, float, np.float64)):
                sz = 8
            elif issubclass(_type, Decimal):
                sz = 9
            else:
                raise ValueError(f"Unknown type [{_type!s}] for record")
            sizes[i] = sz
            index += sz
            if sz > biggest_item_size:
                biggest_item_size = sz
        return _RecordStructure(start_idxes=start_idxes, sizes=sizes, biggest_item_size=biggest_item_size)


class _Header(BaseModel):
    columns: Tuple[str, ...]
    types: Tuple[RecTypeType, ...]
    record_size: PositiveInt
    records_nr: conint(ge=-1)  # by convention, if it's -1, then the #records will be estimated from filesize
    metadata_size: conint(ge=0)

    # annotations are necessary for Cython to work
    # https://stackoverflow.com/questions/56079419/using-dataclasses-with-cython
    __annotations__ = {
        'columns':       Tuple[str, ...],
        'types':         Tuple[RecTypeType, ...],
        'record_size':   PositiveInt,
        'records_nr':    conint(ge=-1),  # by convention, if it's -1, then the #records will be estimated from filesize
        'metadata_size': conint(ge=0),
    }

    @validator('types')
    def _columns_match_types(cls, v, values, **kwargs):
        if len(v) != len(values['columns']):
            raise ValueError("Header.columns and Header.types must have same length")
        return v

    class Config:
        allow_mutation = False
        extra = Extra.forbid
        arbitrary_types_allowed = True

    def encode(self) -> bytes:
        validate(',' not in ''.join(self.columns))
        size_format = "<Q"  # unsigned long long
        version_format = "<B"  # unsigned char
        encoded_columns = bytes(",".join(self.columns), encoding="ascii")
        encoded_format = bytes(",".join(t.__name__ for t in self.types), encoding="ascii")
        signature = bytes(BinTableFile.SIGNATURE, encoding="ascii")
        binary_format = bytes(BinTableFile.BINARY_FORMAT, encoding="ascii")
        version = struct.pack(version_format, BinTableFile.VERSION)
        record_len = BinTableFile._compute_record_size_in_bytes(self.types)
        record_size = struct.pack(size_format, record_len)
        records_nr = struct.pack("<q", self.records_nr)  # long long as it might be -1

        metadata_size = struct.pack(size_format, self.metadata_size)
        encoded_columns_size = struct.pack(size_format, len(encoded_columns))
        encoded_format_size = struct.pack(size_format, len(encoded_format))

        header = (
                signature + binary_format + version + record_size + records_nr +
                encoded_columns_size + encoded_format_size + metadata_size +
                encoded_columns + encoded_format
        )

        return header


class BinTableFile(Sequence):
    """
    Binary Table File format - is basically a typed CSV, but binary and indexed,
        supporting only a subset of the types: int, float, bool, Decimal.
    The table is backed by a file on disk, and is NOT memory-mapped.
    This class just interfaces the reading/writing of the file through a read-only sequence interface, plus append, extend and truncate.
    All the data is indexed and can be accessed as the list of records, where each record is a tuple of values.
    It's main purpose are big files that don't fit into memory, or the file that are read partially.
    It can efficiently slice through the file and read just last N records, or just the first N records.
    The footprint of the file is quite small as the data is binary encoded.
    """
    SIZE_BY_TYPE = {int: 8, bool: 1, float: 8, Decimal: 9}
    DECIMAL_STORE_PREC = 18
    SCALE_FACTOR = 10 ** DECIMAL_STORE_PREC
    TYPE_DECODING: Dict[str, RecType] = {k.__name__: k for k in
                                         (int, float, Decimal, bool, np.int8, np.int64, np.float64)}
    BUILTIN_TYPES_MAP = {np.int64: np.int64, np.float64: np.float64, np.bool_: bool, np.int8: np.int8}
    BINARY_FORMAT = 'bin'
    VERSION = 3

    SIGNATURE = 'eSAM'
    BUF_SZ = 4096

    @validate_arguments(config=dict(arbitrary_types_allowed=True))
    def __init__(self, fpath: Path, record_format: Optional[Tuple[RecTypeType, ...]] = None,
                 columns: Optional[Tuple[str, ...]] = None, metadata: Optional[Dict[str, Any]] = None,
                 buf_size: int = 4 * 1024, opener: Any = open_by_extension, records_nr: int = -1):
        """
        :param record_format: string describing structure of expecting record
        :param opener: Callable[..., IO] should accept next parameters ([filename], mode:str, newline:str)
                The filename argument can be an actual filename (a str or bytes object),
                or an existing file object to read from or write to.
        :param records_nr: number of records in file.
                If -1, then this is a write-able file, and the size will be estimated from file size;
                otherwise, if records_nr is not -1, then the file is read-only
        """
        if columns is not None and record_format is not None:
            self._columns = columns
            self._record_format = record_format
            self._metadata = metadata
            if metadata is not None:
                self._encoded_metadata = msgpack.packb(metadata, use_bin_type=True)
                metadata_size = len(self._encoded_metadata)
            else:
                self._encoded_metadata = b''
                metadata_size = 0
            record_size = self._compute_record_size_in_bytes(self._record_format)
            self._header = _Header(columns=columns, types=record_format, record_size=record_size,
                                   records_nr=records_nr, metadata_size=metadata_size)
            self._header_data = self._header.encode()
            self._header_sz = len(self._header_data)
        else:
            self._header, self._header_sz, self._header_data = self._read_header(fpath, opener)
            self._columns = self._header.columns
            self._record_format = self._header.types
            self._encoded_metadata = None
            self._metadata = None
        self._record_structure = _RecordStructure.from_record_format(self._record_format)
        self._data_start_idx = self._header_sz + self._header.metadata_size
        self._format = self._build_pack_format(self._record_format)

        self._namedtuple_class_value: Optional[Type[NamedTuple]] = None

        self._fpath = fpath
        self._opener = opener
        self._lock = threading.RLock()  # append() calls flush(), truncate() calls len()
        self._is_stored = columns is None or record_format is None  # stored header is known
        self._is_torn = False  # a failed write could not be undone
        self._truncations = 0
        self._record_size = self._header.record_size
        self._buf_size = self._record_size * max(1, buf_size // self._record_size)
        self._buffer = bytearray()

    @staticmethod
    def _read_header(fpath: Path, opener: Any = gzip.open) -> Tuple[_Header, int, bytes]:
        with opener(fpath, mode="rb") as file:
            header_data = file.read(BinTableFile.BUF_SZ)
            signature = header_data[:4].decode(encoding="ascii")
            binary_format = header_data[4:7].decode(encoding="ascii")
            validate(signature == BinTableFile.SIGNATURE)
            validate(binary_format == BinTableFile.BINARY_FORMAT)
            NUM_H_SZ = 1 + 8 * 5
            NUM_H_START = 7
            VAR_H_START = NUM_H_START + NUM_H_SZ
            version, record_size, records_nr, name_header_sz, type_header_sz, meta_sz = struct.unpack_from(
                '<BQqQQQ', header_data[NUM_H_START:NUM_H_START + NUM_H_SZ]
            )
            validate(version == BinTableFile.VERSION)

            header_sz = (VAR_H_START + name_header_sz + type_header_sz)
            if len(header_data) < header_sz:
                rest_buf = file.read(header_sz - len(header_data))
                header_data += rest_buf
                validate(
                    len(header_data) == header_sz,
                    f"Expected {header_sz} bytes to be read but we got only {len(header_data)} bytes",
                    EOFError
                )

            name_header = header_data[VAR_H_START:VAR_H_START + name_header_sz]
            columns = tuple(name_header.decode(encoding="ascii").split(','))
            start_index = VAR_H_START + name_header_sz
            end_index = start_index + type_header_sz
            encoded_types = header_data[start_index: end_index].decode(encoding="ascii").split(',')
            decoded_types: Tuple[RecType, ...] = tuple(BinTableFile.TYPE_DECODING[t] for t in encoded_types)

            validate(len(columns) == len(decoded_types), "#columns != #types", ValueError)

            header = _Header(columns=columns, types=decoded_types, record_size=record_size,
                             records_nr=records_nr, metadata_size=meta_sz)
            return header, header_sz, header_data[:header_sz]

    @property
    def columns(self) -> Tuple[str]:
        return self._columns

    @property
    def _namedtuple_class(self) -> Type[NamedTuple]:
        if not self._namedtuple_class_value:
            col_type_tuples = [(self._columns[i], self._record_format[i]) for i in range(len(self._columns))]
            self._namedtuple_class_value: Optional[Type[NamedTuple]] = NamedTuple(
                "NamedTuple_%X" % abs(hash(self._header_data)), col_type_tuples
            )
        return self._namedtuple_class_value

    @property
    def record_format(self) -> Tuple[RecTypeType, ...]:
        return self._record_format

    @property
    def metadata(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._encoded_metadata is None:
                if self._header.metadata_size == 0:
                    self._encoded_metadata = b''
                else:
                    with self._opener(self._fpath, mode="rb") as file:
                        file.seek(self._header_sz)
                        encoded_metadata = file.read(self._header.metadata_size)
                        validate(len(encoded_metadata) == self._header.metadata_size, "Metadata size mismatch", ValueError)
                        self._metadata = msgpack.unpackb(encoded_metadata, raw=False)
                        self._encoded_metadata = encoded_metadata
            return self._metadata

    @staticmethod
    def _compute_record_size_in_bytes(record_format: Tuple[RecTypeType, ...]) -> PositiveInt:
        total_bytes = 0
        for _type in record_format:
            if issubclass(_type, Decimal):
                total_bytes += 9
            elif issubclass(_type, (bool, np.bool_, np.int8,)):
                total_bytes += 1
            elif issubclass(_type, (int, float, np.int64, np.float64)):
                # encode as "long long/double/unsigned long long" [use q/d/Q for pack() ]
                total_bytes += 8
            else:
                raise ValueError(f"Unknown type [{_type!s}] for record")
        return total_bytes

    @classmethod
    def _to_18prec_parts(cls, high_prec_decimal: Decimal) -> Tuple[int, int]:
        fp = cls.DECIMAL_STORE_PREC - high_prec_decimal.adjusted() - 1
        scaled_int = round(high_prec_decimal.scaleb(fp, _EXACT_CONTEXT))
        return scaled_int, fp

    @classmethod
    def _to_encoded_tpl(cls, rt: RecType) -> Tuple[RecType, ...]:
        if isinstance(rt, (bool, int, float)):
            return (rt,)
        elif isinstance(rt, Decimal):
            scaled_int, fp = cls._to_18prec_parts(rt)
            return (scaled_int, fp)
        else:
            raise ValueError(f"Unknown type [{type(rt)}] for record")

    def _record_as_bytes(self, record: Tuple[RecType, ...]) -> bytes:
        record_for_format = itertools.chain.from_iterable((self._to_encoded_tpl(rt) for rt in record))
        return struct.pack(self._format, *record_for_format)

    def bytes_as_record(self, record_buffer: bytes) -> Tuple[RecType, ...]:
        items = []
        index = 0
        buffer = bytearray(record_buffer)
        for _type in self._record_format:
            if issubclass(_type, bool):
                decoded = struct.unpack_from("?", buffer, index)
                items.append(decoded[0])
                index += 1
            elif issubclass(_type, np.int8):
                decoded = struct.unpack_from("b", buffer, index)
                items.append(np.int8(decoded[0]))
                index += 1
            elif issubclass(_type, np.int64):
                decoded = struct.unpack_from("q", buffer, index)
                items.append(np.int64(decoded[0]))
                index += 8
            elif issubclass(_type, np.float64):
                decoded = struct.unpack_from("d", buffer, index)
                items.append(np.float64(decoded[0]))
                index += 8
            elif issubclass(_type, int):
                decoded = struct.unpack_from("q", buffer, index)
                items.append(decoded[0])
                index += 8
            elif issubclass(_type, float):
                decoded = struct.unpack_from("d", buffer, index)
                items.append(decoded[0])
                index += 8
            elif issubclass(_type, Decimal):
                scaled_int, fp = struct.unpack_from("qb", buffer, index)
                d = Decimal(scaled_int).scaleb(-fp, _EXACT_CONTEXT)
                items.append(d)
                index += 9
            else:
                raise ValueError(f"Unknown type [{_type!s}] for record")

        return tuple(items)

    def _has_stored_bytes(self) -> bool:
        with self._opener(self._fpath, mode="rb") as f:
            return bool(f.read(1))

    def _adopt_stored_layout(self) -> None:
        """Call with the lock held. The stored header can differ in length from the one built from explicit columns."""
        # Not parsed when identical to ours: it can't be for columns declared with a subclass of int, float or Decimal
        with self._opener(self._fpath, mode="rb") as f:
            if f.read(self._header_sz) == self._header_data:
                self._data_start_idx = self._header_sz + self._header.metadata_size
                self._is_stored = True
                return
        header, header_sz, _ = self._read_header(self._fpath, self._opener)
        # Per column: joined formats can't tell (int, np.int8) from (Decimal,)
        stored = [self._build_pack_format((t,)) for t in header.types]
        own = [self._build_pack_format((t,)) for t in self._record_format]
        validate(stored == own, f"{self._fpath!s} has different column types", ValueError)
        self._data_start_idx = header_sz + header.metadata_size
        self._is_stored = True

    def _open_for_read(self) -> IO:
        """Call with the lock held."""
        if not self._is_stored and self._has_stored_bytes():
            self._adopt_stored_layout()
        return self._opener(self._fpath, mode="rb")

    def _read_block(self, f, position, size, truncations) -> bytes:
        with self._lock:
            validate(truncations == self._truncations, f"{self._fpath!s} was truncated during iteration", RuntimeError)
            f.seek(position)
            return f.read(size)

    def _buffered_read_records(self, f, position, truncations) -> Generator[bytes, None, None]:
        while True:
            buffer = self._read_block(f, position, self._buf_size, truncations)
            if not buffer:
                break
            position += len(buffer)
            for i in range(0, len(buffer), self._record_size):
                next_record = buffer[i: i + self._record_size]
                yield next_record

    def _itr(self) -> Generator[Tuple[RecType], None, None]:
        with ExitStack() as stack:
            with self._lock:
                f = stack.enter_context(self._open_for_read())
                position, truncations = self._data_start_idx, self._truncations
            for rec_bytes in self._buffered_read_records(f, position, truncations):
                next_record = self.bytes_as_record(rec_bytes)
                yield next_record

    def __iter__(self) -> Iterator[_K]:
        return iter(self._itr())

    def as_named_tuple(self, record: Tuple[RecType, ...]) -> NamedTuple:
        return self._namedtuple_class(*record)

    def as_named_tuple_stream(self) -> Iterable[NamedTuple]:
        return map(self.as_named_tuple, iter(self))

    def __getitem__(self, i: Union[slice, int]) -> Union[Tuple[RecType, ...], Iterator[Tuple[RecType, ...]]]:
        if isinstance(i, slice):
            validate(i.step is None or i.step > 0, "slice step must be positive; use reversed()", ValueError)
            return self.__getslice(i.start, i.stop, i.step)
        else:
            i = operator.index(i)
            with self._lock, self._open_for_read() as f:
                if i < 0:
                    i += self._get_len(f)
                validate(i >= 0, "index out of range", IndexError)
                f.seek(self._record_size * i + self._data_start_idx, io.SEEK_SET)
                rec = f.read(self._record_size)
            validate(rec, "index out of range", IndexError)
            validate(len(rec) == self._record_size, f"The file {self._fpath} is corrupted", IOError)
            return self.bytes_as_record(rec)

    def _get_len(self, f) -> int:
        """ Returns number of records in this file. """
        if self._header.records_nr != -1:
            return self._header.records_nr

        f.seek(0, io.SEEK_END)
        file_sz = f.tell() - self._data_start_idx
        validate(file_sz % self._record_size == 0, f"The file {self._fpath} is corrupted", IOError)
        return file_sz // self._record_size

    def __getslice(
            self, start: Optional[int] = None, stop: Optional[int] = None, step: Optional[int] = None
    ) -> Generator[Tuple[RecType, ...], None, None]:
        record_size: cython.int = self._record_size
        with ExitStack() as stack:
            with self._lock:
                f = stack.enter_context(self._open_for_read())
                truncations = self._truncations
                needs_len = stop is None or stop < 0 or (start is not None and start < 0)  # length of a .gz is expensive
                records_nr = self._get_len(f) if needs_len else sys.maxsize
                start, stop, step = slice(start, stop, step).indices(records_nr)
                seek_pos = record_size * start + self._data_start_idx
            remained_records: cython.longlong = stop - start
            i: cython.longlong = 0
            optimal_buf_n_rec: cython.longlong = 1 + self._buf_size // record_size

            max_buf: cython.longlong
            while remained_records > 0:
                if optimal_buf_n_rec > remained_records:
                    optimal_buf_n_rec = remained_records
                max_buf = record_size * optimal_buf_n_rec
                remained_records -= optimal_buf_n_rec
                buffer = self._read_block(f, seek_pos, max_buf, truncations)
                if not buffer:
                    break
                seek_pos += max_buf
                col_nas = self._decode_buffer_to_nas(data=buffer)
                for rec in zip(*col_nas):
                    if i % step == 0:
                        yield tuple(rec)
                    i += 1

    def __len__(self) -> int:
        if self._header.records_nr != -1:
            return self._header.records_nr
        with self._lock, self._open_for_read() as f:
            file_len = self._get_len(f)
            return file_len

    def __iadd__(self, other: Iterable[Record]) -> 'BinTableFile[Record]':
        self.extend(other)
        return self

    def extend(self, records: Iterable[Record]):
        if records is self:
            records = list(self)  # appending while iterating itself would never end
        for record in records:
            self.append(record)

    def append(self, record: Record) -> Record:
        """
        According to https://www.guyrutenberg.com/2020/04/04/fast-bytes-concatenation-in-python/
        the below buffer adding is the fastest implementation
        """
        validate(self._header.records_nr == -1, "Cannot append to a file with fixed length")
        chunk = self._record_as_bytes(record)
        # Not `with`: in this hot path it cost about 15% more time per append than acquire/release
        self._lock.acquire()
        try:
            self._buffer += chunk
            if len(self._buffer) >= self._buf_size:
                try:
                    self.flush()
                except BaseException:
                    del self._buffer[-len(chunk):]  # append() raised, so the record is not accepted
                    raise
        finally:
            self._lock.release()
        return record

    def __getstate__(self):
        # A lock can't be copied; pending records stay with the original, or both tables would store them
        with self._lock:
            return {**self.__dict__, "_lock": None, "_buffer": bytearray(), "_namedtuple_class_value": None}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def truncate(self, n: SupportsIndex) -> None:
        """
        Truncates the file and let to remain first n records.
        If the file has less than n records, does nothing.
        """
        validate(self._header.records_nr == -1, "Cannot append to a file with fixed length")
        n = operator.index(n)
        validate(n >= 0, "Can't truncate to a negative number of records", ValueError)
        with self._lock:
            if n >= len(self):
                return
            seek_pos = self._record_size * n + self._data_start_idx
            self._truncations += 1
            with self._opener(self._fpath, mode="r+") as f:
                f.truncate(seek_pos)

    def _find_content(self) -> bool:
        """Call with the lock held. Returns whether flush() must append to existing content."""
        if self._is_stored:
            with suppress(OSError):  # one stat(): a separate exists() could be outdated by then
                if self._fpath.stat().st_size > 0:
                    return True
        try:
            has_content = self._has_stored_bytes()
        except FileNotFoundError:
            has_content = False
        except Exception:
            # A write-only opener, or one with its own error for a missing object: decide by the path.
            # An empty file is not content: an undone first write leaves one behind.
            return self._is_stored or (self._fpath.exists() and self._fpath.stat().st_size > 0)
        if has_content and not self._is_stored:
            self._adopt_stored_layout()
        self._is_stored = has_content
        return has_content

    def _get_append_position(self, f) -> int:
        """Returns 0 if unknown: compressed handles count from their own start, some handles have no tell()."""
        try:
            end = f.tell()
        except (AttributeError, NotImplementedError, OSError):
            return 0
        data_size = end - self._data_start_idx
        is_aligned = data_size >= 0 and data_size % self._record_size == 0
        validate(end == 0 or not self._is_stored or is_aligned, f"The file {self._fpath} is corrupted", IOError)
        return end

    def flush(self):
        validate(self._header.records_nr == -1, "Cannot write to a file with fixed length")
        with self._lock:
            validate(not self._is_torn, f"A failed write left {self._fpath!s} in an unknown state", IOError)
            has_content = self._find_content()
            validate(has_content or self._encoded_metadata is not None,
                     f"File {self._fpath!s} can't be found, but expecting to exist")
            end = 0
            try:
                with self._opener(self._fpath, mode="ab" if has_content else "wb") as f:
                    if has_content:
                        end = self._get_append_position(f)
                    self._is_torn = True
                    if not has_content:
                        f.write(self._header_data)
                        f.write(self._encoded_metadata)
                    f.write(self._buffer)
            except BaseException:
                if self._is_torn and (end or not has_content):
                    with suppress(Exception):
                        with self._opener(self._fpath, mode="rb+" if has_content else "wb") as f:
                            if has_content:
                                f.seek(end)
                                # Any other bytes belong to another writer, so they stay and the table stays torn
                                validate(self._buffer.startswith(f.read()))
                                f.truncate(end)
                        self._is_torn = False
                raise
            self._is_torn = False
            if not has_content:
                self._data_start_idx = self._header_sz + self._header.metadata_size
                self._is_stored = True
            self._buffer = bytearray()

    @staticmethod
    def _build_pack_format(record_format: Tuple[RecTypeType, ...]) -> str:
        format = "<"
        for _type in record_format:
            if issubclass(_type, (bool, np.bool_)):
                format += "?"
            elif issubclass(_type, (int, np.int64)):
                format += "q"
            elif issubclass(_type, (float, np.float64)):
                format += "d"
            elif issubclass(_type, Decimal):
                format += "qb"
            elif issubclass(_type, np.int8):
                format += "b"
            else:
                raise ValueError(f"Unknown type [{_type!s}] for record")
        return format

    @staticmethod
    def _get_np_pack_format(_type: RecTypeType) -> str:
        if issubclass(_type, (bool, np.bool_)):
            format = "?"
        elif issubclass(_type, np.int8):
            format = "b"
        elif issubclass(_type, (int, np.int64)):
            format = "<i8"
        elif issubclass(_type, (float, np.float64)):
            format = "<f8"
        else:
            raise ValueError(f"Unknown type [{_type!s}] for record")
        return format

    @classmethod
    @validate_arguments(config=dict(arbitrary_types_allowed=True))
    def save_df(cls, df: pd.DataFrame, fpath: Union[str, Path], opener: Any = open_by_extension,
                metadata: Optional[Dict[str, Any]] = None,
                buf_size: int = BUF_SZ) -> None:
        """
        Saves pandas DataFrame as BinaryRecordFile
        """
        validate(buf_size > 0, "buf_size must be positive", ValueError)
        columns = tuple(df.columns)
        record_format = tuple(t.type for t in df.dtypes)
        format = cls._build_pack_format(record_format)
        builtin_record_format = tuple(cls.BUILTIN_TYPES_MAP.get(t, t) for t in record_format)
        record_size = cls._compute_record_size_in_bytes(builtin_record_format)
        records_nr = len(df.index)
        if metadata is not None:
            encoded_metadata = msgpack.packb(metadata, use_bin_type=True)
            metadata_size = len(encoded_metadata)
        else:
            encoded_metadata = b''
            metadata_size = 0

        header = _Header(columns=columns, types=builtin_record_format, record_size=record_size,
                         records_nr=records_nr, metadata_size=metadata_size)
        header_data = header.encode()
        with opener(fpath, mode="wb") as f:
            f.write(header_data)
            f.write(encoded_metadata)
            data = [r for r in zip(*(df[col] for col in df))]
            i = 0
            while i < records_nr:
                chunk_size = min(records_nr - i, buf_size)
                chunk = data[i:i + chunk_size]
                chunk_format = '<' + format[1:] * chunk_size
                flatten_chunk = itertools.chain.from_iterable(chunk)
                f.write(struct.pack(chunk_format, *flatten_chunk))
                i += chunk_size
            f.flush()

    def as_df(self) -> pd.DataFrame:
        # read whole file to memory
        validate(len(set(self._columns)) == len(self._columns), "Duplicate column names", ValueError)
        with self._lock, self._open_for_read() as f:
            # Pass header
            f.seek(self._data_start_idx)
            data = f.read()
            if self._header.records_nr != -1:
                records_nr = self._header.records_nr
                validate(len(data) == records_nr * self._record_size, "The file is corrupted", IOError)
            else:
                records_nr = len(data) // self._record_size

        nr_columns: cython.int = len(self._columns)
        col_idx: cython.int
        col_nas = self._decode_buffer_to_nas(data)
        df = pd.DataFrame(index=None)
        for col_idx in range(nr_columns):
            df[self._columns[col_idx]] = col_nas[col_idx]
        return df

    def _decode_buffer_to_nas(self, data: bytes) -> List[np.ndarray]:
        index: cython.int = 0
        item_sz: cython.Py_ssize_t
        col_idx: cython.int
        cdef biggest_item_size = self._record_structure.biggest_item_size
        sizes: np.ndarray = self._record_structure.sizes
        start_idxes: np.ndarray = self._record_structure.start_idxes
        records_nr: cython.Py_ssize_t = len(data) // self._record_size
        nr_columns: cython.int = len(self._columns)
        c_col_bytes = bytearray(biggest_item_size * records_nr)
        col_nas: List[np.ndarray] = []
        for col_idx in range(nr_columns):
            item_sz = sizes[col_idx]
            _populate_column(c_col_bytes=c_col_bytes,
                             data=data,
                             item_sz=item_sz,
                             records_nr=records_nr,
                             start_idx=start_idxes[col_idx], record_size=self._record_size)
            dt_fmt = self._get_np_pack_format(self._record_format[col_idx])
            dt = np.dtype(dt_fmt)
            col_na = np.frombuffer(c_col_bytes[:item_sz * records_nr], dtype=dt)
            col_nas.append(col_na)
        return col_nas


@cython.inline
@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void _populate_column(unsigned char[] c_col_bytes, unsigned char[] data, item_sz: cython.Py_ssize_t,
                            records_nr: cython.Py_ssize_t, start_idx: cython.Py_ssize_t, record_size: cython.Py_ssize_t):
    with nogil:
        i: cython.Py_ssize_t = 0
        item_idx: cython.Py_ssize_t = 0
        for i in range(records_nr):
            item_idx = i * record_size + start_idx
            memcpy(c_col_bytes + i * item_sz, data + item_idx, item_sz)
