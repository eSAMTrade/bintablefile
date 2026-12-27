# Binary Table File format 
[![Build Status](https://github.com/eSAMTrade/bintablefile/actions/workflows/python-package.yml/badge.svg?branch=main)](https://github.com/eSAMTrade/bintablefile/actions/workflows/python-package.yml)

## Binary Table File - efficient binary file format to store and retrieve tabular data

This library is written in Cython for speed efficiency.

- is basically a typed CSV, but binary and indexed, 
    supporting only a subset of the types: `int, float, bool, Decimal`.
- The table is backed by a file on disk, and is _**NOT**_ memory-mapped.
This class just interfaces the reading/writing of the file through a read-only sequence interface, plus `append`, `extend` and `truncate`. 
- All the data is indexed and can be accessed as the list of records, where each record is a tuple of values. 
- It's main purpose are big files that don't fit into memory, or the files that are read partially. Ex. a few records from the middle of the file. 
- It can efficiently slice through the file and read just last N records, or just the first N records. 
- The footprint of the file is quite small as the data is binary encoded.
- It can be used with a seek-able compression format without losing efficiency on indexing, like [idzip](https://pypi.org/project/python-idzip/) 

### Installation
Requires Python 3.10 or newer.

```bash
pip install bintablefile
```
The library can be found on [PyPi](https://pypi.org/project/bintablefile/): https://pypi.org/project/bintablefile/

 
**Note**: We release directly v2.0 as v1.0 was used just internally and was not released to PyPI. The major improvement of V2 is a full-featured header, that allows to store metadata about the table, as well as store the number of records for ReadOnly compression formats like `idzip`.


### Thread safety
The extension runs on free-threaded CPython (for example 3.15t) without enabling the GIL.

One `BinTableFile` can be shared between threads. Its `append`, `flush`, `truncate`, `len()`, `t[i]`, `as_df` and `metadata` hold one lock per table.
Iteration and slices hold the lock only while they open the file and read each block, so several can run on one table. Reads of one shared table take turns;
use one table per thread for parallel reads.

- `truncate` during an iteration or a slice makes that iterator raise `RuntimeError` at its next block read.
- An iterator may or may not return records flushed after it started. `for r in t: t.append(...)` may never end, as with a list; use `for r in t[:]`.
- `extend` and `+=` lock per record, so records from other threads can land between yours.

The caller has to:
- coordinate separate tables, or processes, when one of them writes to a file or stream that another one uses;
- not share one iterator between threads;
- pass an `opener` that never waits for another thread that uses the same table;
- call `flush()` at the end;
- not use a table in a forked child process if another thread was using it at fork time; use `spawn` or open a new table.


### Behaviour
Changes that callers of 2.2.5 can see:

**Breaking change in 3.0.0:** a table no longer inherits from `list`. It is a read-only `collections.abc.Sequence`, plus `append`, `extend` and `truncate`.
- `isinstance(t, list)` is `False`. Code that needs a real list, such as `json.dumps`, takes `list(t)`.
- `t + other`, `other + t`, `t * 2` and `t < other` raise `TypeError`; write `some_list + list(t)`. `some_list += t` still extends `some_list` in place.
- `insert`, `pop`, `remove`, `clear`, `sort`, `reverse` and `copy` raise `AttributeError`.
- `in`, `count`, `index` and `reversed` read the stored records.
- `t == other` compares identity, so `t == [...]` is `False`; compare `list(t)`. A table is hashable.
- A new table with explicit `columns` on a stream or custom-opener object that already has content appends to it, where 2.2.5 overwrote it.
  To replace the content, empty or delete the target first.

Other changes:
- An out-of-range `t[i]` raises `IndexError`. A slice step below 1 and `truncate` with a negative number raise `ValueError`. `truncate` with a non-integer such as `2.5` raises `TypeError`.
- An `append` that raises does not keep its record, so retry `append`, not only `flush`. `extend` keeps the records accepted before the error.
- After a failed write, `flush` removes the partly written bytes, so a retry is safe. If it can't remove them, as after a failed append to `.gz`,
  the next `flush` raises `IOError`.
- A second `flush` to a stream or custom opener appends instead of overwriting.
- A table built with explicit `columns` and `record_format` raises `ValueError` unless each stored column type has the same kind and size
  as the declared one. For example, `bool` against `np.int8` raises.
- The "already opened" errors are gone.
- Copies made by `copy.copy`, `copy.deepcopy` and `pickle` get no pending records; those stay with the original. Pickle needs a picklable `opener`.
- Python 3.10 or newer and `msgpack` 1.0 or newer are required. The `[dev]` extra is gone; see Development.

The default opener can't write `.dz` files. Write them with `BinTableFile.save_df(df, str(path), opener=idzip.open)`.

### Known limits
- Appending to or truncating a `save_df` table leaves the stored record count unchanged. Opened without `columns` and `record_format`, `len(t)`, `t[-1]`
  and `t[:]` then use the old count and `as_df` raises, while `list(t)` is right. Open such a table with `columns` and `record_format`.
- Slices and `as_df` raise `ValueError` for `Decimal` columns.
- Big-endian hosts read numbers wrong with `t[i]` and iteration.
- `as_df` ignores a partial last record.
- A table built with `columns` returns the `metadata` passed to it, not the stored one, and does not compare column names.


### Development
The project uses [uv](https://docs.astral.sh/uv/). Building the extension also needs a C compiler.

```bash
uv sync --locked                                   # creates .venv, compiles the extension, installs the dev group
uv run --locked python -m unittest discover -s tests
uv build                                           # sdist and wheel in dist/
```

`uv sync` rebuilds the extension after a change in `bintablefile.pyx`. To use another interpreter, pass its version or path,
for example `uv sync --locked --python 3.15t`.

After changing dependencies or the version in `pyproject.toml`, run `uv lock` and commit `uv.lock`.

### Release
1. Set `version` in `pyproject.toml`, run `uv lock`, then commit and push both files to `main`.
2. Tag that commit `v<version>`, for example `v3.0.0`, and push the tag.

Before the first tag, create the GitHub environment `pypi` with required reviewers and a deployment rule for `v*` tags.

GitHub Actions tests the tagged commit, builds the sdist and the wheels, and publishes them to PyPI. The job fails if the tag does not match the version.
Publishing uses [PyPI trusted publishing](https://docs.pypi.org/trusted-publishers/), so no API token is needed. The PyPI project must list
the repository `eSAMTrade/bintablefile`, the workflow `python-package.yml` and the environment `pypi` as a trusted publisher.