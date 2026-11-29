from pathlib import Path
from io import TextIOBase
from typing import (
    Any,
    Iterable,
    Iterator,
    TYPE_CHECKING,
    Literal,
    Mapping,
    MutableMapping,
    overload,
)
from starfile_rs.io import StarReader
from starfile_rs.components import DataBlock, SingleDataBlock, LoopDataBlock
from starfile_rs import _repr, _utils

if TYPE_CHECKING:
    import os


def read_star(path: "str | os.PathLike") -> "StarDict":
    """Read a STAR file and return its contents as a StarDict object."""
    _check_path_exists(path)
    return StarDict.from_star(path)


def read_star_text(content: str) -> "StarDict":
    """Read a STAR file from a string and return its contents as a StarDict object."""
    return StarDict.from_text(content)


def read_star_block(path: "str | os.PathLike", block_name: str) -> "DataBlock":
    """Read a specific data block from a STAR file."""
    _check_path_exists(path)
    for block in iter_star_blocks(path):
        if block.name == block_name:
            return block
    raise KeyError(f"Data block with name {block_name!r} not found in file {path!r}.")


def iter_star_blocks(path: "str | os.PathLike") -> "Iterator[DataBlock]":
    """Iterate over data blocks in a STAR file."""
    _check_path_exists(path)
    with StarReader.from_filepath(path) as reader:
        yield from reader.iter_blocks()


def _check_path_exists(path: "str | os.PathLike") -> None:
    """Just to make tracebacks cleaner and more informative."""
    if not Path(path).exists():
        raise FileNotFoundError(f"File {path!r} does not exist.")


def empty_star() -> "StarDict":
    """Create an empty STAR file representation."""
    return StarDict({}, [])


@overload
def as_star(obj: Any) -> "StarDict": ...
@overload
def as_star(obj: Literal[None] = None, **kwargs) -> "StarDict": ...


def as_star(obj=None, /, **kwargs) -> "StarDict":
    """Convenient function to convert an object to a StarDict.

    Allowed input types include:
    - `StarDict`: returns the same object
    - dict of scalars: creates a `StarDict` containing a single data block
    - a block-like object: creates a `StarDict` with a single loop block
    - dict of block-like data: most complete construction of `StarDict`
    - sequence of blocks: creates a `StarDict` with each block
    - sequence of block-like data: creates a `StarDict` with numbered block names

    Each data block can also be provided as keyword arguments. If both a positional
    object and keyword arguments are provided, a `TypeError` is raised.

    For safer construction of `StarDict` objects, use `empty_star()` and set blocks
    explicitly with `with_single_block()` and `with_loop_block()`.

    Examples
    --------
    ```python
    import polars as pl
    import pandas as pd
    from starfile_rs import as_star

    as_star({"key1": 1, "key2": 2.0, "key3": "value"})
    as_star(pl.DataFrame({"col1": [1, 2], "col2": [3.0, 4.0}))
    as_star(
        optics={"mag": 84000, "cs": 2.7},
        particles=pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    )
    """
    if obj is None:
        if not kwargs:
            raise TypeError("Either an object or keyword arguments must be provided.")
        return as_star(kwargs)
    if kwargs:
        raise TypeError("Cannot provide both positional object and keyword arguments.")
    if isinstance(obj, StarDict):
        return obj
    out = empty_star()
    if isinstance(obj, Mapping):
        if any(_utils.is_scalar(v) for v in obj.values()):
            out.with_single_block("", obj)
        else:
            for key, value in obj.items():
                _set_single_or_loop(out, key, value)
    elif isinstance(obj, (list, tuple)):
        for idx, block in enumerate(obj):
            if isinstance(block, DataBlock):
                _set_single_or_loop(out, block.name, block, check_duplicate=True)
            else:
                _set_single_or_loop(out, str(idx), block, check_duplicate=True)
    else:
        out.with_loop_block("", obj)
    return out


class StarDict(MutableMapping[str, "DataBlock"]):
    """A `dict`-like object representing the contents of a STAR file."""

    def __init__(self, blocks: dict[str, "DataBlock"], names: list[str]) -> None:
        self._blocks = blocks
        self._names = names

    def _ipython_key_completions_(self) -> list[str]:
        return self._names

    def _repr_html_(self) -> str:
        return _repr.html_block(self)

    @classmethod
    def from_star(cls, path: "os.PathLike") -> "StarDict":
        """Construct a StarDict from a STAR file."""
        with StarReader.from_filepath(path) as reader:
            return cls.from_blocks(reader.iter_blocks())

    @classmethod
    def from_text(cls, path: str) -> "StarDict":
        """Construct a StarDict from a STAR file content string."""
        with StarReader.from_text(path) as reader:
            return cls.from_blocks(reader.iter_blocks())

    @classmethod
    def from_blocks(cls, blocks: Iterable["DataBlock"]) -> "StarDict":
        """Construct a StarDict from a list of DataBlock objects."""
        block_dict = {block.name: block for block in blocks}
        names = list(block_dict.keys())
        return cls(block_dict, names)

    def nth(self, index: int) -> "DataBlock":
        """Return the n-th data block in the STAR file."""
        return self[self._names[index]]

    def first(self) -> "DataBlock":
        """Return the first data block in the STAR file."""
        return self.nth(0)

    def try_nth(self, index: int) -> "DataBlock | None":
        """Try to return the n-th data block in the STAR file, return None if out of range."""
        try:
            name = self._names[index]
        except IndexError:
            return None
        return self[name]

    def try_first(self) -> "DataBlock | None":
        """Try to return the first data block in the STAR file, return None if empty."""
        return self.try_nth(0)

    def __getitem__(self, key: str) -> "DataBlock":
        return self._blocks[key]

    def __setitem__(self, key, value) -> None:
        """Set a block-like object as a data block in the STAR file.

        DataFrame will be converted to LoopDataBlock, while dict-like objects are
        assumed to be SingleDataBlock. To explicitly set the type of data block, use
        `with_single_block()` or `with_loop_block()` methods. A DataBlock whose name
        differs from `key` is stored as a copy renamed to `key`.
        """
        _set_single_or_loop(self, key, value)

    def __delitem__(self, key: str) -> None:
        self._names.remove(key)
        self._blocks.pop(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._blocks)

    def __len__(self) -> int:
        return len(self._blocks)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} of blocks={self._block_repr_dict()!r}>"

    def _block_repr_dict(self) -> dict[str, str]:
        d = {}
        for name, block in self._blocks.items():
            d[name] = block.__class__.__name__
        return d

    def rename(self, mapping: dict[str, str]) -> "StarDict":
        """Rename data blocks in the STAR file in place.

        The `name` attribute of each data block will also be updated.

        Examples
        --------
        ```python
        from starfile_rs import read_star
        star = read_star("path/to/file.star")
        star_renamed = star.rename({"old_name": "new_name"})
        ```
        """
        new_blocks = {}
        for name, block in self._blocks.items():
            new_name = mapping.get(name, name)
            block._rust_obj.set_name(new_name)
            new_blocks[new_name] = block
        new_names = list(new_blocks.keys())
        self._blocks = new_blocks
        self._names = new_names
        return self

    # mutable methods
    def with_block(
        self,
        block: "SingleDataBlock",
        inplace: bool = True,
    ) -> "StarDict":
        if not isinstance(block, DataBlock):
            raise TypeError("block must be an instance of DataBlock.")
        new_block = self._blocks | {block.name: block}
        new_names = list(new_block.keys())
        if inplace:
            self._blocks = new_block
            self._names = new_names
            return self
        else:
            return StarDict(new_block, new_names)

    def with_single_block(
        self,
        name: str,
        data: dict[str, Any] | Iterable[tuple[str, Any]],
        *,
        inplace: bool = True,
    ) -> "StarDict":
        """Set a single data block in the STAR file.

        Examples
        --------
        ```python
        from starfile_rs import read_star
        star = read_star("path/to/file.star")
        star_edited = star.with_single_block(
            "new_block",
            {"key1": 1, "key2": 2.0, "key3": "value"}
        )
        ```
        """
        block = SingleDataBlock.from_iterable(name, data)
        return self.with_block(block, inplace=inplace)

    def with_loop_block(
        self,
        name: str,
        data: Any,
        *,
        quote_unsafe: bool = False,
        inplace: bool = True,
    ) -> "StarDict":
        """Set a loop data block in the STAR file.

        Parameters
        ----------
        name : str
            The name of the data block.
        data : loop-like object
            The data to be stored in the loop block. Can be a pandas DataFrame,
            polars DataFrame, numpy ndarray, or other convertible objects.
        quote_unsafe : bool, default False
            If True, string columns will not be checked for whether they need quoting to
            improve performance. Empty string and string with spaces need quoting in
            STAR files, so setting this to True may lead to broken files.
        inplace : bool, default True
            If True, modify the StarDict in place. If False, return a new StarDict
        """
        block = LoopDataBlock._from_any(name, data, quote_unsafe=quote_unsafe)
        return self.with_block(block, inplace=inplace)

    def write(self, file: str | Path | TextIOBase, newline: str | None = None) -> None:
        """Serialize the STAR file contents to a string.

        Parameters
        ----------
        file : str | Path | TextIOBase
            The file path or file-like object to write the STAR file contents to.
        newline : str, optional
            Controls how newlines are handled when writing to a file. Passed to
            `Path.write_text` so it takes no effect for text file-like objects, for
            which you can control via `open(file, newline=newline)`.
        """
        if isinstance(file, (str, Path)):
            path = Path(file)
            path.write_text(self.to_string(), newline=newline)
        else:
            file.write(self.to_string())

    def to_string(self, comment: str | None = None) -> str:
        """Convert the STAR file contents to a string."""
        strings: list[str] = []
        for block in self._blocks.values():
            strings.append("\n")
            # TODO: should we skip empty loop blocks?
            # if isinstance(block, LoopDataBlock) and block.shape[0] == 0:
            #     continue
            strings.append(block.to_string(block_title=True))
            strings.append("\n")
        if comment:
            strings.insert(0, f"# {comment}\n")
        return "".join(strings)


def _set_single_or_loop(
    star: "StarDict",
    key: str,
    value: Any,
    check_duplicate: bool = False,
) -> None:
    if check_duplicate and key in star:
        raise ValueError(f"Duplicate key {key!r} found in StarDict.")
    if isinstance(value, DataBlock):
        if value.name != key:
            # store under the given key without renaming the caller's block
            value = value.clone()
            value._rust_obj.set_name(key)
        star.with_block(value, inplace=True)
    elif isinstance(value, Mapping):
        star.with_single_block(key, value, inplace=True)
    else:
        star.with_loop_block(key, value, inplace=True)
