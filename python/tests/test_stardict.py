import textwrap
import pytest
import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import polars as pl

from starfile_rs import read_star_text, SingleDataBlock, LoopDataBlock, compat
from starfile_rs.core import as_star, empty_star
from starfile_rs.components import _is_instance
from .constants import basic_single_quote, loop_double_quote, postprocess, rln31_style

def test_get_version():
    from starfile_rs import __version__

    assert isinstance(__version__, str)
    assert len(__version__) > 0
    assert __version__ != "unknown"
    assert __version__.count(".") >= 2

def test_repr():
    star_content = """
    data_single
    _item1 10
    _item2 "example"

    data_loop
    loop_
    _col1
    _col2
    1 "a"
    2 "b"
    3 "c"
    """
    star = read_star_text(textwrap.dedent(star_content))
    assert "SingleDataBlock" in repr(star)
    assert "LoopDataBlock" in repr(star)
    single_block = star.first()
    loop_block = star.nth(1)

    single_repr = repr(single_block)
    assert "SingleDataBlock" in single_repr
    assert "item1" in single_repr
    assert "item2" in single_repr
    assert "10" in single_repr
    assert "example" in single_repr

    loop_repr = repr(loop_block)
    assert "LoopDataBlock" in loop_repr

def test_trust_and_try():
    star_content = """
    data_single
    _item1 10
    _item2 "example"

    data_loop
    loop_
    _col1
    _col2
    1 "a"
    2 "b"
    3 "c"
    """
    star = read_star_text(textwrap.dedent(star_content))
    assert isinstance(star.first().trust_single(), SingleDataBlock)
    assert isinstance(star.nth(1).trust_loop(), LoopDataBlock)
    assert isinstance(star.first().trust_loop(), LoopDataBlock)
    assert star.nth(1).try_single() is None
    with pytest.raises(ValueError):
        star.nth(1).trust_single()
    assert star.nth(1).try_single() is None
    with pytest.raises(ValueError):
        star.nth(1).trust_single(allow_conversion=False)
    assert star.first().try_loop(allow_conversion=False) is None
    with pytest.raises(ValueError):
        star.first().trust_loop(allow_conversion=False)

def test_loop_to_single():
    star_content = """
    data_loop
    loop_
    _col1
    _col2
    1 a
    """
    star = read_star_text(textwrap.dedent(star_content))
    loop_block = star.first()
    assert isinstance(loop_block, LoopDataBlock)
    assert isinstance(loop_block.try_single(), SingleDataBlock)
    assert loop_block.try_single(False) is None
    single_block = loop_block.trust_single()
    with pytest.raises(ValueError):
        loop_block.trust_single(False)
    assert single_block.to_list() == [("col1", 1), ("col2", "a")]
    assert single_block["col1"] == 1
    assert single_block["col2"] == "a"

def test_to_dataframe():
    star_content = """
    data_single
    _item1 10
    _item2 example

    data_loop
    loop_
    _col1
    _col2
    _col3
    1 "a" -1.0
    2 b 0.0
    3 "c" 1.2e-3
    """

    star = read_star_text(textwrap.dedent(star_content))
    assert star.nth(0).to_pandas().columns.to_list() == ['item1', 'item2']
    assert star.nth(1).to_pandas().columns.to_list() == ['col1', 'col2', 'col3']
    assert star.nth(0).to_polars().columns == ['item1', 'item2']
    assert star.nth(1).to_polars().columns == ['col1', 'col2', 'col3']
    assert star.nth(0).to_numpy(structure_by="pandas").dtype.names == ('item1', 'item2')
    assert star.nth(0).to_numpy(structure_by="polars").dtype.names == ('item1', 'item2')
    assert star.nth(1).to_numpy(structure_by="pandas").dtype.names == ('col1', 'col2', 'col3')
    assert star.nth(1).to_numpy(structure_by="polars").dtype.names == ('col1', 'col2', 'col3')
    with pytest.raises(ValueError):
        star.nth(1).to_numpy(structure_by="numpy")

def test_single_block_construction():
    star = empty_star()
    star.with_single_block(
        name="single_0",
        data={"key1": 42, "key2": 3.14, "key3": "value"}
    )
    assert star["single_0"].name == "single_0"
    assert isinstance(single := star.nth(-1), SingleDataBlock)
    assert single.to_dict() == {"key1": 42, "key2": 3.14, "key3": "value"}

    star.with_single_block(
        name="single_1",
        data=[("key1", 1), ("key2", 2.0), ("key3", "value")]
    )
    assert star["single_1"].name == "single_1"
    assert isinstance(single := star.nth(-1), SingleDataBlock)
    assert single.to_list() == [("key1", 1), ("key2", 2.0), ("key3", "value")]

    star["single_0"] = {"new_key": "new_value"}
    assert list(star["single_0"]) == ["new_key"]

    with pytest.raises(KeyError):
        star["single_2"]
    assert star["single_0"]["new_key"] == "new_value"
    with pytest.raises(KeyError):
        star["single_0"]["key1"]

def test_single_block_construction_from_any():
    star = empty_star()
    star.with_single_block(name="single", data={"key1": 42})
    star["single"] = pd.DataFrame({"key1": [42], "key2": ["value"]})
    assert star["single"].trust_single().to_dict() == {"key1": 42, "key2": "value"}
    star["single"] = pl.DataFrame({"key1": [42], "key2": ["value"]})
    assert star["single"].trust_single().to_dict() == {"key1": 42, "key2": "value"}
    star["single"] = np.array([(42, "value")], dtype=[("key1", np.int32), ("key2", "U10")])
    assert star["single"].trust_single().to_dict() == {"key1": 42, "key2": "value"}

def test_single_block_from_any():
    # used by schema validation of single data models
    single = SingleDataBlock._from_any("p", pd.DataFrame({"a": [1], "b": ["x"]}))
    assert single.to_dict() == {"a": 1, "b": "x"}
    single = SingleDataBlock._from_any("p", pl.DataFrame({"a": [1], "b": ["x"]}))
    assert single.to_dict() == {"a": 1, "b": "x"}
    single = SingleDataBlock._from_any("n", np.array([[1, 2]]))
    assert single.to_dict() == {"column_0": 1, "column_1": 2}
    with pytest.raises(ValueError):
        SingleDataBlock._from_any("n", np.array([[1, 2], [3, 4]]))

def test_loop_block_from_rows():
    star = empty_star()
    star.with_loop_block("rows", [[1, 2.5], [3, 4.5]])
    loop = star["rows"].trust_loop()
    assert loop.columns == ["column_0", "column_1"]
    assert loop.to_pandas().to_dict("list") == {"column_0": [1, 3], "column_1": [2.5, 4.5]}
    with pytest.raises(TypeError):
        star.with_loop_block("scalar", 1)

def test_loop_block_construction():
    star = empty_star()

    # pandas
    star.with_loop_block(
        name="loop_0",
        data=pd.DataFrame({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
    )
    assert star["loop_0"].name == "loop_0"
    assert isinstance(loop := star.nth(-1), LoopDataBlock)
    assert loop.columns == ["col1", "col2"]
    assert loop.shape == (3, 2)

    # polars
    star.with_loop_block(
        name="loop_1",
        data=pl.DataFrame({"colA": [0.1, 0.2], "colB": ["x", "y"]})
    )
    assert star["loop_1"].name == "loop_1"
    assert isinstance(loop := star.nth(-1), LoopDataBlock)
    assert loop.columns == ["colA", "colB"]
    assert loop.shape == (2, 2)

    # numpy regular array
    star.with_loop_block(
        name="loop_2",
        data=np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float64)
    )
    assert star["loop_2"].name == "loop_2"
    assert isinstance(loop := star.nth(-1), LoopDataBlock)
    assert loop.columns == ["column_0", "column_1"]
    assert loop.shape == (3, 2)

    # numpy structured array
    dtype = np.dtype([("field1", np.int32), ("field2", np.float64)])
    data = np.array([(1, 0.1), (2, 0.2), (3, 0.3)], dtype=dtype)
    star.with_loop_block(
        name="loop_3",
        data=data
    )
    assert star["loop_3"].name == "loop_3"
    assert isinstance(loop := star.nth(-1), LoopDataBlock)
    assert loop.columns == ["field1", "field2"]
    assert loop.shape == (3, 2)

    # obj
    star_new = star.with_loop_block(
        name="loop_4",
        data={"a": [True, False], "b": ["yes", "no"]},
        inplace=False,
    )
    assert "loop_4" not in star
    assert star_new["loop_4"].name == "loop_4"
    assert star_new["loop_4"].trust_loop().shape == (2, 2)

    star_new["loop_5"] = star_new["loop_4"]
    star_new["loop_5"] = star_new["loop_4"].trust_loop().to_pandas()
    del star_new["loop_5"]
    assert "loop_5" not in star_new

    # scalar as array
    star.with_loop_block("loop_6", {"x": 1})
    assert star["loop_6"].trust_loop().to_pandas().equals(pd.DataFrame({"x": [1]}))

    star.with_loop_block("loop_6", {"x": "p", "y": "qq"})
    assert star["loop_6"].trust_loop().to_pandas().equals(pd.DataFrame({"x": ["p"], "y": ["qq"]}))

    with pytest.raises(TypeError):
        star_new.with_block(0)

    # dict is not sequence
    with pytest.raises(ValueError):
        star_new.with_loop_block(
            "loop_7", {"x": [0, 1, 2], "y": {"0": "a", "1": "b", "2": "c"}}
        )

def test_loop_block_construction_errors():
    star = empty_star()
    with pytest.raises(ValueError):  # mismatched lengths
        star.with_loop_block("a", {"x": [1], "y": [1, 2]})
    with pytest.raises(ValueError):  # mismatched lengths
        star.with_loop_block("a", {"x": 1, "y": [1, 2]})

def test_rename():
    data = """
    data_A
    _item 1
    _value "test"

    data_B
    loop_
    _col1
    _col2
    10 "x"
    20 "y"
    """

    star = read_star_text(textwrap.dedent(data))
    assert list(star.keys()) == ["A", "B"]
    assert star["A"].name == "A"
    assert star["B"].name == "B"

    star.rename({"A": "renamed_A", "B": "renamed_B"})
    assert list(star.keys()) == ["renamed_A", "renamed_B"]
    assert star["renamed_A"].name == "renamed_A"
    assert star["renamed_B"].name == "renamed_B"


def test_rename_columns():
    data = """
    data_A
    _item 1
    _value "test"

    data_B
    loop_
    _col1
    _col2
    10 "x"
    20 "y"
    """

    star = read_star_text(textwrap.dedent(data))

    single = star.first().trust_single()
    assert single.columns == ["item", "value"]
    assert single.to_polars().columns == ["item", "value"]
    single.columns = ["new_item", "new_value"]
    assert single.columns == ["new_item", "new_value"]
    assert single.to_polars().columns == ["new_item", "new_value"]

    loop = star.nth(1)
    assert loop.columns == ["col1", "col2"]
    assert loop.to_polars().columns == ["col1", "col2"]
    loop.columns = ["new_col1", "new_col2"]
    assert loop.columns == ["new_col1", "new_col2"]
    assert loop.to_polars().columns == ["new_col1", "new_col2"]

def test_to_numeric_array():
    data = """
    data_
    loop_
    _X
    _Y
    1.0 2.0
    3.0 4.0
    5.0 6.0
    """
    star = read_star_text(textwrap.dedent(data))
    arr = star.first().to_numpy()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (3, 2)
    assert_allclose(arr, np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))

def test_from_numpy_shape_check():
    data = np.array([[1, 2, 3], [4, 5, 6]])
    LoopDataBlock.from_numpy("name", data)  # Should not raise
    LoopDataBlock.from_numpy("name", data, columns=["A", "B", "C"])  # Should not raise
    with pytest.raises(ValueError):
        LoopDataBlock.from_numpy("name", data, columns=["A", "B"])
    with pytest.raises(ValueError):
        LoopDataBlock.from_numpy("name", data[..., None], columns=["A", "B", "C"])

def test_try_nth():
    star = as_star({"a": pl.DataFrame({"x": [1, 2], "y": ["a", "b"]})})
    star.nth(0)  # Should not raise
    with pytest.raises(IndexError):
        star.nth(1)
    assert star.try_nth(1) is None
    assert star.try_first() is not None

def test_as_star_kwargs():
    star = as_star(
        block_1={"a": 1, "b": "text"},
        block_2=pd.DataFrame({"x": [0.1, 0.2], "y": ["p", "q"]}),
        block_3=pl.DataFrame({"m": [10, 20, 30], "n": [True, False, True]}),
        block_4={"x": 1},
    )
    assert list(star.keys()) == ["block_1", "block_2", "block_3", "block_4"]
    with pytest.raises(TypeError):
        # cannot use both positional and keyword arguments
        star = as_star(
            {"b": {"x": 1}},
            block_1={"a": 1, "b": "text"},
        )
    with pytest.raises(TypeError):
        as_star()
    assert isinstance(as_star(star), type(star))

def test_as_star_duplicate():
    data = np.array([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        as_star(
            [
                LoopDataBlock.from_numpy("name", data, columns=["A", "B"]),
                LoopDataBlock.from_numpy("name", data, columns=["A", "B"]),
            ]
        )
    with pytest.raises(TypeError):
        as_star([1, 2, 3])

def test_as_star_sequence_of_blocks():
    star = read_star_text("data_a\n\n_x 1\n\ndata_b\n\nloop_\n_y\n1\n2\n")
    blocks = list(star.values())
    for seq in [blocks, tuple(blocks)]:
        out = as_star(seq)
        assert list(out.keys()) == ["a", "b"]
        assert all(o is b for o, b in zip(out.values(), blocks))
        assert out.to_string() == star.to_string()

    # non-block items are named by their index
    mixed = as_star([blocks[0], pd.DataFrame({"z": [3]})])
    assert list(mixed.keys()) == ["a", "1"]
    assert [b.name for b in mixed.values()] == ["a", "1"]
    assert len(as_star([])) == 0

def test_as_star_sequence_name_collision():
    block = LoopDataBlock.from_numpy("1", np.array([[1, 2]]), columns=["A", "B"])
    # the block named "1" collides with the index-based name of the DataFrame
    with pytest.raises(ValueError):
        as_star([block, pd.DataFrame({"z": [3]})])
    with pytest.raises(ValueError):
        as_star([block, block])

def test_clone():
    star = as_star(
        block_1={"a": 1, "b": "text"},
        block_2=pd.DataFrame({"x": [0.1, 0.2], "y": ["p", "q"]}),
    )
    assert star.nth(0).clone().columns == ["a", "b"]
    assert star.nth(1).clone().columns == ["x", "y"]

def test_sliced_block_clone_and_single():
    block = as_star(pd.DataFrame({"v": list(range(10))})).first().trust_loop()
    cloned = block.slice(5, 3).clone()
    assert len(cloned) == 3
    assert cloned.to_pandas()["v"].tolist() == [5, 6, 7]
    assert cloned.slice(1, 2).clone().to_pandas()["v"].tolist() == [6, 7]
    assert block.slice(4, 1).trust_single().to_dict() == {"v": 4}
    assert block.slice(4, 2).try_single() is None

def test_single_loop_conversion_keeps_quoted_values():
    star = read_star_text("data_x\n\nloop_\n_a\n_b\n'p q' 1\n")
    assert star["x"].trust_single().to_dict() == {"a": "p q", "b": 1}

    data = {"comment": "a b", "empty": "", "quoted": 'say "hi"', "n": 1}
    single = as_star(s=data)["s"].trust_single()
    loop = single.trust_loop()
    assert loop.trust_single().to_dict() == data
    df = loop.to_pandas()
    assert df["comment"][0] == "a b"
    assert df["n"][0] == 1

def test_setitem_block_uses_key():
    star = as_star(a={"k": 1})
    block = as_star(pd.DataFrame({"x": [1, 2]})).first()
    assert block.name == ""
    star["new"] = block
    assert list(star.keys()) == ["a", "new"]
    assert star["new"].name == "new"
    assert block.name == ""  # the caller's block is not renamed
    assert "data_new\n" in star.to_string()

    same = star["new"]
    star["new"] = same  # same name: stored as is
    assert star["new"] is same

    sliced = block.trust_loop().slice(1, 1)
    star["sliced"] = sliced
    assert star["sliced"].trust_loop().to_pandas()["x"].tolist() == [2]

@pytest.mark.parametrize(
    "path",
    [
        basic_single_quote,
        loop_double_quote,
        postprocess,
        rln31_style,
    ]
)
def test_compat(path, tmpdir):
    star = compat.read(path, df="pandas")
    compat.write(star, tmpdir / "out.star")
    star = compat.read(path, df="polars")
    compat.write(star, tmpdir / "out.star")
    star = compat.read(path, always_dict=True)
    assert isinstance(star, compat.CachedDict)
    compat.write(star, tmpdir / "out.star")
    star = compat.read(path, read_n_blocks=1)
    compat.write(star, tmpdir / "out.star")

    with pytest.raises(ValueError):
        compat.read(path, df="unsupported_df")

@pytest.mark.parametrize("df", ["pandas", "polars"])
def test_compat_cache(df):
    star = compat.read(postprocess, always_dict=True, df=df)
    assert isinstance(star, compat.CachedDict)
    assert len(star) == 3
    assert list(star) == ["general", "fsc", "guinier"]
    assert len(star._cache) == 0
    assert "fsc" in star
    assert len(star._cache) == 0
    fsc = star["fsc"]
    assert "fsc" in star._cache
    if df == "pandas":
        assert isinstance(fsc, pd.DataFrame)
    else:
        assert isinstance(fsc, pl.DataFrame)
    assert star["fsc"] is fsc  # from cache
    del star["fsc"]
    assert len(star._cache) == 0
    with pytest.raises(KeyError):
        star["fsc"]
    star["fsc"] = fsc
    assert "fsc" in star

    assert "general" not in star._cache
    assert isinstance(star["general"], dict)
    assert "general" in star._cache

def test_cache_dict_repr():
    star = compat.read(postprocess, always_dict=True)
    repr_str = repr(star)
    assert "CachedDict" in repr_str
    assert "blocks=" in repr_str
    star._repr_html_()
    assert star._ipython_key_completions_() == list(star.keys())

def test_ipython_methods():
    star = as_star(
        block_1={"a": 1, "b": "text"},
        block_2=pd.DataFrame({"x": [0.1, 0.2], "y": ["p", "q"]}),
    )
    assert star._ipython_key_completions_() == ["block_1", "block_2"]
    assert star.nth(0)._ipython_key_completions_() == ["a", "b"]
    assert star.nth(1)._ipython_key_completions_() == ["x", "y"]

def test_comment():
    star = empty_star()
    comment = "This is a comment line."
    out = star.to_string(comment=comment)
    assert out.startswith("# " + comment)

def test_to_string():
    star = empty_star()
    star["single"] = {"key": "value"}
    star["loop"] = pd.DataFrame({"col1": [1, 2], "col2": ["a", "b"]})
    assert star["single"].to_string(block_title=False).startswith("_key")
    assert star["single"].to_string(block_title=True).startswith("data_single\n")
    assert star["loop"].to_string(block_title=False).startswith("loop_\n")
    assert star["loop"].to_string(block_title=True).startswith("data_loop\n")
    assert star["loop"].to_string(column_numbering=False).startswith(
        "data_loop\n\nloop_\n_col1\n_col2\n"
    )

def test_isinstance_check():
    assert _is_instance(pd.DataFrame({"a": [1]}), "pandas", "DataFrame")
    assert _is_instance(pl.DataFrame({"a": [1]}), "polars", "DataFrame")
    assert _is_instance(np.array([1, 2, 3]), "numpy", "ndarray")

def test_similar_types():
    assert not _is_instance(pd.Series([1, 2, 3]), "pandas", "DataFrame")
    class WeirdClass:
        __module__ = 0  # wrong type

    assert not _is_instance(WeirdClass(), "pandas", "DataFrame")

def test_html():
    star = as_star(
        single_block={"key1": 42, "key2": "some_value"},
        loop_block=pd.DataFrame({"col1": [164, 294], "col2": ["aaaa", "bbbbb"]}),
    )
    html_output = star._repr_html_()
    assert "key1" in html_output
    assert "key2" in html_output
    assert "col1" in html_output
    assert "col2" in html_output
    assert "42" in html_output
    assert "some_value" in html_output
    assert "164" in html_output
    assert "294" in html_output
    assert "aaaa" in html_output
    assert "bbbbb" in html_output

    html_single = star["single_block"].trust_single()._repr_html_()
    html_loop = star["loop_block"].trust_loop()._repr_html_()
    assert "key1" in html_single
    assert "key2" in html_single
    assert "col1" in html_loop
    assert "col2" in html_loop
    assert "42" in html_single
    assert "some_value" in html_single
    assert "164" in html_loop
    assert "94" in html_loop
    assert "aaaa" in html_loop
    assert "bbbbb" in html_loop

def test_very_long_html():
    from starfile_rs import _repr
    star = empty_star()
    for i in range(200):
        star.with_single_block(name=f"block_{i}", data={"key": i})
    assert "100 more blocks" in _repr.html_block(star, max_blocks=100)
    assert "more blocks" not in _repr.html_block(star, max_blocks=200)

def test_html_escape():
    star = as_star(
        {"<blk>": pd.DataFrame({"a<b": [1.0, None], "c": ["x", "y&z"]})}
    )
    for html in [star._repr_html_(), star["<blk>"]._repr_html_()]:
        assert "&lt;NA&gt;" in html  # missing values are written as <NA>
        assert "<NA>" not in html
        assert "a&lt;b" in html
        assert "y&amp;z" in html
        assert "<blk>" not in html

def test_html_quoted_values():
    star = read_star_text(
        "data_q\n\nloop_\n_rlnA\n_rlnB\n_rlnC\n"
        "'p q' 1 \"\"\n"
        "\"r's t\" 2 'unclosed\n"
    )
    html = star._repr_html_()
    assert html.count("<td>") == 6
    assert "<td>p q</td>" in html
    assert "<td></td>" in html
    assert "<td>r&#39;s t</td>" in html
    assert "<td>&#39;unclosed</td>" in html

def test_html_sliced_block():
    block = as_star(pd.DataFrame({"idx": [f"row{i}" for i in range(10)]})).first()
    sliced = block.trust_loop().slice(5, 3)
    for html in [sliced._repr_html_(), as_star({"s": sliced})._repr_html_()]:
        for i in range(10):
            assert (f"<td>row{i}</td>" in html) == (5 <= i < 8)

def test_html_truncation():
    block = as_star(pd.DataFrame({"x": [1, 2, 3]})).first()
    assert "more row" not in block._html_table(3)
    assert "1 more row)" in block._html_table(2)
    assert "2 more rows" in block._html_table(1)
    assert "1 more row)" in block.trust_loop().slice(1, 2)._html_table(1)

def test_html_style_is_scoped():
    import re

    star = as_star(single={"k": 1}, loop=pd.DataFrame({"x": [1]}))
    for html in [star._repr_html_(), star["single"]._repr_html_()]:
        styles = re.findall(r"<style>(.*?)</style>", html, re.S)
        assert styles
        for css in styles:
            for selectors in re.findall(r"([^{}]+)\{", css):
                for selector in selectors.split(","):
                    assert selector.strip().startswith(".starfile-rs-repr")

def test_slice_large_block():
    star = empty_star()
    num_rows = 100_000
    star.with_loop_block(
        name="large_loop",
        data=pd.DataFrame({"index": np.arange(num_rows)})
    )
    large_loop = star["large_loop"].trust_loop()
    sliced_loop = large_loop.slice(10_000, 5)
    assert sliced_loop.shape == (5, 1)
    df = sliced_loop.to_pandas()
    assert df["index"].tolist() == [10000, 10001, 10002, 10003, 10004]
    with pytest.raises(IndexError):
        large_loop.slice(num_rows + 1, 1)
    assert sliced_loop.slice(1, 3).shape == (3, 1)
    assert sliced_loop.slice(1, 3).slice(0, 2).shape == (2, 1)

def test_construct_empty_loop_block():
    block = LoopDataBlock.from_pandas("empty", pd.DataFrame(columns=["col1", "col2"]))
    assert block.name == "empty"
    assert block.columns == ["col1", "col2"]
    assert block.shape == (0, 2)

    block = LoopDataBlock.from_pandas("empty", pd.DataFrame(columns=[]))
    assert block.name == "empty"
    assert block.columns == []
    assert block.shape == (0, 0)
