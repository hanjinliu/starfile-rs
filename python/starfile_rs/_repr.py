from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starfile_rs.components import DataBlock
    from starfile_rs.core import StarDict

# Every rule is scoped by the wrapper class so that it does not leak into other
# outputs of the notebook. Text color is inherited and backgrounds are translucent
# grays, so the output stays readable in both light and dark themes.
_STYLE = """<style>
.starfile-rs-repr table { border-collapse: collapse; color: inherit; }
.starfile-rs-repr table th, .starfile-rs-repr table td {
    border: 1px solid rgba(127, 127, 127, 0.35);
    padding: 4px;
    color: inherit;
}
.starfile-rs-repr summary {
    background-color: rgba(127, 127, 127, 0.15);
    padding: 3px;
    cursor: pointer;
    border-radius: 4px;
}
.starfile-rs-repr .starfile-rs-block {
    font-family: monospace;
    background-color: rgba(127, 127, 127, 0.06);
    padding: 4px;
    border-radius: 4px;
    overflow-x: auto;
}
</style>"""


def html_block(star: StarDict, max_blocks: int = 20000, max_lines: int = 60) -> str:
    """Generate HTML representation for all the data blocks of a STAR file."""
    html_parts = ['<div class="starfile-rs-repr">', _STYLE]
    for i_block, (name, block) in enumerate(star.items()):
        html_parts.append(
            _SECTION_FORMAT.format(
                name=escape(name), block_html=block._html_table(max_lines)
            )
        )
        if i_block + 1 >= max_blocks and (num_rest := len(star) - max_blocks) > 0:
            html_parts.append(f"<p>... (truncated, {num_rest} more blocks)</p>")
            break
    html_parts.append("</div>")
    return "".join(html_parts)


def html_data_block(block: DataBlock, max_lines: int = 200) -> str:
    """Generate HTML representation for a single data block."""
    return (
        f'<div class="starfile-rs-repr">{_STYLE}<h4>{escape(block.name)}</h4>'
        f'<div class="starfile-rs-block">{block._html_table(max_lines)}</div></div>'
    )


_SECTION_FORMAT = """
<details open>
    <summary><b>{name}</b></summary>
    <div class="starfile-rs-block">{block_html}</div>
</details>
"""
