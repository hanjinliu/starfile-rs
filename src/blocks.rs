use std::io;

use pyo3::prelude::*;
use crate::err::{err_internal};

const SINGLE_QUOTE: u8 = b'\'';
const DOUBLE_QUOTE: u8 = b'"';
const NEW_LINE: u8 = b'\n';

#[pyclass]
pub struct DataBlock {
    pub name: String,
    pub block_type: BlockData,
}

#[pyclass]
pub enum BlockType {
    Simple,
    Loop,
}

#[pymethods]
impl BlockType {
    pub fn is_loop(&self) -> bool {
        matches!(self, BlockType::Loop)
    }
}

impl DataBlock {
    pub fn new(name: String, block_type: BlockData) -> Self {
        DataBlock { name, block_type }
    }
}

#[pymethods]
impl DataBlock {
    #[staticmethod]
    pub fn construct_single_block(name: String, scalars: Vec<(String, String)>) -> Self {
        let scalars = scalars
            .into_iter()
            .map(|(n, v)| Scalar::new(n, v))
            .collect();
        DataBlock::new(name.clone(), BlockData::Simple(scalars))
    }

    #[staticmethod]
    pub fn construct_loop_block(
        name: String,
        columns: Vec<String>,
        content: Vec<u8>,
        offsets: Vec<usize>,
    ) -> Self {
        let loop_data = LoopData::new(columns, content, offsets);
        DataBlock::new(name.clone(), BlockData::Loop(loop_data))
    }

    #[staticmethod]
    pub fn construct_loop_block_from_bytes(
        name: String,
        columns: Vec<String>,
        content: Vec<u8>,  // contains new line characters
        num_rows: usize,
    ) -> Self {
        let mut offsets = Vec::with_capacity(num_rows + 1);
        offsets.push(0);
        let mut current_offset: usize = 0;

        // Strip trailing newline if present
        let content_slice = if !content.is_empty() && content[content.len() - 1] == NEW_LINE {
            &content[..content.len() - 1]
        } else {
            &content[..]
        };

        if !content.is_empty() {
            for line in content_slice.split(|&b| b == NEW_LINE) {
                current_offset += line.len() + 1; // +1 for newline
                offsets.push(current_offset);
            }
        }
        if offsets.len() != num_rows + 1 {
            panic!("{} rows expected but got {}", num_rows, offsets.len() - 1);
        }  // this should never happen
        let loop_data = LoopData::new(columns, content, offsets);
        DataBlock::new(name.clone(), BlockData::Loop(loop_data))
    }

    /// Get the name of the data block
    pub fn name(&self) -> String {
        self.name.clone()
    }

    pub fn set_name(&mut self, name: String) {
        self.name = name;
    }

    pub fn column_names(&self) -> PyResult<Vec<String>> {
        match &self.block_type {
            BlockData::Simple(scalars) => {
                let names = scalars.iter().map(|s| s.name.clone()).collect();
                Ok(names)
            }
            BlockData::Loop(loop_data) => {
                Ok(loop_data.columns.clone())
            }
            BlockData::EOF => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "EOF block has no columns",
            )),
        }
    }

    pub fn set_column_names(&mut self, names: Vec<String>) -> PyResult<()> {
        match &mut self.block_type {
            BlockData::Loop(loop_data) => {
                if names.len() != loop_data.columns.len() {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "Number of names does not match number of columns.",
                    ));
                }
                loop_data.columns = names;
                Ok(())
            }
            BlockData::Simple(simple_data) => {
                if names.len() != simple_data.len() {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "Number of names does not match number of scalars.",
                    ));
                }
                for (scalar, name) in simple_data.iter_mut().zip(names.iter()) {
                    scalar.name = name.clone();
                }
                Ok(())
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a loop data block",
            )),
        }
    }

    pub fn single_to_list(&self) -> PyResult<Vec<(String, String)>> {
        match &self.block_type {
            BlockData::Simple(scalars) => {
                let mut result = Vec::new();
                for scalar in scalars {
                    result.push((scalar.name.clone(), scalar.value.clone()));
                }
                Ok(result)
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a simple data block",
            )),
        }
    }

    pub fn loop_columns(&self) -> PyResult<Vec<String>> {
        match &self.block_type {
            BlockData::Loop(loop_data) => {
                Ok(loop_data.columns.clone())
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a loop data block",
            )),
        }
    }

    pub fn loop_offsets(&self) -> PyResult<Vec<usize>> {
        match &self.block_type {
            BlockData::Loop(loop_data) => {
                Ok(loop_data.content.offsets.clone())
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a loop data block",
            )),
        }
    }

    /// Get the raw byte content of the loop data block
    /// This is mainly for cloning blocks and text viewing purposes; for data
    /// processing, use `loop_content_with_sep`.
    pub fn loop_content(
        &self,
        start: usize,
        end: usize,
    ) -> PyResult<&[u8]> {
        match &self.block_type {
            BlockData::Loop(loop_data) => {
                let slice = loop_data.content.data_sliced(start, end)?;
                Ok(slice)
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a loop data block",
            )),
        }
    }

    /// Standardize loop content by replacing multiple spaces with a single specified
    /// separator, from start to end row positions.
    pub fn loop_content_with_sep(
        &self,
        sep: u8,
        start: usize,
        end: usize,
    ) -> PyResult<Vec<u8>> {
        match &self.block_type {
            BlockData::Loop(loop_data) => {
                let slice = loop_data.content.data_sliced(start, end)?;
                let replaced = replace_multispaces(slice, sep);
                Ok(replaced)
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a loop data block",
            )),
        }
    }

    /// Copy the rows `start..end` of the loop data block into a new data block.
    pub fn loop_copy(&self, start: usize, end: usize) -> PyResult<DataBlock> {
        match &self.block_type {
            BlockData::Loop(loop_data) => {
                let content = loop_data.content.data_sliced(start, end)?.to_vec();
                let all_offsets = &loop_data.content.offsets;
                let offsets = all_offsets[start..=end]
                    .iter()
                    .map(|offset| offset - all_offsets[start])
                    .collect();
                let new_data = LoopData::new(loop_data.columns.clone(), content, offsets);
                Ok(DataBlock::new(self.name.clone(), BlockData::Loop(new_data)))
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a loop data block",
            )),
        }
    }

    pub fn loop_nrows(&self) -> PyResult<usize> {
        match &self.block_type {
            BlockData::Loop(loop_data) => {
                Ok(loop_data.num_rows())
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a loop data block",
            )),
        }
    }

    pub fn as_single(&self) -> PyResult<DataBlock> {
        match &self.block_type {
            BlockData::Loop(loop_data) => {
                if loop_data.num_rows() != 1 {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "Cannot convert loop data block with multiple rows to single data block.",
                    ));
                }
                // trust there is only one line
                let first_line = loop_data.content.line(0)?;
                let values = split_star_values(first_line);
                // convert to scalars
                let mut scalars = Vec::new();
                for (name, value) in loop_data.columns.iter().zip(values) {
                    scalars.push(Scalar::new(name.clone(), value.to_string()));
                }
                Ok(DataBlock::new(self.name.clone(), BlockData::Simple(scalars)))
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a loop data block",
            )),
        }
    }

    pub fn as_loop(&self) -> PyResult<DataBlock> {
        match &self.block_type {
            BlockData::Simple(scalars) => {
                let columns = scalars
                    .iter()
                    .map(|s| s.name.clone())
                    .collect();
                let content = scalars
                    .iter()
                    .map(|s| quote_star_value(&s.value))
                    .collect::<Vec<String>>().join(" ");
                let offsets = vec![0, content.len()];
                let loop_data = LoopData::new(columns, content.into_bytes(), offsets);
                Ok(DataBlock::new(self.name.clone(), BlockData::Loop(loop_data)))
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Not a simple data block",
            )),
        }
    }

    pub fn block_type(&self) -> BlockType {
        match &self.block_type {
            BlockData::EOF => panic!("EOF block has no type"),
            BlockData::Simple(_) => BlockType::Simple,
            BlockData::Loop(_) => BlockType::Loop,
        }
    }

    /// Render the data block as an HTML table.
    ///
    /// For loop blocks, only the rows in `start..end` are rendered, and at most
    /// `max_lines` of them are shown. Names and values are HTML-escaped. Styling is
    /// left to the caller.
    #[pyo3(signature = (max_lines, start = 0, end = None))]
    pub fn to_html(&self, max_lines: usize, start: usize, end: Option<usize>) -> PyResult<String> {
        match &self.block_type {
            BlockData::Loop(loop_data) => {
                let end = end.unwrap_or(usize::MAX).min(loop_data.num_rows());
                let start = start.min(end);
                let shown_end = end.min(start.saturating_add(max_lines));
                let mut html = String::new();
                html.push_str("<table>\n<tr>");
                for col in &loop_data.columns {
                    html.push_str("<th>");
                    push_html_escaped(&mut html, col);
                    html.push_str("</th>");
                }
                html.push_str("</tr>\n");
                for row in start..shown_end {
                    html.push_str("<tr>");
                    for value in split_star_values(loop_data.content.line(row)?) {
                        html.push_str("<td>");
                        push_html_escaped(&mut html, value);
                        html.push_str("</td>");
                    }
                    html.push_str("</tr>\n");
                }
                let remaining = end - shown_end;
                if remaining > 0 {
                    html.push_str(&format!(
                        "<tr><td colspan=\"{}\">... ({} more row{})</td></tr>\n",
                        loop_data.columns.len().max(1),
                        remaining,
                        if remaining == 1 { "" } else { "s" },
                    ));
                }
                html.push_str("</table>");
                Ok(html)
            }
            BlockData::Simple(scalars) => {
                let mut html = String::new();
                html.push_str("<table>\n");
                for scalar in scalars {
                    html.push_str("<tr><th>");
                    push_html_escaped(&mut html, &scalar.name);
                    html.push_str("</th><td>");
                    push_html_escaped(&mut html, &scalar.value);
                    html.push_str("</td></tr>\n");
                }
                html.push_str("</table>");
                Ok(html)
            }
            BlockData::EOF => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "EOF block cannot be converted to HTML",
            )),
        }
    }
}

pub enum BlockData {
    EOF,
    Simple(Vec<Scalar>),
    Loop(LoopData),
}

impl BlockData {
    pub fn is_eof(&self) -> bool {
        matches!(self, BlockData::EOF)
    }
}

pub struct LoopData{
    columns: Vec<String>,
    content: ByteArray,
}

impl LoopData {
    pub fn new(
        columns: Vec<String>,
        content: Vec<u8>,
        offsets: Vec<usize>,
    ) -> Self {
        LoopData {
            columns,
            content: ByteArray::new(content, offsets),
        }
    }

    pub fn new_empty(columns: Vec<String>) -> Self {
        LoopData {
            columns,
            content: ByteArray::new(Vec::new(), vec![0]),
        }
    }

    pub fn num_rows(&self) -> usize {
        self.content.offsets.len() - 1
    }
}

#[derive(Clone)]
pub struct Scalar {
    name: String,
    value: String,
}

impl Scalar {
    pub fn new(name: String, value: String) -> Self {
        Scalar { name, value }
    }

    /// Parse a line to a Scalar
    pub fn from_line(line: &str) -> Self {
        let parts: Vec<&str> = line.splitn(2, char::is_whitespace).collect();
        if parts.len() >= 2 {
            let val_str = parts[1].trim();
            // trim quotes if present
            let val_str_normed = if val_str.starts_with('"') && val_str.ends_with('"') {
                &val_str[1..val_str.len()-1]
            } else if val_str.starts_with('\'') && val_str.ends_with('\'') {
                &val_str[1..val_str.len()-1]
            } else {
                val_str
            };
            Scalar::new(parts[0][1..].to_string(), val_str_normed.to_string())
        } else {
            Scalar::new(parts[0][1..].to_string(), String::new())
        }
    }

}

struct ByteArray {
    data: Vec<u8>,  // lines of bytes, as flat vector, should contain \n
    offsets: Vec<usize>, // starting offsets of each line, contains 0 and len(data)
}

impl ByteArray {
    pub fn new(data: Vec<u8>, offsets: Vec<usize>) -> Self {
        ByteArray { data, offsets }
    }

    /// Return the `i`-th line as &str without validating the other lines.
    pub fn line(&self, i: usize) -> io::Result<&str> {
        if i + 1 >= self.offsets.len() {
            return Err(err_internal());
        }
        let start_offset = self.offsets[i].min(self.data.len());
        let end_offset = self.offsets[i + 1].min(self.data.len());
        std::str::from_utf8(&self.data[start_offset..end_offset]).map_err(|_| err_internal())
    }

    pub fn data_sliced(&self, start: usize, end: usize) -> io::Result<&[u8]> {
        if start > end || end >= self.offsets.len() {
            return Err(err_internal());
        }
        let start_offset = self.offsets[start];
        let end_offset = self.offsets[end];
        Ok(&self.data[start_offset..end_offset])
    }
}

/// This function normalizes csv strings by:
/// - replacing multiple consecutive whitespace characters with a single specified
///   single byte separator.
/// - replacing single quotes with double quotes.
pub fn replace_multispaces(bytearray: &[u8], sep: u8) -> Vec<u8> {
    let mut new_data = Vec::with_capacity(bytearray.len());
    let mut in_whitespace = false;
    let mut is_start = true;
    for &byte in bytearray {
        if byte == NEW_LINE {
            // Strip trailing whitespace before newline
            strip_end_whitespace(&mut new_data);
            new_data.push(NEW_LINE);
            in_whitespace = false;
            is_start = true;
        } else if byte.is_ascii_whitespace() {
            if !in_whitespace && !is_start {
                new_data.push(sep);
                in_whitespace = true;
                is_start = false;
            }
        } else {
            // Replace single quotes with double quotes
            if byte == SINGLE_QUOTE {
                new_data.push(DOUBLE_QUOTE);
            } else {
                new_data.push(byte);
            }
            in_whitespace = false;
            is_start = false;
        }
    }

    // Strip trailing whitespace at end of data
    strip_end_whitespace(&mut new_data);
    new_data
}

/// Split a row of a loop block into values, following the STAR quoting rule.
///
/// A value that starts with a quote (`'` or `"`) ends at the next matching quote
/// followed by whitespace or the end of the line, so it can contain whitespace and
/// the other quote character. The surrounding quotes are removed. A quote that is
/// never closed keeps the rest of the line as is.
fn split_star_values(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut values = Vec::new();
    let mut i = 0;
    loop {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = bytes[i];
        if first == SINGLE_QUOTE || first == DOUBLE_QUOTE {
            let closing = (i + 1..n).find(|&j| {
                bytes[j] == first && (j + 1 == n || bytes[j + 1].is_ascii_whitespace())
            });
            match closing {
                Some(j) => {
                    values.push(&line[i + 1..j]);
                    i = j + 1;
                }
                None => {
                    values.push(line[i..].trim_end());
                    break;
                }
            }
        } else {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            values.push(&line[start..i]);
        }
    }
    values
}

/// Quote a value so that `split_star_values` reads it back as is.
///
/// Empty values and values containing whitespace are quoted with `"`, or with `'`
/// if the value contains `"`.
fn quote_star_value(value: &str) -> String {
    if !value.is_empty() && !value.bytes().any(|b| b.is_ascii_whitespace()) {
        return value.to_string();
    }
    if value.contains('"') {
        format!("'{}'", value)
    } else {
        format!("\"{}\"", value)
    }
}

/// Append `s` to `out` with HTML special characters escaped.
fn push_html_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
}

fn strip_end_whitespace(data: &mut Vec<u8>) {
    while let Some(&last) = data.last() {
        if last.is_ascii_whitespace() {
            data.pop();
        } else {
            break;
        }
    }
}
