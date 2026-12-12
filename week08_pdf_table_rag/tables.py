"""Table parsing, normalization and chunking for the fixed PDF experiment."""
from dataclasses import dataclass
import html
import re
import unicodedata

SIZE, OVERLAP, TOP_K = 500, 50, 3
TOKEN = re.compile(r"[a-z]+[0-9]*|\d+|[\u3400-\u9fff]")
ROW = re.compile(r"(?m)^[ \t]*\|[^\n]*\|[ \t]*$")
SEPARATOR = re.compile(r":?-{2,}:?")
NUM = re.compile(r"(?<![\d.,])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d|[,.]\d)")


def clean(text):
    text = html.unescape(re.sub(r"<br\s*/?>", " ", text, flags=re.I))
    text = re.sub(r"<sup>\s*(\d+)\s*</sup>", r"^\1", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + unicodedata.normalize("NFKC", m[0]), text)
    return unicodedata.normalize("NFKC", text).replace("−", "-").replace("–", "-").casefold()


def key(text):
    return re.sub(r"[\W_]+", "", math_text(text).replace("^", "").replace(r"\downarrow", "").replace(r"\uparrow", "")).replace("readingorderedit", "readorderedit")


def math_text(text):
    text = clean(text).replace(r"\times", "×").replace(r"\cdot", "×")
    text = re.sub(r"\\(?:left|right|textbf|mathbf|mathcal|mathrm|text|displaystyle)\b", "", text)
    text = text.replace(r"\{", "{").replace(r"\}", "}")
    text = re.sub(r"(?<=\d)\s+(?=[\d+-])", "\x00", text.replace("*", "").replace("\x60", ""))
    return re.sub(r"[\s{}_$*\x60]", "", text).replace("\x00", " ")


def value_pattern(value):
    if re.fullmatch(r"-?[\d,.]+", value):
        target = value.replace(",", "")
        return lambda text: any(m[0].replace(",", "") == target for m in NUM.finditer(clean(text)))
    target = math_text(value).replace("×", "[×x]")
    if "[×x]" in target:
        target = "[×x]".join(re.escape(part) for part in target.split("[×x]"))
    else:
        target = re.escape(target)
    regex = re.compile(r"(?<![\d.])" + target + r"(?!\d|[.,]\d)")
    return lambda text: bool(regex.search(math_text(text)))


@dataclass(frozen=True)
class Cell:
    text: str
    start: int
    end: int


def pipe_tables(text):
    block = []
    end = 0
    for match in ROW.finditer(text):
        if block and text[end:match.start()] != "\n":
            yield block
            block = []
        cells = match[0].strip()[1:-1].split("|")
        block.append([Cell(x.strip(), match.start(), match.end()) for x in cells])
        end = match.end()
    if block:
        yield block


def html_tables(text):
    for table in re.finditer(r"<table\b[^>]*>((?:(?!<table\b)[\s\S])*?)</table\s*>", text, re.I):
        pending = {}
        grid = []
        header_rows = set()
        for number, row in enumerate(re.finditer(r"<tr\b[^>]*>([\s\S]*?)</tr\s*>", table[1], re.I)):
            cells = {column: cell for column, (cell, expiry) in pending.items() if expiry >= number}
            pending = {column: item for column, item in pending.items() if item[1] >= number}
            saw_header = False
            saw_data = False
            column = 0
            for tag in re.finditer(r"<(th|td)\b([^>]*)>([\s\S]*?)</\1\s*>", row[1], re.I):
                saw_header |= tag[1].lower() == "th"
                saw_data |= tag[1].lower() == "td"
                cell = Cell(tag[3], table.start(1) + row.start(), table.start(1) + row.end())
                def span(attribute):
                    match = re.search(attribute + r"""\s*=\s*['"]?(\d{1,3})\b""", tag[2], re.I)
                    return max(1, min(64, int(match[1]))) if match else 1
                width, height = span("colspan"), span("rowspan")
                while any(index in cells for index in range(column, column + width)):
                    column += 1
                for index in range(column, column + width):
                    cells[index] = cell
                    if height > 1:
                        pending[index] = (cell, number + height - 1)
                column += width
            if cells:
                empty = Cell("", table.start(1) + row.start(), table.start(1) + row.end())
                grid.append([cells.get(i, empty) for i in range(max(cells) + 1)])
                if saw_header and not saw_data:
                    header_rows.add(len(grid) - 1)
        yield grid, header_rows


@dataclass(frozen=True)
class Table:
    headings: list
    body: list
    start: int
    end: int


def header_columns(rows, width):
    """Resolve blank Markdown group cells only above an explicit leaf heading."""
    matrix = [[row[i] if i < len(row) else None for i in range(width)] for row in rows]
    for level, row in enumerate(matrix[:-1]):
        parent = None
        for i, cell in enumerate(row):
            if cell and key(cell.text):
                parent = cell
            elif parent and any(lower[i] and key(lower[i].text)
                                for lower in matrix[level + 1:]):
                row[i] = parent
    columns = []
    for i in range(width):
        distinct = {}
        for row in matrix:
            if row[i] and key(row[i].text):
                distinct.setdefault(key(row[i].text), row[i])
        columns.append(list(distinct.values()))
    return columns


def leaf_row(upper, lower):
    """Detect a second heading row from grid structure, without metric vocabulary."""
    if len(upper) != len(lower) or len(lower) < 4:
        return False
    upper_keys = [key(cell.text) for cell in upper]
    lower_keys = [key(cell.text) for cell in lower]
    anchored = any(top and not leaf or top == leaf and bool(top)
                   for top, leaf in zip(upper_keys[:2], lower_keys[:2]))
    group_shape = "" in upper_keys[2:] or len(set(upper_keys[2:])) < len(upper_keys[2:])
    labels = [cell for cell in lower[2:] if key(cell.text)]
    return (anchored and group_shape and len(labels) >= 2
            and all(not NUM.search(clean(cell.text)) for cell in labels))


def numeric_data_row(row):
    populated = [clean(c.text).strip("* _") for c in row[1:] if key(c.text)]
    return bool(populated) and all(NUM.fullmatch(item) for item in populated)


def table_blocks(text):
    for block in pipe_tables(text):
        dividers = [i for i, row in enumerate(block) if all(SEPARATOR.fullmatch(cell.text) for cell in row)]
        if not dividers:
            yield Table([], block, block[0][0].start, block[-1][-1].end)
            continue
        for offset, divider in enumerate(dividers):
            start = divider - 1 if offset else 0
            end = dividers[offset + 1] - 1 if offset + 1 < len(dividers) else len(block)
            headings, body = block[start:divider], block[divider + 1:end]
            if headings and all(numeric_data_row(row) for row in headings):
                body, headings = headings + body, []
            if headings and body and leaf_row(headings[-1], body[0]):
                headings, body = headings + body[:1], body[1:]
            if start < end:
                yield Table(headings, body, block[start][0].start, block[end-1][-1].end)

    for grid, heading_ids in html_tables(text):
        if not grid:
            continue
        split = 0
        while split in heading_ids:
            split += 1
        if not split and not numeric_data_row(grid[0]):
            split = 1
        while split and split < len(grid) and leaf_row(grid[split-1], grid[split]):
            split += 1
        yield Table(grid[:split], grid[split:], grid[0][0].start, grid[-1][-1].end)


def tables(text):
    return [(table.headings, table.body) for table in table_blocks(text) if table.headings]

def row_key(text):
    text = re.sub(r"^\s*(?:[一二三四五六七八九十]+、|\d+[.、])\s*", "", clean(text).strip("* "))
    text = re.sub(r"\([^()]*\)", "", text)
    text = re.sub(r"\[\s*\d+\s*\]", "", text)
    return key(text)


def column_key(parts):
    return "".join(key(p) for p in parts)


def tokens(text):
    return TOKEN.findall(clean(text))


def make_chunks(texts):
    chunks = []
    for name, text in texts.items():
        for start in range(0, len(text), SIZE - OVERLAP):
            end = min(start + SIZE, len(text))
            chunks.append((name, start, end, text[start:end]))
            if end == len(text):
                break
    return chunks
