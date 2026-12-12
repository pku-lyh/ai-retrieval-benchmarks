"""Table-aware treatment. No questions or answers enter this stage."""
from collections import Counter
import re

import tables as e


def cell_text(text):
    # Keep internal line breaks and math semantics. Trim parser pretty-print padding.
    text = re.sub(r"\s*<br\s*/?>\s*", "<br>", text, flags=re.I)
    return " ".join(text.split())


def pipe_row(values):
    return "|" + "|".join(values) + "|"


def boilerplate_key(line):
    return re.sub(r"\d+", "#", line.strip())


def page_gap(gap, recurring):
    lines = [line.strip() for line in gap.splitlines() if line.strip()]
    if len(gap) > 260 or not lines:
        return False
    marker = r"\d{1,4}|<!--\s*(?:image|page(?:break)?)\s*-->|!\[[^\]]*\]\([^)]*\)"
    return all(re.fullmatch(marker, line, re.I) or (
        len(line) <= 60 and recurring[boilerplate_key(line)] >= 2 and not line.startswith("#")
    ) for line in lines)


def continuation(table, previous, text, recurring):
    if not previous or not previous.headings or table.headings or not table.body:
        return False
    width = len(previous.headings[0])
    if width < 2 or any(len(row) != width for row in table.body):
        return False
    if not page_gap(text[previous.end:table.start], recurring):
        return False
    # Pair only signatures with the same numeric-column pattern. Labels and numbers are untouched.
    prior_rows = [row for row in previous.body if len(row) == width and e.numeric_data_row(row)]
    new_rows = [row for row in table.body if e.numeric_data_row(row)]
    before = {i for row in prior_rows for i, c in enumerate(row) if e.NUM.fullmatch(e.clean(c.text))}
    after = {i for row in new_rows for i, c in enumerate(row) if e.NUM.fullmatch(e.clean(c.text))}
    return len(prior_rows) >= 2 and len(new_rows) >= 2 and before == after and 0 not in before


def treatment(name, text):
    # Called before constructing queries. No access to labels, answers or source PDFs.
    recurring = Counter(boilerplate_key(line) for line in text.splitlines() if line.strip())
    blocks = sorted(e.table_blocks(text), key=lambda table: (table.start, -table.end))
    items = []
    position = 0
    previous = None

    def prose(start, end):
        segment = text[start:end]
        if segment.strip():
            for _, _, _, chunk in e.make_chunks({name: segment}):
                if chunk.strip():
                    items.append(chunk)

    for table in blocks:
        if table.start < position:
            continue
        prose(position, table.start)
        heading_source = table
        if continuation(table, previous, text, recurring):
            heading_source = previous
        columns = e.header_columns(heading_source.headings, max(map(len, heading_source.headings))) if heading_source.headings else []
        header = ""
        if columns:
            labels = [" / ".join(cell_text(cell.text) for cell in col) for col in columns]
            header = pipe_row(labels) + "\n" + pipe_row(["---"] * len(columns)) + "\n"
        lines, length = [], 0
        for row in table.body:
            line = pipe_row([cell_text(c.text) for c in row]) + "\n"
            if lines and len(header) + length + len(line) > e.SIZE:
                items.append(header + "".join(lines))
                lines, length = [], 0
            lines.append(line)
            length += len(line)
        if lines:
            items.append(header + "".join(lines))
        position = table.end
        previous = e.Table(heading_source.headings, table.body, heading_source.start, table.end)
    prose(position, len(text))

    chunks = []
    cursor = 0
    for chunk in items:
        chunks.append((name, cursor, cursor+len(chunk), chunk))
        cursor += len(chunk) + 2
    return "\n\n".join(items), chunks
