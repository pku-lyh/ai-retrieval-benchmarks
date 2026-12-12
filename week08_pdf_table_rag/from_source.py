"""Recreate the two indexes locally from PDFs or an existing Marker export."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

from chunking import treatment
from replay import CASES, QUESTIONS, evaluate, require
import tables as t

SOURCES = json.loads(CASES.read_bytes())["documents"]


def cells(name, text):
    """Project table candidates onto case rows/columns, without consulting gold values."""
    queries = [q for q in QUESTIONS if q["document"] == name]
    rows = {t.row_key(q["row"]) for q in queries}
    cols = {t.column_key(q["column"]) for q in queries}
    for headings, body in t.tables(text):
        width = max(map(len, headings))
        for i, path in enumerate(t.header_columns(headings, width)):
            column = t.column_key([cell.text for cell in path])
            if not path or column not in cols:
                continue
            for row in body:
                if len(row) != width:
                    continue
                labels = [t.row_key(cell.text) for cell in row[:min(i, 2)]]
                if all(label.isalpha() and label.isascii() for label in labels):
                    labels.append("".join(labels))
                for label in sorted(rows.intersection(labels)):
                    start = min(row[0].start, *(c.start for c in path))
                    yield [name, label, column, row[i].text, start, row[i].end]


def project(texts, chunks):
    # Build chunks first. Dropping non-query terms preserves all document lengths and scores.
    vocabulary = {word for q in QUESTIONS for word in t.tokens(q["question"])}
    sparse = []
    for name, start, end, text in chunks:
        words = t.tokens(text)
        counts = Counter(word for word in words if word in vocabulary)
        sparse.append([name, start, end, len(words), dict(sorted(counts.items()))])
    return dict(chunks=sparse, cells=[c for name, text in texts.items() for c in cells(name, text)])


def build(folder):
    texts, hashes, transformed, chunks = {}, {}, {}, []
    for source in SOURCES:
        name = source["stem"]
        raw = (folder / (name + ".md")).read_bytes()
        require(raw.strip(), "Empty Marker output for " + name)
        hashes[name] = sha256(raw).hexdigest()
        texts[name] = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        transformed[name], local = treatment(name, texts[name])
        chunks.extend(local)
    return dict(cases_sha256=sha256(CASES.read_bytes()).hexdigest(),
                markdown_sha256=hashes, A=project(texts, t.make_chunks(texts)),
                B=project(transformed, chunks))


def download(source, pdf):
    print("Downloading", source["url"], flush=True)
    with urlopen(source["url"], timeout=60) as response:
        raw = response.read()
    require(sha256(raw).hexdigest() == source["sha256"], "Source changed: " + source["stem"])
    pdf.write_bytes(raw)


def parse(folder):
    # Keep parser dependencies outside the repository. uv reuses the environment across PDFs.
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("Install uv first, or provide existing Marker files via --markdown DIR.")
    command = [uv, "run", "--no-project", "--python", "3.13",
               "--with", "marker-pdf==1.10.1", "--with", "surya-ocr==0.17.1",
               "--with", "torch==2.8.0", "--with", "pymupdf==1.26.5", "marker_single"]
    for source in SOURCES:
        name = source["stem"]
        pdf = folder / (name + ".pdf")
        download(source, pdf)
        out = folder / "parsed"
        out.mkdir(exist_ok=True)
        subprocess.run(command + [str(pdf), "--output_dir", str(out),
                                  "--output_format", "markdown"], check=True)
        shutil.copyfile(out / name / (name + ".md"), folder / (name + ".md"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", type=Path, help="Directory of three existing Marker .md files")
    parser.add_argument("--save", type=Path, help="Write new local features to a new file")
    args = parser.parse_args()
    if args.markdown is None:
        with tempfile.TemporaryDirectory(prefix="pdf-table-") as tmp:
            parse(Path(tmp))
            data = build(Path(tmp))
    else:
        data = build(args.markdown)
    evaluate(data)
    if args.save:
        with args.save.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    main()
