"""
loaders.py
----------
Universal document loader: point it at a folder and it will load
PDF, DOCX, TXT, MD, CSV, and XLSX files into LangChain Document objects,
ready for chunking and embedding.

Usage:
    from loaders import load_documents
    docs = load_documents("./data")
"""

import os
from functools import partial
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
)


class ExcelLoader:
    """
    Loads every sheet of an .xlsx/.xls workbook, one Document per row —
    mirrors CSVLoader's row-per-Document behavior (`col: value` lines),
    since a spreadsheet row is the natural retrieval unit, same as a CSV
    row. A large sheet becomes many small Documents rather than one huge
    one that would just get arbitrarily cut up by the character-based
    chunker in ingest.py.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> list[Document]:
        import pandas as pd

        docs = []
        sheets = pd.read_excel(self.file_path, sheet_name=None)
        for sheet_name, df in sheets.items():
            for i, row in df.iterrows():
                content = "\n".join(f"{col}: {val}" for col, val in row.items())
                docs.append(Document(
                    page_content=content,
                    metadata={"source": self.file_path, "sheet": sheet_name, "row": int(i)},
                ))
        return docs


SUPPORTED_EXTENSIONS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    # explicit utf-8 (falls back to autodetection) — the default TextLoader
    # uses the OS's default encoding, which on Windows is cp1252 and can't
    # decode non-ASCII text (emoji, smart quotes, etc.) in a .txt file
    ".txt": partial(TextLoader, encoding="utf-8", autodetect_encoding=True),
    ".md": UnstructuredMarkdownLoader,
    ".csv": CSVLoader,
    ".xlsx": ExcelLoader,
    ".xls": ExcelLoader,
}


def load_documents(folder_path: str) -> list[Document]:
    """
    Walk a folder and load every supported file into LangChain Documents.
    Each Document keeps `metadata["source"]` pointing at its original file
    (and page number, for PDFs) so you can cite exactly where an answer
    came from.
    """
    if not os.path.isdir(folder_path):
        raise ValueError(f"'{folder_path}' is not a valid directory")

    all_docs: list[Document] = []
    skipped: list[str] = []

    for root, _, files in os.walk(folder_path):
        for filename in files:
            # Word/Excel create a hidden lock file (~$name.xlsx) while the
            # real file is open elsewhere — it's a few bytes of binary
            # lock metadata, not a document, so it always fails to parse.
            if filename.startswith("~$"):
                continue

            ext = os.path.splitext(filename)[1].lower()
            filepath = os.path.join(root, filename)

            loader_cls = SUPPORTED_EXTENSIONS.get(ext)
            if loader_cls is None:
                skipped.append(filename)
                continue

            try:
                loader = loader_cls(filepath)
                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = filepath
                all_docs.extend(docs)
                print(f"[loaders] loaded {len(docs)} doc(s) from {filepath}")
            except Exception as e:
                print(f"[loaders] FAILED to load {filepath}: {e}")

    if skipped:
        print(f"[loaders] skipped unsupported files: {skipped}")

    if not all_docs:
        raise ValueError(
            f"No supported documents found in '{folder_path}'. "
            f"Supported extensions: {list(SUPPORTED_EXTENSIONS.keys())}"
        )

    return all_docs


def load_single_file(filepath: str) -> list[Document]:
    """Load one specific file by path."""
    ext = os.path.splitext(filepath)[1].lower()
    loader_cls = SUPPORTED_EXTENSIONS.get(ext)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {ext}")
    loader = loader_cls(filepath)
    docs = loader.load()
    for d in docs:
        d.metadata["source"] = filepath
    return docs


if __name__ == "__main__":
    # quick smoke test — point this at your ./data folder
    import sys
    folder = sys.argv[1] if len(sys.argv) > 1 else "./data"
    docs = load_documents(folder)
    print(f"\nLoaded {len(docs)} total document chunks/pages")
    for d in docs[:3]:
        print("---")
        print(d.metadata)
        print(d.page_content[:200])
