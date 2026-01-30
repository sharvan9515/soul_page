"""Ingest documents into a persistent vector store.

Usage:
    python ingest.py --source_dir ./data --persist_dir ./vectorstore

Environment:
    OPENAI_API_KEY must be set (in .env file or environment variable).

This script loads text-based files from `source_dir`, splits them into chunks, embeds them using
OpenAI embeddings, and stores them in a persistent Chroma vector store at `persist_dir`.
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest documents into Chroma vector store")
    parser.add_argument(
        "--source_dir",
        type=str,
        default="./data",
        help="Directory containing documents to ingest (supports .txt, .md, .pdf, etc.)",
    )
    parser.add_argument(
        "--persist_dir",
        type=str,
        default="./vectorstore",
        help="Directory to persist Chroma index",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=1000,
        help="Text chunk size",
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=200,
        help="Chunk overlap",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    source_path = Path(args.source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Source directory {source_path} does not exist")

    print(f"[Ingest] Loading documents from {source_path.resolve()}")
    loader = DirectoryLoader(
        str(source_path),
        glob="**/*.*",
        loader_cls=TextLoader,
        show_progress=True,
    )
    documents = loader.load()
    print(f"[Ingest] Loaded {len(documents)} documents")

    print("[Ingest] Splitting documents ...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    docs = splitter.split_documents(documents)
    print(f"[Ingest] Split into {len(docs)} chunks")

    print("[Ingest] Creating embeddings and building Chroma index ...")
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(docs, embeddings, persist_directory=args.persist_dir)
    vectorstore.persist()
    print(f"[Ingest] Vector store persisted at {args.persist_dir}")


if __name__ == "__main__":
    main()
