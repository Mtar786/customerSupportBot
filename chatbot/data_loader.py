"""Utilities for loading FAQs and documentation.

This module contains helper functions to read FAQ entries from a JSON
file and documentation paragraphs from a directory. It also provides a
simple text preprocessor used to normalise strings prior to vectorisation.
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Dict


def preprocess(text: str) -> str:
    """Clean a text string by removing punctuation and collapsing whitespace.

    The returned string is lower‑cased and contains only alphanumeric
    characters and spaces. Multiple spaces are collapsed into a single space.

    Parameters
    ----------
    text: str
        The text to clean.

    Returns
    -------
    str
        A normalised version of the input text.
    """
    # Lowercase the text
    text = text.lower()
    # Replace all non‑alphanumeric characters with a space
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Collapse multiple whitespace characters into a single space
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_faqs(path: str) -> List[Dict[str, str]]:
    """Load FAQs from a JSON file and preprocess the questions.

    The JSON file must contain a list of objects with at least two keys:
    ``question`` and ``answer``. Questions are preprocessed to normalise
    whitespace and punctuation; answers are returned verbatim.

    Parameters
    ----------
    path: str
        Path to a JSON file containing FAQs.

    Returns
    -------
    List[Dict[str, str]]
        A list of FAQ entries with keys ``question`` and ``answer``.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    faqs: List[Dict[str, str]] = []
    for entry in data:
        question = entry.get("question", "").strip()
        answer = entry.get("answer", "").strip()
        if not question or not answer:
            # Skip empty entries
            continue
        faqs.append({
            "question": preprocess(question),
            "answer": answer
        })
    return faqs


def load_docs(directory: str) -> List[Dict[str, str]]:
    """Load documentation paragraphs from a directory.

    All files ending with ``.txt`` or ``.md`` are read, and their contents
    split into paragraphs separated by blank lines. Each paragraph is
    preprocessed using :func:`preprocess` and returned alongside its raw
    content.

    Parameters
    ----------
    directory: str
        Path to a folder containing documentation files.

    Returns
    -------
    List[Dict[str, str]]
        A list of documentation entries. Each dictionary contains two
        keys: ``content`` (preprocessed text) and ``raw`` (the original
        paragraph).
    """
    entries: List[Dict[str, str]] = []
    if not os.path.isdir(directory):
        return entries
    for filename in sorted(os.listdir(directory)):
        if not filename.lower().endswith((".txt", ".md")):
            continue
        file_path = os.path.join(directory, filename)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except (IOError, OSError):
            # Skip files that cannot be read
            continue
        # Split content into paragraphs on blank lines
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
        for para in paragraphs:
            cleaned = preprocess(para)
            if not cleaned:
                continue
            entries.append({
                "content": cleaned,
                "raw": para.strip()
            })
    return entries
