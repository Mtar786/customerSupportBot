"""Core chatbot implementation.

This module defines the :class:`FAQChatbot` class which wraps together
data loading, preprocessing, vectorisation and retrieval. When a user
submits a query, the bot consults its knowledge base of FAQs and
documentation to find the most relevant answer. A simple context window
allows the bot to consider the previous conversation when matching a
question.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple, List

from .data_loader import load_faqs, load_docs, preprocess
from .similarity import TextSimilarity


class FAQChatbot:
    """A chatbot that retrieves answers from FAQs and documentation.

    Parameters
    ----------
    faq_file : str
        Path to a JSON file containing FAQ entries. Each entry must
        contain at least ``question`` and ``answer`` keys.
    docs_dir : Optional[str], default ``None``
        Path to a directory containing additional documentation in `.txt`
        or `.md` format. Each file will be split into paragraphs.
    context_window : int, default ``1``
        The number of previous user queries to consider for context. A
        larger window may improve multi‑turn query resolution but will
        increase computation time.
    threshold : float, default ``0.1``
        Minimum cosine similarity score required to return an answer. If
        the highest score falls below this threshold, the bot will
        politely refuse.
    """

    def __init__(self, faq_file: str, docs_dir: Optional[str] = None,
                 context_window: int = 1, threshold: float = 0.1) -> None:
        # Load FAQs and documentation
        self.faq_data = load_faqs(faq_file)
        self.doc_data = load_docs(docs_dir) if docs_dir else []
        # Build a list of texts for vectorisation: FAQ questions and doc contents
        all_texts: List[str] = [entry['question'] for entry in self.faq_data]
        all_texts.extend(entry['content'] for entry in self.doc_data)
        # Instantiate text similarity model
        self.similarity = TextSimilarity(all_texts, ngram_range=(1, 2))
        self.context_window = max(0, int(context_window))
        self.threshold = float(threshold)
        # Conversation history stores only cleaned queries for context
        self.history: List[str] = []

    def _combine_query(self, query: str) -> str:
        """Combine the current query with previous queries for context.

        The query is cleaned using :func:`preprocess` and appended to the
        history. The combined string consists of the last ``context_window``
        entries plus the current cleaned query separated by spaces.

        Parameters
        ----------
        query : str
            The raw user input.

        Returns
        -------
        str
            A single string representing the context‑aware query.
        """
        cleaned_query = preprocess(query)
        if not cleaned_query:
            return ""
        # Gather the last few cleaned queries
        context = self.history[-self.context_window:] if self.context_window > 0 else []
        combined = " ".join(context + [cleaned_query])
        return combined.strip()

    def answer(self, query: str) -> Tuple[Optional[str], float]:
        """Generate an answer to a user query.

        The method forms a context‑aware query, computes its TF–IDF vector,
        retrieves the most similar entry and decides whether to return
        the corresponding answer. If no similarity exceeds the threshold,
        ``None`` is returned alongside the highest similarity score.

        Parameters
        ----------
        query : str
            The raw user question.

        Returns
        -------
        Tuple[Optional[str], float]
            A tuple containing the answer (or ``None`` if not found) and
            the cosine similarity score of the best match.
        """
        if not query or not query.strip():
            return None, 0.0
        # Combine query with context and transform
        combined_query = self._combine_query(query)
        if not combined_query:
            return None, 0.0
        q_vec = self.similarity.transform(combined_query)
        results = self.similarity.most_similar(q_vec, k=1)
        # Update conversation history with the cleaned query
        self.history.append(preprocess(query))
        if not results:
            return None, 0.0
        index, score = results[0]
        # Check similarity threshold
        if score < self.threshold:
            return None, float(score)
        # Determine if result is from FAQ or docs
        if index < len(self.faq_data):
            answer = self.faq_data[index]['answer']
        else:
            doc_index = index - len(self.faq_data)
            answer = self.doc_data[doc_index]['raw']
        return answer, float(score)
