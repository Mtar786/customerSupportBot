"""TF–IDF vectorisation and similarity search utilities.

This module provides a simple wrapper around Scikit‑learn's
``TfidfVectorizer`` for converting text into numerical vectors and
computing cosine similarities. It is used by the FAQ chatbot to match
user queries to the most relevant entry in the knowledge base.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TextSimilarity:
    """A helper class for vectorising text and performing similarity search.

    Parameters
    ----------
    texts : List[str]
        A list of strings to build the TF–IDF vocabulary from. The order
        of ``texts`` determines the order of rows in the resulting
        similarity matrix.
    ngram_range : tuple, optional
        The lower and upper boundary of the n‑gram range to be extracted.
        By default (1, 2) unigrams and bigrams are used.
    """

    def __init__(self, texts: List[str], ngram_range: Tuple[int, int] = (1, 2)) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=ngram_range)
        # Fit the vectorizer and build the term‑document matrix
        self.matrix = self.vectorizer.fit_transform(texts)

    def transform(self, query: str) -> np.ndarray:
        """Transform a query string into a TF–IDF vector.

        Parameters
        ----------
        query : str
            The query to transform.

        Returns
        -------
        np.ndarray
            A sparse row vector representing the query in the TF–IDF space.
        """
        return self.vectorizer.transform([query])

    def most_similar(self, query_vector: np.ndarray, k: int = 1) -> List[Tuple[int, float]]:
        """Return the indices and similarity scores of the top ``k`` most
        similar documents.

        Parameters
        ----------
        query_vector : np.ndarray
            A row vector obtained from :meth:`transform`.
        k : int, optional
            The number of top results to return. Defaults to 1.

        Returns
        -------
        List[Tuple[int, float]]
            A list of tuples ``(index, score)`` sorted in descending order of
            similarity. The ``index`` corresponds to the position of the
            document in the original ``texts`` list.
        """
        if k < 1:
            return []
        # Compute cosine similarity between the query and all documents
        similarities = cosine_similarity(query_vector, self.matrix).flatten()
        # Argsort in descending order
        indices = similarities.argsort()[::-1][:k]
        scores = similarities[indices]
        return list(zip(indices.tolist(), scores.tolist()))
