"""
KnowledgeAgent
--------------
Retrieval-Augmented component. Indexes the internal knowledge base
and retrieves the most relevant articles for an incoming ticket, mirroring
how BMC HelixGPT surfaces knowledge-article answers from conversational
queries.

Uses TF-IDF + cosine similarity so the project runs fully offline with
zero external embedding API calls - useful for demos and cheap to run.
"""

import json
import os
from dataclasses import dataclass
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base.json")


@dataclass
class RetrievedArticle:
    id: str
    title: str
    category: str
    content: str
    score: float


class KnowledgeAgent:
    def __init__(self, kb_path: str = KB_PATH):
        with open(kb_path, "r") as f:
            self.articles = json.load(f)

        # Build a searchable text blob per article (title + tags + content)
        self._corpus = [
            f"{a['title']} {' '.join(a['tags'])} {a['content']}"
            for a in self.articles
        ]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self._corpus)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.05) -> List[RetrievedArticle]:
        """Return the top_k most relevant KB articles for a natural-language query."""
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()

        ranked = sorted(
            zip(self.articles, scores), key=lambda pair: pair[1], reverse=True
        )

        results = []
        for article, score in ranked[:top_k]:
            if score < min_score:
                continue
            results.append(
                RetrievedArticle(
                    id=article["id"],
                    title=article["title"],
                    category=article["category"],
                    content=article["content"],
                    score=round(float(score), 3),
                )
            )
        return results
