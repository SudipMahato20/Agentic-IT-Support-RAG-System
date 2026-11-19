
from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):

        # Load Cross-Encoder model
        self.model = CrossEncoder(model_name)

    @staticmethod
    def _validate_positive_integer(value, name):
        """
        Validate positive integer values.
        Boolean values are not accepted.
        """

        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"{name} must be a positive integer."
            )

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 8,
        batch_size: int = 32
    ) -> list[dict]:

        # --------------------------------
        # 1. INPUT VALIDATION
        # --------------------------------

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        query = query.strip()

        if not isinstance(documents, (list, tuple)):
            raise TypeError(
                "documents must be a list or tuple."
            )

        self._validate_positive_integer(top_k, "top_k")

        self._validate_positive_integer(
            batch_size,
            "batch_size"
        )

        # --------------------------------
        # 2. HANDLE EMPTY DOCUMENTS
        # --------------------------------

        if not documents:
            return []

        # --------------------------------
        # 3. PREPARE QUERY-DOCUMENT PAIRS
        # --------------------------------

        pairs = []
        valid_documents = []

        for doc in documents:

            # Skip invalid document objects
            if not isinstance(doc, dict):
                continue

            text = doc.get("text")

            # Skip empty document content
            if not isinstance(text, str) or not text.strip():
                continue

            pairs.append(
                (query, text.strip())
            )

            valid_documents.append(doc)

        if not pairs:
            return []

        # --------------------------------
        # 4. CALCULATE RELEVANCE SCORES
        # --------------------------------

        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False
        )

        # --------------------------------
        # 5. SORT DOCUMENTS BY SCORE
        # --------------------------------

        ranked_results = sorted(
            zip(valid_documents, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        # --------------------------------
        # 6. RETURN TOP-K RESULTS
        # --------------------------------

        final_results = []

        for doc, score in ranked_results[:top_k]:

            result = {
                **doc,
                "rerank_score": float(score)
            }

            final_results.append(result)

        return final_results
