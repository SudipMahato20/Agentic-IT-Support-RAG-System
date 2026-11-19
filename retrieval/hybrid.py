
import re
import chromadb

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from config.settings import settings


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase tokens.

    Example:
    'VPN is NOT working!' -> ['vpn', 'is', 'not', 'working']
    """
    return re.findall(r"\b\w+\b", text.lower())


class HybridRetriever:

    def __init__(self):

        # Connect to persistent ChromaDB
        self.client = chromadb.PersistentClient(
            path=settings.chroma_path
        )

        self.collection = self.client.get_or_create_collection(
            settings.collection_name
        )

        # Load embedding model
        self.embedder = SentenceTransformer(
            settings.embedding_model
        )

        # Initialize BM25 data
        self.docs = []
        self.metas = []
        self.ids = []
        self.bm25 = None

        self.refresh_bm25()

    def refresh_bm25(self):
        """
        Reload documents from ChromaDB and rebuild BM25.

        Call this method after adding, updating, or deleting
        documents in ChromaDB.
        """

        data = self.collection.get(
            include=["documents", "metadatas"]
        )

        self.docs = data.get("documents") or []
        self.metas = data.get("metadatas") or []
        self.ids = data.get("ids") or []

        # Keep metadata aligned with documents
        if len(self.metas) < len(self.docs):
            self.metas.extend(
                [{} for _ in range(len(self.docs) - len(self.metas))]
            )

        # Keep IDs aligned with documents
        if len(self.ids) != len(self.docs):
            raise RuntimeError(
                "Document IDs and documents are not aligned in ChromaDB."
            )

        # Tokenize documents for BM25
        tokenized_docs = [
            tokenize(doc or "")
            for doc in self.docs
        ]

        # Build BM25 only when at least one document has tokens
        if any(tokenized_docs):
            self.bm25 = BM25Okapi(tokenized_docs)
        else:
            self.bm25 = None

        print(f"BM25 loaded with {len(self.docs)} documents")

    @staticmethod
    def _is_authorized(metadata, user_groups):
        """
        Check whether a user belongs to at least one group
        allowed to access a document.

        Current metadata format:
        allowed_groups = 'employees,it-support'
        """

        if not isinstance(metadata, dict):
            return False

        allowed_groups = metadata.get("allowed_groups")

        if isinstance(allowed_groups, str):
            allowed_groups = allowed_groups.split(",")

        elif isinstance(allowed_groups, (list, tuple, set)):
            allowed_groups = list(allowed_groups)

        else:
            return False

        allowed_groups = {
            group.strip().casefold()
            for group in allowed_groups
            if isinstance(group, str) and group.strip()
        }

        user_groups = {
            group.strip().casefold()
            for group in user_groups
            if isinstance(group, str) and group.strip()
        }

        return bool(user_groups.intersection(allowed_groups))

    @staticmethod
    def _validate_positive_integer(value, name):
        """
        Validate positive integer configuration values.
        Boolean values are rejected.
        """

        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"{name} must be a positive integer."
            )

    def search(
        self,
        query: str,
        user_groups: list[str],
        top_k: int = None
    ) -> list[dict]:

        # --------------------------------
        # 1. INPUT VALIDATION
        # --------------------------------

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        query = query.strip()

        if not isinstance(user_groups, (list, tuple, set)):
            raise TypeError(
                "user_groups must be a list, tuple, or set of strings."
            )

        user_groups = [
            group.strip()
            for group in user_groups
            if isinstance(group, str) and group.strip()
        ]

        if not user_groups:
            return []

        # Use configured top_k
        if top_k is None:
            top_k = settings.top_k

        self._validate_positive_integer(top_k, "top_k")

        # Read configurable retrieval settings
        sparse_candidate_k = getattr(
            settings,
            "sparse_candidate_k",
            top_k * 3
        )

        rrf_constant = getattr(
            settings,
            "rrf_constant",
            60
        )

        self._validate_positive_integer(
            sparse_candidate_k,
            "sparse_candidate_k"
        )

        self._validate_positive_integer(
            rrf_constant,
            "rrf_constant"
        )

        # Return empty results if database is empty
        if not self.docs:
            return []

        # --------------------------------
        # 2. IDENTIFY AUTHORIZED DOCUMENTS
        # --------------------------------

        permitted_indices = [
            i
            for i, metadata in enumerate(self.metas)
            if self._is_authorized(metadata, user_groups)
        ]

        if not permitted_indices:
            return []

        # --------------------------------
        # 3. DENSE RETRIEVAL
        # --------------------------------

        query_vector = self.embedder.encode(
            [query],
            normalize_embeddings=True
        )[0].tolist()

        # Retrieve all documents because ACL filtering currently
        # happens in Python rather than inside ChromaDB.
        #
        # Do not limit this to dense_candidate_k yet.
        # Doing so could exclude authorized documents.

        dense_results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=len(self.docs),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        dense_hits = []

        result_ids = dense_results.get("ids") or []

        if result_ids and result_ids[0]:

            result_docs = dense_results.get("documents") or [[]]
            result_metas = dense_results.get("metadatas") or [[]]
            result_distances = dense_results.get("distances") or [[]]

            for doc, metadata, distance, doc_id in zip(
                result_docs[0],
                result_metas[0],
                result_distances[0],
                result_ids[0]
            ):

                # Apply ACL filtering before accepting a result
                if not self._is_authorized(metadata, user_groups):
                    continue

                if not isinstance(doc, str) or not doc.strip():
                    continue

                dense_hits.append({
                    "id": doc_id,
                    "text": doc,
                    "metadata": metadata,
                    "dense_distance": float(distance)
                })

        # --------------------------------
        # 4. SPARSE RETRIEVAL - BM25
        # --------------------------------

        sparse_hits = []

        query_tokens = tokenize(query)

        if self.bm25 is not None and query_tokens:

            scores = self.bm25.get_scores(query_tokens)

            # Rank only authorized documents
            ranked_indices = sorted(
                permitted_indices,
                key=lambda i: scores[i],
                reverse=True
            )

            # Keep only documents with positive keyword scores
            relevant_indices = [
                i
                for i in ranked_indices
                if scores[i] > 0
            ]

            for i in relevant_indices[:sparse_candidate_k]:

                sparse_hits.append({
                    "id": self.ids[i],
                    "text": self.docs[i],
                    "metadata": self.metas[i],
                    "bm25_score": float(scores[i])
                })

        # --------------------------------
        # 5. RECIPROCAL RANK FUSION
        # --------------------------------

        fused_results = {}

        ranked_lists = [
            ("dense", dense_hits),
            ("sparse", sparse_hits)
        ]

        for source, ranked_list in ranked_lists:

            for rank, item in enumerate(ranked_list, start=1):

                doc_id = item["id"]

                if doc_id not in fused_results:

                    fused_results[doc_id] = {
                        "id": doc_id,
                        "text": item["text"],
                        "metadata": item["metadata"],
                        "rrf_score": 0.0,
                        "retrieval_sources": []
                    }

                result = fused_results[doc_id]

                # Preserve scores from both retrieval methods
                for key, value in item.items():

                    if key not in {
                        "id",
                        "text",
                        "metadata"
                    }:
                        result[key] = value

                result["rrf_score"] += (
                    1.0 / (rrf_constant + rank)
                )

                if source not in result["retrieval_sources"]:
                    result["retrieval_sources"].append(source)

        # --------------------------------
        # 6. FINAL RANKING
        # --------------------------------

        final_results = sorted(
            fused_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return final_results[:top_k]
