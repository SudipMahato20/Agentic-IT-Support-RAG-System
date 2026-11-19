
from retrieval.hybrid import HybridRetriever
from retrieval.rerank import Reranker


def main():

    query = "Why is my VPN not connecting?"
    user_groups = ["employees", "it-support"]

    # Step 1: Initialize Hybrid Retriever
    print("\nInitializing Hybrid Retriever...")

    retriever = HybridRetriever()

    # Step 2: Perform Hybrid Search
    print("\nPerforming Hybrid Search...")

    results = retriever.search(
        query=query,
        user_groups=user_groups,
        top_k=5
    )

    print("\n========== HYBRID SEARCH RESULTS ==========")

    for i, doc in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Document:", doc["text"][:300])
        print("RRF Score:", doc.get("rrf_score"))

    if not results:
        print("No documents found. Check your knowledge base and ACL groups.")
        return

    # Step 3: Initialize Cross Encoder
    print("\nInitializing Cross-Encoder Reranker...")

    reranker = Reranker()

    # Step 4: Rerank Documents
    print("\nPerforming Reranking...")

    reranked_results = reranker.rerank(
        query=query,
        documents=results,
        top_k=3
    )

    print("\n========== FINAL RERANKED RESULTS ==========")

    for i, doc in enumerate(reranked_results, start=1):
        print(f"\nResult {i}")
        print("Document:", doc["text"][:300])
        print("Rerank Score:", doc["rerank_score"])


if __name__ == "__main__":
    main()
