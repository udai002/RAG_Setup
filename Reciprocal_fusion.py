from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List
from collections import defaultdict

load_dotenv()


persistant_directory = 'db/chroma.db'
embedding = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o", temperature=0)


class VariantQueries(BaseModel):
    queries: List[str]


db = Chroma(
    persist_directory=persistant_directory,
    embedding_function=embedding,
    collection_metadata={"hnsw:space": "cosine"}
)

retriever = db.as_retriever(search_kwargs={"k": 3})


def multi_query_retreival(query):

    # this structure output
    llm_with_tool = llm.with_structured_output(VariantQueries)

    prompt = f"""
        Generate three variants of query that would be helpfull to retrieve relevant documents:

        original query:{query}

        return 3 different queries that rephrase approach the same question from different angles
    """

    response = llm_with_tool.invoke(prompt)
    query_variation = response.queries

    chunks_list = []

    for i, q in enumerate(query_variation):
        chunks = retriever.invoke(q)
        chunks_list.append(chunks)
        for i, doc in enumerate(chunks):
            print(f"Chunk {i+1}:")
            print(doc.page_content[:100])
            print("-" * 50)
            print("="*60)

    return chunks_list


def reciprocal_rank_fusion(chunk_list, k=60, verbose=True):
    if verbose:
        print('\n'+"="*60)
        print("Applying Reciprocal rank fusion")
        print("="*60)

    rrf_score = defaultdict(float)

    all_unique_chunks = {}

    chunk_id_map = {}
    chunk_counter = 1

    for chunk_idx, chunks in enumerate(chunk_list):
        if (verbose):
            print(f"Processing query {chunk_idx} result: ")

        for idx, chunk in enumerate(chunks, 1):
            print(f"processing chunk {idx}")

            chunk_content = chunk.page_content

            if chunk_content not in chunk_id_map:
                chunk_id_map[chunk_content] = f"chunk_{chunk_counter}"
                chunk_counter += 1

            chunk_id = chunk_id_map[chunk_content]

            all_unique_chunks[chunk_content] = chunk
            position_score = 1/(k+idx)

            rrf_score[chunk_content] += position_score

            if verbose:
                print(
                    f"  Position {idx}: {chunk_id} +{position_score:.4f} (running total: {rrf_score[chunk_content]:.4f})")
                print(f"    Preview: {chunk_content[:80]}...")
        if verbose:
            print()

    sorted_chunks = sorted(
        [(all_unique_chunks[chunk_content], score)
         for chunk_content, score in rrf_score.items()],
        key=lambda x: x[1],
        reverse=True
    )

    if verbose:
        print(
            f"RRF complete: processed {len(sorted_chunks)} unique chunks from {len(chunk_list)} queies")
    return sorted_chunks


chunk_list = multi_query_retreival("how does tesla makes money ?")

fused_results = reciprocal_rank_fusion(chunk_list)

print("\n" + "="*60)
print("FINAL RRF RANKING")
print("="*60)

print(f"\nTop {min(10, len(fused_results))} documents after RRF fusion:\n")

for rank, (doc, rrf_score) in enumerate(fused_results[:10], 1):
    print(f"🏆 RANK {rank} (RRF Score: {rrf_score:.4f})")
    print(f"{doc.page_content[:200]}...")
    print("-" * 50)

# print(f"\n✅ RRF Complete! Fused {len(fused_results)} unique documents from {len(query_variations)} query variations.")
print("\n💡 Key benefits:")
print("   • Documents appearing in multiple queries get boosted scores")
print("   • Higher positions contribute more to the final score")
print("   • Balanced fusion using k=60 for gentle position penalties")

# ──────────────────────────────────────────────────────────────────
# Optional: Quick Usage Examples
# ──────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("USAGE EXAMPLES")
print("="*60)
