"""
RAG Implementation with LangChain + Claude
==========================================
Demonstrates:
  1. PDF chunking with a smart recursive strategy
  2. Generating embeddings (HuggingFace all-MiniLM-L6-v2, free & local)
  3. Storing vectors in an in-memory FAISS vector store
  4. A LangChain prompt chain for Q&A
  5. Query embedding + semantic search
  6. Cross-encoder re-ranking of retrieved chunks

Install dependencies:
    pip install langchain langchain-community langchain-anthropic \
                faiss-cpu sentence-transformers pypdf \
                anthropic

Set your Anthropic API key:
    export ANTHROPIC_API_KEY="sk-ant-..."
"""

import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()  #

# ── LangChain core ──────────────────────────────────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
# ── Re-ranking ───────────────────────────────────────────────────────────────
from sentence_transformers import CrossEncoder

# ── Typing helpers ───────────────────────────────────────────────────────────
from typing import List, Tuple
from langchain_core.documents import Document

# ============================================================================
# CONFIGURATION
# ============================================================================

# Load environment variables from a .env file (if present)


PDF_PATH = "sample.pdf"          # ← replace with your PDF path
TOP_K_RETRIEVE = 4              # how many chunks to pull from vector store
TOP_K_RERANK   = 3               # how many to keep after re-ranking

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CLAUDE_MODEL    = "claude-sonnet-4-20250514"

print("***************API KEY:", os.getenv("ANTHROPIC_API_KEY")) 
# ============================================================================
# STEP 1 – LOAD & CHUNK THE PDF
# ============================================================================

def load_and_chunk(pdf_path: str) -> List[Document]:
    """
    Chunking strategy: RecursiveCharacterTextSplitter

    Why this strategy?
    - Tries to split on natural boundaries first: paragraphs → sentences →
      words → characters.
    - `chunk_size=800` keeps each chunk within a single semantic topic while
      staying well under embedding-model token limits.
    - `chunk_overlap=100` ensures context isn't lost at boundaries (useful for
      sentences that straddle two chunks).
    - Metadata (page numbers) is preserved so you can cite sources later.
    """
    print(f"\n📄 Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages  = loader.load()                       # one Document per page
    print(f"   Loaded {len(pages)} pages")

    splitter = RecursiveCharacterTextSplitter(
        separators   = ["\n\n", "\n", ". ", " ", ""],   # priority order
        chunk_size   = 800,
        chunk_overlap= 100,
        length_function = len,
    )

    chunks = splitter.split_documents(pages)
    print(f"   Created {len(chunks)} chunks  "
          f"(avg {sum(len(c.page_content) for c in chunks)//len(chunks)} chars)")
    return chunks


# ============================================================================
# STEP 2 & 3 – EMBED CHUNKS AND STORE IN FAISS (in-memory)
# ============================================================================

def build_vectorstore(chunks: List[Document]) -> FAISS:
    """
    Embeddings: HuggingFace all-MiniLM-L6-v2
    - 384-dimensional dense vectors
    - Fast, free, runs locally – great for demos
    - Swap for OpenAIEmbeddings / VoyageAIEmbeddings for production

    Vector Store: FAISS (in-memory)
    - Facebook AI Similarity Search
    - Pure in-memory: no external service needed
    - Swap for Chroma / Pinecone / Weaviate for persistence
    """
    print("\n🔢 Generating embeddings and building FAISS index …")
    embed_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},   # cosine similarity
    )

    vectorstore = FAISS.from_documents(chunks, embed_model)
    print(f"   FAISS index built  ({vectorstore.index.ntotal} vectors)")
    return vectorstore, embed_model


# ============================================================================
# STEP 4 – BUILD THE LANGCHAIN RAG CHAIN WITH A PROMPT
# ============================================================================

def build_rag_chain(vectorstore: FAISS, llm: ChatAnthropic):
    """
    Chain structure:
        user_query
            │
            ▼
        retriever  (FAISS similarity search, returns TOP_K_RETRIEVE docs)
            │
            ▼
        format_context  (join chunk texts)
            │
            ▼
        ChatPromptTemplate  (system + user)
            │
            ▼
        Claude (claude-sonnet-4)
            │
            ▼
        StrOutputParser
    """

    # Retriever: embed the query on-the-fly and fetch top-K chunks
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RETRIEVE},
    )

    # Prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant. Answer the user's question using ONLY "
         "the context provided below. If the answer isn't in the context, say "
         "'I don't have enough information to answer that.'\n\n"
         "Context:\n{context}"),
        ("human", "{question}"),
    ])

    def format_docs(docs: List[Document]) -> str:
        return "\n\n---\n\n".join(
            f"[Page {d.metadata.get('page', '?')}]\n{d.page_content}"
            for d in docs
        )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


# ============================================================================
# STEP 5 & 6 – QUERY EMBEDDING + RETRIEVAL + RE-RANKING
# ============================================================================

def retrieve_and_rerank(
    query: str,
    retriever,
    reranker: CrossEncoder,
) -> List[Tuple[Document, float]]:
    """
    Step 5 – Retrieve
        The retriever embeds the query with the same model used at index time,
        then performs ANN (approximate nearest-neighbour) search in FAISS.

    Step 6 – Re-rank with a Cross-Encoder
        Bi-encoder similarity (used in step 5) is fast but scores chunks
        independently of the query.

        A Cross-Encoder takes (query, chunk) pairs together, so it can model
        fine-grained relevance interactions. It's slower but much more
        accurate for ranking a small candidate set.

        Model: cross-encoder/ms-marco-MiniLM-L-6-v2
        - Trained on MS MARCO passage-retrieval benchmark
        - Produces a single relevance score per (query, passage) pair
    """
    print(f"\n🔍 Retrieving top-{TOP_K_RETRIEVE} chunks for query …")
    candidate_docs = retriever.invoke(query)

    print(f"   Re-ranking with Cross-Encoder …")
    pairs  = [(query, doc.page_content) for doc in candidate_docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(candidate_docs, scores), key=lambda x: x[1], reverse=True)
    top    = ranked[:TOP_K_RERANK]

    print(f"\n📊 Re-ranked top-{TOP_K_RERANK} chunks:")
    for i, (doc, score) in enumerate(top, 1):
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"   [{i}] score={score:.4f}  page={doc.metadata.get('page','?')}"
              f"  \"{preview}…\"")

    return top


# ============================================================================
# MAIN DEMO
# ============================================================================

def main():
    # ── Validate PDF ──────────────────────────────────────────────────────
    if not Path(PDF_PATH).exists():
        # Create a tiny demo PDF if none provided
        print(f"⚠️  '{PDF_PATH}' not found – generating a demo PDF …")
        _create_demo_pdf(PDF_PATH)

    # ── Build pipeline ────────────────────────────────────────────────────
    chunks                  = load_and_chunk(PDF_PATH)             # Step 1
    vectorstore, _          = build_vectorstore(chunks)            # Steps 2 & 3

    llm = ChatAnthropic(
        model=CLAUDE_MODEL,
        temperature=0,
        max_tokens=1024,
    )

    chain, retriever        = build_rag_chain(vectorstore, llm)    # Step 4
    reranker                = CrossEncoder(RERANKER_MODEL)         # Step 6 model

    # ── Interactive Q&A loop ──────────────────────────────────────────────
    print("\n" + "="*60)
    print("  RAG Q&A  –  type 'quit' to exit")
    print("="*60)

    while True:
        query = input("\n❓ Your question: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        if not query:
            continue

        # Steps 5 & 6: retrieve + re-rank (for inspection / citations)
        top_chunks = retrieve_and_rerank(query, retriever, reranker)

        # Use the re-ranked top chunks to build a tighter context for Claude
        reranked_context = "\n\n---\n\n".join(
            f"[Page {d.metadata.get('page','?')}]\n{d.page_content}"
            for d, _ in top_chunks
        )

        # Build a one-shot prompt from the re-ranked context
        final_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful assistant. Answer using ONLY the context below.\n\n"
             "Context:\n{context}"),
            ("human", "{question}"),
        ])

        final_chain = final_prompt | llm | StrOutputParser()
        answer = chain.invoke(query)
        # answer = final_chain.invoke({"context": reranked_context, "question": query})

        print(f"\n💬 Answer:\n{answer}")


# ============================================================================
# HELPER – create a minimal demo PDF so the script is self-contained
# ============================================================================

def _create_demo_pdf(path: str):
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        c = canvas.Canvas(path, pagesize=letter)
        lines = [
            "Introduction to Retrieval-Augmented Generation (RAG)",
            "",
            "RAG combines information retrieval with large language models.",
            "It first retrieves relevant documents from a knowledge base,",
            "then passes those documents as context to the language model.",
            "",
            "Chunking Strategy",
            "Documents are split into overlapping chunks of ~800 characters.",
            "Overlap prevents context loss at chunk boundaries.",
            "",
            "Embeddings",
            "Each chunk is encoded into a dense vector representation.",
            "Similar chunks produce vectors that are close in vector space.",
            "",
            "Vector Search",
            "At query time the question is embedded and nearest-neighbour",
            "search finds the most semantically relevant chunks.",
            "",
            "Re-ranking",
            "A cross-encoder re-scores each (query, chunk) pair jointly,",
            "producing more accurate relevance scores than bi-encoders.",
        ]
        y = 750
        for line in lines:
            c.drawString(50, y, line)
            y -= 20
        c.save()
        print(f"   Demo PDF created at '{path}'")
    except ImportError:
        # Fallback: plain text pretending to be a PDF is not valid, so we
        # inform the user and exit gracefully.
        print("❌  'reportlab' not installed and no PDF found.")
        print("    Run:  pip install reportlab")
        print("    Or provide your own PDF as PDF_PATH in the script.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
