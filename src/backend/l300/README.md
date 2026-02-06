# L300 Azure AI Search Vector Index & Q&A Agent

A comprehensive, educational implementation of Azure AI Search with vector indexing and an Azure AI Foundry agent for RAG-based Q&A. This module is designed to help you understand and explain key concepts during technical interviews.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        L300 Q&A System Architecture                          │
└─────────────────────────────────────────────────────────────────────────────┘

   ┌──────────┐     ┌─────────────┐     ┌──────────────┐     ┌─────────────┐
   │   PDF    │────▶│   PyPDF2    │────▶│   Chunking   │────▶│  Embeddings │
   │ Document │     │  Extractor  │     │  (Overlap)   │     │  (3072 dim) │
   └──────────┘     └─────────────┘     └──────────────┘     └──────┬──────┘
                                                                    │
                                                                    ▼
   ┌──────────────────────────────────────────────────────────────────────────┐
   │                        Azure AI Search Index                              │
   │  ┌────────────────────────────────────────────────────────────────────┐  │
   │  │  Fields: id, title, chunk, page_number, chunk_vector (3072 dims)   │  │
   │  │  HNSW Algorithm: m=4, efConstruction=400, efSearch=500, cosine     │  │
   │  │  Semantic Config: title + chunk fields for re-ranking              │  │
   │  └────────────────────────────────────────────────────────────────────┘  │
   └──────────────────────────────────────────────────────────────────────────┘
                                        │
                                        │ Query
                                        ▼
   ┌──────────────────────────────────────────────────────────────────────────┐
   │                      Azure AI Foundry Agent                               │
   │  ┌────────────────────────────────────────────────────────────────────┐  │
   │  │  Model: gpt-4o-mini                                                │  │
   │  │  Tool: azure_ai_search (query_type: semantic)                      │  │
   │  │  RAG: Retrieves relevant chunks → Generates grounded response      │  │
   │  └────────────────────────────────────────────────────────────────────┘  │
   └──────────────────────────────────────────────────────────────────────────┘
                                        │
                                        │ Stream
                                        ▼
   ┌──────────────────────────────────────────────────────────────────────────┐
   │                        Interactive CLI (Rich)                             │
   │  Commands: /help, /quit, /search, /mode, /stats                          │
   └──────────────────────────────────────────────────────────────────────────┘
```

## Quick Start

```bash
# 1. Install dependencies
cd src/backend/l300
pip install -r requirements.txt

# 2. Create Azure Search service and vector index
python -m l300.create_search_resources

# 3. Index the PDF document
python -m l300.index_document

# 4. Start interactive Q&A
python -m l300.interactive_qa
```

---

## Core Concepts for Interview Preparation

### 1. HNSW Algorithm (Hierarchical Navigable Small Worlds)

**What it is:** A graph-based algorithm for Approximate Nearest Neighbor (ANN) search that enables fast similarity search in high-dimensional vector spaces.

**Why it matters:** Finding exact nearest neighbors in high-dimensional space is computationally expensive (O(n) for brute force). HNSW provides ~O(log n) search time with >95% recall.

#### How HNSW Works

```
Layer 3 (sparse):     A ─────────────────────────────── B
                      │                                  │
                      │                                  │
Layer 2:              A ─────── C ─────── D ─────────── B
                      │         │         │              │
                      │         │         │              │
Layer 1:              A ── E ── C ── F ── D ── G ── H ── B
                      │    │    │    │    │    │    │    │
                      │    │    │    │    │    │    │    │
Layer 0 (dense):      A-E-I-C-J-F-K-D-L-G-M-H-N-B-O-P-Q

Construction:
1. Each vector randomly assigned to layers (probability decreases with height)
2. At each layer, connect to M nearest neighbors
3. Top layers have fewer nodes, enabling "fast travel"
4. Bottom layer has all nodes for precise search

Search:
1. Start at entry point in top layer
2. Greedily move to nearest neighbor
3. When stuck (local minimum), descend to next layer
4. Repeat until bottom layer reached
5. Return K nearest neighbors from bottom layer
```

#### HNSW Parameters

| Parameter | Default | Description | Trade-off |
|-----------|---------|-------------|-----------|
| **m** | 4 | Max connections per node | Higher = better recall, more memory |
| **efConstruction** | 400 | Build-time candidate pool | Higher = better quality, slower build |
| **efSearch** | 500 | Query-time candidate pool | Higher = better recall, slower query |
| **metric** | cosine | Distance function | cosine for text, euclidean for spatial |

#### Interview Q&A

**Q: Why use HNSW instead of brute-force search?**
A: Brute-force requires comparing the query against all N vectors (O(N)). For 1 million vectors, that's 1 million comparisons per query. HNSW achieves O(log N) search time by organizing vectors in a hierarchical graph structure, enabling "fast travel" through sparse upper layers before precise search in dense lower layers.

**Q: How does the 'm' parameter affect recall vs. memory?**
A: Higher `m` creates more connections per node, improving recall (ability to find true nearest neighbors) but increasing memory usage (more edges to store) and construction time. For 3072-dimensional vectors, m=16-32 typically balances recall (~95%+) with reasonable memory overhead.

---

### 2. Vector Similarity Metrics

**What they measure:** How "similar" two vectors are in the embedding space. The choice of metric affects both search results and performance.

#### Cosine Similarity (Default for Text)

```
                    A · B
cos(θ) = ─────────────────────
         ||A|| × ||B||

Range: -1 (opposite) to 1 (identical)

Why for text embeddings:
- Measures angle between vectors, ignoring magnitude
- "dog" and "DOG DOG DOG" should be equally similar to "puppy"
- Azure OpenAI embeddings are normalized, so cosine = dot product
```

#### Dot Product

```
A · B = Σ(a_i × b_i)

Range: -∞ to +∞

When to use:
- Pre-normalized vectors (equivalent to cosine)
- When magnitude carries information
- Slightly faster computation (no normalization)
```

#### Euclidean Distance (L2)

```
d(A, B) = √(Σ(a_i - b_i)²)

Range: 0 (identical) to ∞

When to use:
- Spatial data (coordinates, physical properties)
- When absolute position matters
- Not recommended for text embeddings
```

#### Interview Q&A

**Q: Why is cosine similarity preferred for text embeddings?**
A: Text embeddings encode semantic meaning as direction in vector space, not magnitude. Cosine similarity measures the angle between vectors, making it invariant to vector length. This means "AI" and "artificial intelligence" (different word counts) can still be highly similar because they point in similar directions.

---

### 3. Semantic Ranking

**What it is:** A re-ranking layer that uses Microsoft's language understanding models to improve search relevance beyond keyword matching.

#### How It Works

```
Query: "How do I handle rate limits in Azure OpenAI?"

Step 1: BM25 Retrieval (Top 50)
┌─────────────────────────────────────────────────────────────┐
│ Doc 1: "Azure OpenAI rate limits are 10,000 TPM..."  [0.85] │
│ Doc 2: "Rate limiting in APIs ensures fair usage..." [0.82] │
│ Doc 3: "OpenAI pricing and limits documentation..." [0.80]  │
│ Doc 4: "Handle errors with exponential backoff..."   [0.78] │
│ ...                                                         │
└─────────────────────────────────────────────────────────────┘

Step 2: Semantic Re-ranking (Language Model)
┌─────────────────────────────────────────────────────────────┐
│ Doc 4: "Handle errors with exponential backoff..."   [3.8]  │ ← Promoted!
│ Doc 1: "Azure OpenAI rate limits are 10,000 TPM..."  [3.2]  │
│ Doc 2: "Rate limiting in APIs ensures fair usage..." [1.5]  │ ← Demoted
│ Doc 3: "OpenAI pricing and limits documentation..." [1.2]   │ ← Demoted
└─────────────────────────────────────────────────────────────┘

Why Doc 4 was promoted:
- BM25 matched keywords but missed semantic intent
- User wants to HANDLE limits, not just know what they are
- Doc 4 about "handling errors" is semantically more relevant
```

#### Query Types in Azure AI Search

| Query Type | What It Does | Best For | Scores |
|------------|--------------|----------|--------|
| **simple** | BM25 keyword matching | Exact term search | @search.score |
| **full** | Lucene syntax (AND, OR, wildcards) | Power users | @search.score |
| **semantic** | BM25 + semantic re-ranking | Natural language Q&A | @search.score + @search.rerankerScore |
| **vector** | Pure embedding similarity | Conceptual search | @search.score (similarity) |
| **semantic_hybrid** | BM25 + vector + semantic | **RECOMMENDED** | All scores merged via RRF |

#### Reranker Score Interpretation

| Score Range | Interpretation | Action |
|-------------|----------------|--------|
| 3.0 - 4.0 | High relevance | Show prominently |
| 2.0 - 3.0 | Medium relevance | Include in results |
| 1.0 - 2.0 | Low relevance | Include with caution |
| 0.0 - 1.0 | Very low | Consider filtering out |

---

### 4. Hybrid Search & Reciprocal Rank Fusion (RRF)

**What it is:** Combining multiple search approaches (BM25, vector, semantic) to leverage the strengths of each.

#### Why Hybrid Search?

```
Keyword Search (BM25) strengths:
✓ Exact term matching ("error code 429")
✓ Acronyms and proper nouns ("RBAC", "GPT-4")
✓ No cold start problem
✗ Misses synonyms and paraphrases

Vector Search strengths:
✓ Semantic similarity ("rate limiting" ≈ "throttling")
✓ Cross-language matching
✓ Understands context and intent
✗ May miss exact keyword matches
✗ Requires embeddings for all documents

Hybrid combines both:
✓ Exact matches from keyword search
✓ Semantic understanding from vector search
✓ Quality boost from semantic re-ranking
```

#### Reciprocal Rank Fusion (RRF)

```
RRF Score = Σ (1 / (k + rank_i))

Where:
- k = constant (typically 60)
- rank_i = position in ranked list i

Example:
Document A: rank 1 in BM25, rank 5 in vector
RRF_A = 1/(60+1) + 1/(60+5) = 0.0164 + 0.0154 = 0.0318

Document B: rank 3 in BM25, rank 1 in vector
RRF_B = 1/(60+3) + 1/(60+1) = 0.0159 + 0.0164 = 0.0323

Result: Document B ranks higher (0.0323 > 0.0318)
- Both documents appear in top results of both methods
- RRF balances their positions fairly
```

---

### 5. Faceted Navigation

**What it is:** Enables users to filter and explore search results by categories/attributes. Common in e-commerce (filter by price, brand, size).

#### Implementation

```python
# Field Definition
SearchField(
    name="category",
    type=SearchFieldDataType.String,
    filterable=True,   # Enable $filter queries
    facetable=True,    # Enable facet counts
    searchable=False   # Don't include in full-text search
)

# Query with Facets
results = search_client.search(
    search_text="machine learning",
    facets=["category,count:10", "author,count:5"],
    filter="category eq 'Azure AI'"
)

# Response includes facet counts:
{
    "facets": {
        "category": [
            {"value": "Azure AI", "count": 45},
            {"value": "Machine Learning", "count": 32},
            {"value": "Data Science", "count": 18}
        ]
    }
}
```

#### Field Attributes

| Attribute | Purpose | Performance Impact |
|-----------|---------|-------------------|
| **searchable** | Include in full-text search | Increases index size |
| **filterable** | Use in $filter expressions | Requires inverted index |
| **facetable** | Enable facet counts | Additional computation |
| **sortable** | Allow orderby | Requires sorted index |
| **retrievable** | Return in results | Default true |

---

### 6. Autocomplete & Suggesters

**What it is:** As-you-type suggestions that help users formulate queries before submitting.

#### How Suggesters Work

```
Index Configuration:
suggester_config = {
    "name": "title-suggester",
    "source_fields": ["title"],
    "search_mode": "analyzingInfixMatching"
}

Search Modes:
┌────────────────────────────────────────────────────────────────┐
│ analyzingInfixMatching (most flexible):                        │
│   "learn" matches "machine learning", "learn python"           │
│   Generates prefix sequences from all tokens                   │
│                                                                │
│ twoWayAnalyzingInfixMatching:                                  │
│   Also matches from end of terms                               │
│   "ning" matches "machine learning"                            │
└────────────────────────────────────────────────────────────────┘

User Types: "mach"
Suggester Returns:
- "machine learning fundamentals"
- "machine vision applications"
- "machining best practices"
```

#### Implementation

```python
from azure.search.documents import SearchClient

# Autocomplete (partial word completion)
autocomplete_results = search_client.autocomplete(
    search_text="mach",
    suggester_name="title-suggester",
    mode="twoTerms"  # Returns up to 2 matching terms
)
# Result: ["machine learning", "machine vision"]

# Suggest (full document suggestions)
suggest_results = search_client.suggest(
    search_text="azure open",
    suggester_name="title-suggester",
    select=["title", "category"]
)
# Result: Full documents matching "azure open*"
```

---

### 7. Chunking Strategies

**Why chunking matters:** Embedding models have token limits, and chunk size affects retrieval precision.

#### Comparison

| Strategy | Description | Pros | Cons |
|----------|-------------|------|------|
| **Fixed-size** | Split every N chars | Simple, predictable | May split mid-sentence |
| **Sentence** | Split on sentence boundaries | Respects grammar | Variable sizes |
| **Paragraph** | Split on \n\n | Preserves logical units | May be too large |
| **Semantic** | Use embeddings to find topic breaks | Best quality | Most expensive |
| **Recursive** | Try separators in order | Good balance | Complex logic |

#### Overlap Importance

```
Without overlap:
┌────────────────┐ ┌────────────────┐
│ The quick brown│ │fox jumps over  │
│                │ │the lazy dog.   │
└────────────────┘ └────────────────┘
Query: "brown fox" → Matches neither chunk!

With 20% overlap:
┌────────────────────┐
│ The quick brown fox│
└───────┬────────────┘
        │ overlap
┌───────┴────────────┐
│ brown fox jumps    │
│ over the lazy dog. │
└────────────────────┘
Query: "brown fox" → Matches overlap region!
```

---

## File Reference

| File | Purpose |
|------|---------|
| `config.py` | Centralized configuration with educational comments |
| `create_search_resources.py` | Creates Azure AI Search service and vector index |
| `index_document.py` | PDF processing, chunking, embedding, indexing |
| `qa_agent.py` | Azure AI Foundry agent with RAG capabilities |
| `interactive_qa.py` | CLI interface for Q&A |

---

## Environment Variables

```bash
# Azure AI Foundry
AZURE_AI_PROJECT_ENDPOINT=https://xxx.services.ai.azure.com/api/projects/xxx
AZURE_API_KEY=your-api-key

# Azure Resources
AZURE_SUBSCRIPTION_ID=your-subscription-id
AZURE_RESOURCE_GROUP=foundry-rg

# Azure AI Search
AZURE_SEARCH_SERVICE_NAME=l300-search-xxx
AZURE_SEARCH_INDEX_NAME=l300-vector-index

# Embedding Model
AZURE_EMBEDDING_MODEL=text-embedding-3-large
AZURE_EMBEDDING_DIMENSIONS=3072

# LLM Model
AZURE_LLM_MODEL=gpt-4o-mini
```

---

## Interview Tips Summary

1. **HNSW**: Explain the graph layers, search process, and parameter trade-offs
2. **Cosine vs Euclidean**: Know when to use each (cosine for text, euclidean for spatial)
3. **Semantic Ranking**: Explain the two-phase approach (retrieval → re-ranking)
4. **Hybrid Search**: Describe how RRF merges results from multiple approaches
5. **Chunking**: Discuss overlap importance and strategy selection based on content
6. **Query Types**: Know when to use simple vs semantic vs vector vs hybrid

---

## References

- [Azure AI Search Documentation](https://learn.microsoft.com/en-us/azure/search/)
- [Vector Search in Azure AI Search](https://learn.microsoft.com/en-us/azure/search/vector-search-overview)
- [Semantic Ranking](https://learn.microsoft.com/en-us/azure/search/semantic-ranking)
- [Azure AI Foundry Agents](https://learn.microsoft.com/en-us/azure/ai-services/agents/)
- [HNSW Paper](https://arxiv.org/abs/1603.09320)
