"""
L300 Configuration Module

This module centralizes all configuration settings for the L300 Azure AI Search
and Q&A Agent implementation. Each configuration option is documented to explain
its purpose and impact on the system.

=============================================================================
INTERVIEW TIP: Configuration Management
=============================================================================
In production systems, configuration should follow the "12-Factor App" principles:
1. Store config in environment variables (not code)
2. Use secrets management (Azure Key Vault, AWS Secrets Manager)
3. Separate config for dev/staging/prod environments
4. Never commit secrets to source control

This module demonstrates both approaches:
- Direct configuration (for learning/development)
- Environment variable overrides (for production)
=============================================================================
"""

import os
import uuid
from dataclasses import dataclass, field
from typing import Optional


# =============================================================================
# AZURE AI PROJECT CONFIGURATION
# =============================================================================
# The Azure AI Foundry project endpoint is the central hub for managing:
# - AI models (GPT-4, embeddings)
# - Connections (to Azure AI Search, storage, etc.)
# - Agents and their configurations
#
# Format: https://{resource-name}.services.ai.azure.com/api/projects/{project-name}
# =============================================================================

AZURE_PROJECT_ENDPOINT = os.getenv(
    "AZURE_AI_PROJECT_ENDPOINT",
    "https://slysik-9276-resource.services.ai.azure.com/api/projects/slysik-9276"
)

# API Key for authentication (use DefaultAzureCredential in production)
# WARNING: Never commit API keys to source control in real projects!
AZURE_API_KEY = os.getenv(
    "AZURE_API_KEY",
    ""  # Set via environment variable
)


# =============================================================================
# AZURE RESOURCE CONFIGURATION
# =============================================================================
# Resource Group: Logical container for Azure resources
# - Groups related resources for management, billing, and access control
# - Deleting a resource group deletes all resources within it
# =============================================================================

RESOURCE_GROUP = os.getenv("AZURE_RESOURCE_GROUP", "foundry-rg")

# Subscription ID is required for resource management operations
# Get it from: az account show --query id -o tsv
SUBSCRIPTION_ID = os.getenv("AZURE_SUBSCRIPTION_ID", "")


# =============================================================================
# AZURE AI SEARCH CONFIGURATION
# =============================================================================
#
# INTERVIEW TIP: Azure AI Search Service Tiers
# ============================================
# | Tier              | Storage | Indexes | Replicas | Best For                |
# |-------------------|---------|---------|----------|-------------------------|
# | Free              | 50 MB   | 3       | 1        | Learning/POC            |
# | Basic             | 2 GB    | 15      | 3        | Small production        |
# | Standard S1       | 25 GB   | 50      | 12       | Medium production       |
# | Standard S2       | 100 GB  | 200     | 12       | Large production        |
# | Standard S3       | 200 GB  | 200     | 12       | Very large production   |
# | Storage Optimized | 2 TB    | 1000    | 12       | Analytics workloads     |
#
# Key Concepts:
# - Replicas: Copies of index for high availability and query throughput
# - Partitions: Horizontal scaling of storage and indexing
# - Search Units (SU) = Replicas × Partitions
# =============================================================================

# Search service name - using existing service created previously
# NOTE: If creating a new service, generate a unique suffix with uuid.uuid4()[:8]
SEARCH_SERVICE_NAME = os.getenv(
    "AZURE_SEARCH_SERVICE_NAME",
    "l300-search-5270cc69"  # Fixed name for existing service
)

# Search service endpoint (constructed after service creation)
SEARCH_ENDPOINT = os.getenv(
    "AZURE_SEARCH_ENDPOINT",
    f"https://{SEARCH_SERVICE_NAME}.search.windows.net"
)

# Index name for storing document vectors
INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME", "l300-vector-index")

# Search service SKU (tier)
SEARCH_SKU = os.getenv("AZURE_SEARCH_SKU", "basic")

# Search service admin API key (for authentication)
# This is set after the search service is created
AZURE_SEARCH_API_KEY = os.getenv(
    "AZURE_SEARCH_API_KEY",
    ""  # Set via environment variable
)


# =============================================================================
# EMBEDDING MODEL CONFIGURATION
# =============================================================================
#
# INTERVIEW TIP: Embedding Models Comparison
# ==========================================
# | Model                    | Dimensions | Max Tokens | Quality | Cost    |
# |--------------------------|------------|------------|---------|---------|
# | text-embedding-ada-002   | 1536       | 8191       | Good    | Low     |
# | text-embedding-3-small   | 1536       | 8191       | Better  | Low     |
# | text-embedding-3-large   | 3072       | 8191       | Best    | Medium  |
#
# Dimension Impact:
# - Higher dimensions = More semantic nuance captured
# - Higher dimensions = More storage (dims × 4 bytes per vector)
# - Higher dimensions = Slightly slower similarity computation
#
# text-embedding-3-large (3072 dims) is recommended for:
# - Complex documents with technical content
# - Multi-language scenarios
# - When quality matters more than cost
# =============================================================================

EMBEDDING_MODEL = os.getenv("AZURE_EMBEDDING_MODEL", "text-embedding-3-large")
EMBEDDING_DIMENSIONS = int(os.getenv("AZURE_EMBEDDING_DIMENSIONS", "3072"))

# Azure OpenAI endpoint for embedding generation
# Format: https://{resource-name}.openai.azure.com/
AZURE_OPENAI_ENDPOINT = os.getenv(
    "AZURE_OPENAI_ENDPOINT",
    "https://slysik-9276-resource.openai.azure.com/"
)

# Deployment name for the embedding model
EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")


# =============================================================================
# LLM MODEL CONFIGURATION
# =============================================================================
#
# INTERVIEW TIP: GPT Model Selection
# ===================================
# | Model        | Context | Speed  | Cost   | Best For                      |
# |--------------|---------|--------|--------|-------------------------------|
# | gpt-4o       | 128K    | Fast   | Medium | Complex reasoning, analysis   |
# | gpt-4o-mini  | 128K    | Faster | Low    | Most Q&A tasks, cost-optimal  |
# | gpt-4        | 8K/32K  | Medium | High   | Legacy, complex tasks         |
# | gpt-35-turbo | 4K/16K  | Fast   | Low    | Simple tasks, high volume     |
#
# gpt-4o-mini is recommended for RAG Q&A because:
# - Fast response times improve user experience
# - Lower cost allows more queries
# - Sufficient capability for grounded Q&A (context provided by search)
# =============================================================================

LLM_MODEL = os.getenv("AZURE_LLM_MODEL", "gpt-4o-mini")
LLM_DEPLOYMENT = os.getenv("AZURE_LLM_DEPLOYMENT", "gpt-4o-mini")


# =============================================================================
# CHUNKING CONFIGURATION
# =============================================================================
#
# INTERVIEW TIP: Chunking Strategy Deep Dive
# ==========================================
#
# WHY CHUNKING MATTERS:
# 1. Embedding models have token limits (8191 for text-embedding-3)
# 2. Smaller chunks = More precise retrieval (find exact answer)
# 3. Larger chunks = More context per result (understand broader topic)
# 4. Overlap prevents information loss at chunk boundaries
#
# CHUNKING STRATEGIES:
#
# 1. Fixed-Size Chunking (implemented here)
#    - Simple, predictable chunk sizes
#    - May split mid-sentence or mid-paragraph
#    - Best for: Uniform document structures
#
# 2. Sentence-Based Chunking
#    - Respects sentence boundaries using NLP (spaCy, NLTK)
#    - Variable chunk sizes
#    - Best for: Narrative text, articles
#
# 3. Paragraph-Based Chunking
#    - Splits on paragraph markers (\n\n)
#    - Preserves logical units
#    - Best for: Well-structured documents
#
# 4. Semantic Chunking
#    - Uses embeddings to find natural topic breaks
#    - Highest quality, highest cost
#    - Best for: Mixed content, complex documents
#
# 5. Recursive Character Splitting (LangChain pattern)
#    - Tries separators in order: \n\n, \n, ., space
#    - Falls back gracefully
#    - Best for: General purpose
#
# OVERLAP CALCULATION:
# - Too little overlap: Context loss at boundaries
# - Too much overlap: Redundancy, higher storage cost
# - Rule of thumb: 10-20% of chunk size
#
# Example: 1000 char chunk with 200 char overlap
# Chunk 1: chars 0-1000
# Chunk 2: chars 800-1800 (200 char overlap with chunk 1)
# Chunk 3: chars 1600-2600 (200 char overlap with chunk 2)
# =============================================================================

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))  # Characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))  # Overlap between chunks
MIN_CHUNK_SIZE = int(os.getenv("MIN_CHUNK_SIZE", "100"))  # Minimum viable chunk


# =============================================================================
# HNSW ALGORITHM CONFIGURATION
# =============================================================================
#
# INTERVIEW TIP: HNSW Algorithm Deep Dive
# =======================================
#
# WHAT IS HNSW?
# Hierarchical Navigable Small Worlds - a graph-based algorithm for
# Approximate Nearest Neighbor (ANN) search. It's the default algorithm
# in Azure AI Search for vector similarity.
#
# HOW IT WORKS:
# 1. CONSTRUCTION PHASE:
#    - Build a multi-layer graph (like a skip list)
#    - Top layers are sparse (few nodes, long-range connections)
#    - Bottom layers are dense (many nodes, local connections)
#    - Each node connects to M neighbors per layer
#
# 2. SEARCH PHASE:
#    - Start at top layer's entry point
#    - Greedily navigate to nearest neighbor in current layer
#    - When stuck, descend to next layer
#    - Continue until reaching bottom layer
#    - Return k nearest neighbors from bottom layer
#
# PARAMETERS EXPLAINED:
#
# m (default: 4, range: 4-100)
#    - Maximum connections per node per layer
#    - Higher m = Better recall, more memory, slower indexing
#    - Lower m = Faster indexing, less memory, lower recall
#    - Recommendation: 16 for high-dimensional vectors (>256 dims)
#
# efConstruction (default: 400, range: 100-1000)
#    - Build-time quality factor (search candidates during construction)
#    - Higher = Better graph quality, slower indexing
#    - Must be >= 2 * m
#    - Recommendation: 400-500 for production quality
#
# efSearch (default: 500, range: 100-1000)
#    - Query-time quality factor (search candidates during query)
#    - Higher = Better recall, slower queries
#    - Can be tuned per-query for speed/quality trade-off
#    - Recommendation: Start at 500, tune based on latency requirements
#
# metric (similarity function)
#    - "cosine": Angle between vectors (range: -1 to 1, normalized)
#      Best for: Text embeddings (default choice)
#    - "dotProduct": Dot product (range: depends on magnitude)
#      Best for: Pre-normalized vectors, when you need magnitude info
#    - "euclidean": L2 distance (range: 0 to infinity)
#      Best for: When absolute position matters
#
# TRADE-OFFS SUMMARY:
# | Parameter      | Higher Value Impact                              |
# |----------------|--------------------------------------------------|
# | m              | Better recall, more memory, slower indexing      |
# | efConstruction | Better index quality, slower indexing            |
# | efSearch       | Better query recall, slower queries              |
# =============================================================================

@dataclass
class HNSWConfig:
    """Configuration for HNSW algorithm parameters."""

    m: int = 4
    """Maximum connections per node per layer. Higher = better recall, more memory."""

    ef_construction: int = 400
    """Build-time quality. Higher = better index, slower build. Must be >= 2*m."""

    ef_search: int = 500
    """Query-time quality. Higher = better recall, slower queries."""

    metric: str = "cosine"
    """Similarity metric: 'cosine', 'dotProduct', or 'euclidean'."""


# Default HNSW configuration
HNSW_CONFIG = HNSWConfig(
    m=int(os.getenv("HNSW_M", "4")),
    ef_construction=int(os.getenv("HNSW_EF_CONSTRUCTION", "400")),
    ef_search=int(os.getenv("HNSW_EF_SEARCH", "500")),
    metric=os.getenv("HNSW_METRIC", "cosine")
)


# =============================================================================
# SEMANTIC SEARCH CONFIGURATION
# =============================================================================
#
# INTERVIEW TIP: Semantic Ranking Deep Dive
# =========================================
#
# WHAT IS SEMANTIC RANKING?
# A re-ranking layer that uses Microsoft's language understanding models
# to improve search relevance beyond keyword matching.
#
# HOW IT WORKS:
# 1. Initial retrieval: BM25 or vector search gets top-N candidates (default: 50)
# 2. Semantic re-ranking: Language model scores each result for relevance
# 3. Results reordered by semantic relevance score
#
# QUERY TYPES IN AZURE AI SEARCH:
#
# "simple" (BM25 only)
#    - Traditional keyword matching with TF-IDF weighting
#    - Fast, works for exact keyword queries
#    - Score: @search.score (BM25 score)
#
# "full" (Lucene syntax)
#    - Advanced query syntax (AND, OR, NOT, wildcards, fuzzy)
#    - For power users needing precise control
#
# "semantic" (BM25 + semantic re-ranking)
#    - Keyword search followed by semantic re-ranking
#    - Best for natural language questions
#    - Scores: @search.score (BM25) + @search.rerankerScore (0-4)
#
# "vector" (vector similarity only)
#    - Pure embedding-based similarity search
#    - Best for conceptual/thematic queries
#    - Score: @search.score (similarity score)
#
# "semantic_hybrid" (BM25 + vector + semantic)
#    - Combines all three approaches
#    - Uses Reciprocal Rank Fusion (RRF) to merge results
#    - RECOMMENDED for most Q&A scenarios
#
# PRIORITIZED FIELDS:
# - title_field: Document title (high semantic weight)
# - content_fields: Main text content for analysis
# - keywords_fields: Important terms (optional)
#
# @search.rerankerScore INTERPRETATION:
# | Score Range | Interpretation                    |
# |-------------|-----------------------------------|
# | 3.0 - 4.0   | High relevance (strong match)     |
# | 2.0 - 3.0   | Medium relevance (good match)     |
# | 1.0 - 2.0   | Low relevance (partial match)     |
# | 0.0 - 1.0   | Very low relevance (weak match)   |
# =============================================================================

@dataclass
class SemanticConfig:
    """Configuration for semantic search."""

    config_name: str = "l300-semantic-config"
    """Name of the semantic configuration in the index."""

    title_field: str = "title"
    """Field containing document titles (high semantic weight)."""

    content_fields: list = field(default_factory=lambda: ["chunk"])
    """Fields containing main content for semantic analysis."""

    keywords_fields: list = field(default_factory=lambda: ["keywords"])
    """Fields containing important keywords."""

    default_query_type: str = "semantic"
    """Default query type: 'simple', 'semantic', 'vector', 'semantic_hybrid'."""


SEMANTIC_CONFIG = SemanticConfig(
    config_name=os.getenv("SEMANTIC_CONFIG_NAME", "l300-semantic-config"),
    title_field=os.getenv("SEMANTIC_TITLE_FIELD", "title"),
    content_fields=os.getenv("SEMANTIC_CONTENT_FIELDS", "chunk").split(","),
    default_query_type=os.getenv("DEFAULT_QUERY_TYPE", "semantic")
)


# =============================================================================
# AGENT CONFIGURATION
# =============================================================================
#
# INTERVIEW TIP: Azure AI Foundry Agents
# ======================================
#
# WHAT ARE AGENTS?
# Agents are AI assistants that can use tools to accomplish tasks.
# Azure AI Foundry agents support:
# - azure_ai_search: RAG with Azure AI Search
# - code_interpreter: Execute Python code
# - function: Custom function calling
# - bing_grounding: Web search with Bing
#
# AGENT LIFECYCLE:
# 1. CREATE: Define agent with model, instructions, tools
# 2. THREAD: Create conversation thread for context
# 3. MESSAGE: Add user message to thread
# 4. RUN: Execute agent to generate response
# 5. CLEANUP: Delete agent when done (prevents resource leaks)
#
# CONNECTION RESOLUTION:
# Agents need connection IDs to access Azure AI Search.
# Connection ID format: /subscriptions/{sub}/resourceGroups/{rg}/...
# Resolved by iterating project.connections.list() and matching type/name.
# =============================================================================

@dataclass
class AgentConfig:
    """Configuration for the Q&A agent."""

    name: str = "L300-QA-Agent"
    """Display name for the agent."""

    model: str = "gpt-4o-mini"
    """LLM model deployment to use."""

    instructions: str = """You are a helpful Q&A assistant for Azure AI Foundry L300 documentation.

Your role is to answer questions about Azure AI concepts, best practices, and implementation details based on the indexed documentation.

Guidelines:
1. ALWAYS search the index before answering questions
2. Cite specific sections when referencing content
3. If information is not in the index, say so clearly
4. Provide detailed technical explanations when appropriate
5. Include code examples when relevant
6. Explain concepts in a way suitable for interview preparation

When answering:
- Be accurate and grounded in the source material
- Highlight key concepts and best practices
- Point out common pitfalls and how to avoid them
- Suggest related topics the user might want to explore"""

    query_type: str = "semantic"
    """Query type for Azure AI Search: 'simple', 'semantic', 'vector'."""

    top_k: int = 5
    """Number of documents to retrieve for each query."""


AGENT_CONFIG = AgentConfig(
    name=os.getenv("AGENT_NAME", "L300-QA-Agent"),
    model=os.getenv("AGENT_MODEL", "gpt-4o-mini"),
    query_type=os.getenv("AGENT_QUERY_TYPE", "semantic"),
    top_k=int(os.getenv("AGENT_TOP_K", "5"))
)


# =============================================================================
# PDF SOURCE CONFIGURATION
# =============================================================================

PDF_SOURCE_PATH = os.getenv(
    "PDF_SOURCE_PATH",
    "/Users/slysik/Downloads/ai-foundry-l300.pdf"
)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def print_config():
    """Print current configuration for debugging."""
    print("=" * 60)
    print("L300 Configuration")
    print("=" * 60)
    print(f"Azure Project Endpoint: {AZURE_PROJECT_ENDPOINT}")
    print(f"Resource Group: {RESOURCE_GROUP}")
    print(f"Search Service: {SEARCH_SERVICE_NAME}")
    print(f"Search Endpoint: {SEARCH_ENDPOINT}")
    print(f"Index Name: {INDEX_NAME}")
    print(f"Embedding Model: {EMBEDDING_MODEL} ({EMBEDDING_DIMENSIONS} dims)")
    print(f"LLM Model: {LLM_MODEL}")
    print(f"Chunk Size: {CHUNK_SIZE} chars (overlap: {CHUNK_OVERLAP})")
    print(f"HNSW: m={HNSW_CONFIG.m}, efConstruction={HNSW_CONFIG.ef_construction}")
    print(f"Query Type: {SEMANTIC_CONFIG.default_query_type}")
    print(f"PDF Source: {PDF_SOURCE_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
