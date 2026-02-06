"""
L300 Azure AI Search Vector Index & Q&A Agent Module

This module provides a comprehensive implementation for:
1. Creating Azure AI Search services with vector indexes (HNSW algorithm)
2. Processing PDF documents into searchable chunks with embeddings
3. Building Azure AI Foundry agents for RAG-based Q&A
4. Interactive CLI for natural language document queries

Educational Purpose:
    This code is heavily documented to explain key concepts for interview preparation:
    - HNSW (Hierarchical Navigable Small Worlds) algorithm
    - Vector similarity metrics (cosine, dot product, euclidean)
    - Semantic ranking and re-ranking
    - Hybrid search (BM25 + Vector + Semantic)
    - Faceted navigation and autocomplete

Usage:
    # Step 1: Create Azure Search resources
    python -m l300.create_search_resources

    # Step 2: Index the PDF document
    python -m l300.index_document

    # Step 3: Start interactive Q&A
    python -m l300.interactive_qa

Author: Generated for L300 interview preparation
"""

__version__ = "1.0.0"
__all__ = [
    "config",
    "create_search_resources",
    "index_document",
    "qa_agent",
    "interactive_qa",
]
