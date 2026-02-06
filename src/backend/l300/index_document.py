"""
Document Indexing Module

This module handles PDF processing, text chunking, embedding generation,
and uploading documents to Azure AI Search.

=============================================================================
INTERVIEW TIP: Document Processing Pipeline
=============================================================================
A typical RAG document processing pipeline:

1. EXTRACTION: Get raw text from documents (PDF, DOCX, HTML)
   - Tools: PyPDF2, pdfplumber, python-docx, BeautifulSoup
   - Azure: Document Intelligence for complex layouts

2. CHUNKING: Split text into searchable segments
   - Balance: Small chunks = precise retrieval, large chunks = more context
   - Overlap: Prevents information loss at boundaries

3. EMBEDDING: Convert text to vectors
   - Model: text-embedding-3-large (3072 dims) for best quality
   - Batch processing for efficiency

4. INDEXING: Upload to search service
   - Batch uploads (max 1000 docs per batch)
   - merge_or_upload for idempotent updates
=============================================================================

Usage:
    python -m l300.index_document

    Or programmatically:
    from l300.index_document import index_pdf
    await index_pdf("/path/to/document.pdf")
"""

import asyncio
import hashlib
import logging
import os
import sys
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

# PDF processing
import PyPDF2

# Azure SDK
from azure.identity import DefaultAzureCredential, AzureCliCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.core.credentials import AzureKeyCredential

# OpenAI for embeddings
from openai import AzureOpenAI

# Local config
try:
    from l300.config import (
        SEARCH_ENDPOINT,
        INDEX_NAME,
        AZURE_OPENAI_ENDPOINT,
        AZURE_API_KEY,
        AZURE_SEARCH_API_KEY,
        EMBEDDING_DEPLOYMENT,
        EMBEDDING_DIMENSIONS,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
        MIN_CHUNK_SIZE,
        PDF_SOURCE_PATH,
        print_config,
    )
except ModuleNotFoundError:
    from config import (
        SEARCH_ENDPOINT,
        INDEX_NAME,
        AZURE_OPENAI_ENDPOINT,
        AZURE_API_KEY,
        AZURE_SEARCH_API_KEY,
        EMBEDDING_DEPLOYMENT,
        EMBEDDING_DIMENSIONS,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
        MIN_CHUNK_SIZE,
        PDF_SOURCE_PATH,
        print_config,
    )

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class DocumentChunk:
    """
    Represents a chunk of text extracted from a document.

    INTERVIEW TIP: Why track metadata?
    - page_number: For citation and reference
    - chunk_index: For ordering and reconstruction
    - source_file: For multi-document indexes
    - title: For display and semantic ranking

    In production, you might also track:
    - section_heading: For hierarchical navigation
    - timestamp: For freshness ranking
    - author: For authority weighting
    """
    id: str
    title: str
    chunk: str
    page_number: int
    chunk_index: int
    source_file: str
    chunk_vector: Optional[List[float]] = None


# =============================================================================
# PDF TEXT EXTRACTION
# =============================================================================
#
# INTERVIEW TIP: PDF Extraction Challenges
# =========================================
# PDFs are designed for display, not data extraction. Challenges include:
#
# 1. Text ordering: Multi-column layouts may extract in wrong order
# 2. Tables: Cell content may be jumbled
# 3. Images: Embedded text in images not extracted
# 4. OCR: Scanned PDFs need OCR (Optical Character Recognition)
# 5. Encoding: Special characters may be corrupted
#
# Tools comparison:
# | Tool             | Speed  | Quality | Tables | OCR |
# |------------------|--------|---------|--------|-----|
# | PyPDF2           | Fast   | Basic   | No     | No  |
# | pdfplumber       | Medium | Good    | Yes    | No  |
# | PyMuPDF (fitz)   | Fast   | Good    | Yes    | No  |
# | Azure Doc Intel  | Slow   | Best    | Yes    | Yes |
#
# For complex documents, Azure Document Intelligence is recommended.
# =============================================================================

def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extract text content from a PDF file, page by page.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of dictionaries with page_number and text content

    Educational Notes:
        PyPDF2 extracts text in reading order (usually left-to-right, top-to-bottom).
        For complex layouts, consider using pdfplumber or Azure Document Intelligence.
    """
    logger.info(f"Extracting text from: {pdf_path}")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages = []

    with open(pdf_path, "rb") as pdf_file:
        pdf_reader = PyPDF2.PdfReader(pdf_file)

        # Check for encryption
        if pdf_reader.is_encrypted:
            logger.warning("PDF is encrypted. Attempting to decrypt with empty password.")
            try:
                pdf_reader.decrypt("")
            except Exception as e:
                raise ValueError(f"Cannot decrypt PDF: {e}")

        total_pages = len(pdf_reader.pages)
        logger.info(f"Total pages: {total_pages}")

        for page_num, page in enumerate(pdf_reader.pages, start=1):
            try:
                text = page.extract_text()

                if text and text.strip():
                    pages.append({
                        "page_number": page_num,
                        "text": text.strip()
                    })

                # Progress logging every 10 pages
                if page_num % 10 == 0:
                    logger.info(f"Processed {page_num}/{total_pages} pages")

            except Exception as e:
                logger.warning(f"Error extracting page {page_num}: {e}")
                continue

    logger.info(f"Extracted text from {len(pages)} pages")
    return pages


# =============================================================================
# TEXT CHUNKING
# =============================================================================
#
# INTERVIEW TIP: Chunking Strategy Deep Dive
# ==========================================
# Chunking is critical for RAG quality. Key considerations:
#
# 1. CHUNK SIZE:
#    - Too small (100 chars): Loses context, retrieves fragments
#    - Too large (5000 chars): Dilutes relevance, wastes tokens
#    - Sweet spot: 500-1500 chars for most text
#
# 2. OVERLAP:
#    - Purpose: Ensures no information is lost at boundaries
#    - Rule of thumb: 10-20% of chunk size
#    - Example: 1000 char chunks with 200 char overlap
#
# 3. BOUNDARY DETECTION:
#    - Fixed-size: Simple but may split mid-sentence
#    - Sentence-aware: Respects sentence boundaries
#    - Semantic: Uses embeddings to find natural breaks
#
# This implementation uses fixed-size chunking with overlap,
# which is simple and works well for most use cases.
# =============================================================================

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    min_chunk_size: int = MIN_CHUNK_SIZE
) -> List[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: The text to chunk
        chunk_size: Target size for each chunk (in characters)
        chunk_overlap: Number of characters to overlap between chunks
        min_chunk_size: Minimum chunk size (smaller chunks are discarded)

    Returns:
        List of text chunks

    Example:
        text = "The quick brown fox jumps over the lazy dog. Pack my box with..."
        chunks = chunk_text(text, chunk_size=30, chunk_overlap=10)
        # Chunk 1: "The quick brown fox jumps over"
        # Chunk 2: "jumps over the lazy dog. Pack"  (10 char overlap)
        # Chunk 3: "dog. Pack my box with..."

    Educational Notes:
        The overlap ensures that if a query matches content near a boundary,
        it will be captured by at least one chunk. Without overlap:
        - Query: "jumps over the lazy"
        - Chunk 1: "...fox jumps"
        - Chunk 2: "over the lazy..."
        - Neither chunk contains the full query!

        With overlap, the content appears in both chunks, ensuring retrieval.
    """
    if not text or len(text) < min_chunk_size:
        return []

    chunks = []
    start = 0

    while start < len(text):
        # Calculate end position
        end = start + chunk_size

        # If not at the end, try to break at a sentence or word boundary
        if end < len(text):
            # =============================================================================
            # BOUNDARY DETECTION
            # =============================================================================
            # Look for natural break points (sentence end, newline, space) near the
            # target end position. This prevents splitting mid-word or mid-sentence.
            #
            # Priority:
            # 1. Sentence end (. ! ?) - Best for maintaining context
            # 2. Newline - Often indicates paragraph break
            # 3. Space - At least don't split words
            #
            # Search range: Last 20% of chunk
            # =============================================================================
            search_start = end - int(chunk_size * 0.2)

            # Look for sentence boundary
            for boundary in [". ", ".\n", "! ", "? ", "\n\n"]:
                boundary_pos = text.rfind(boundary, search_start, end)
                if boundary_pos != -1:
                    end = boundary_pos + len(boundary)
                    break
            else:
                # No sentence boundary found, try word boundary
                space_pos = text.rfind(" ", search_start, end)
                if space_pos != -1:
                    end = space_pos + 1

        # Extract chunk
        chunk = text[start:end].strip()

        # Only add non-empty chunks that meet minimum size
        if len(chunk) >= min_chunk_size:
            chunks.append(chunk)

        # Move start position, accounting for overlap
        # =============================================================================
        # OVERLAP CALCULATION
        # =============================================================================
        # The next chunk starts (chunk_size - overlap) characters after the current start.
        # This creates an overlapping window:
        #
        # Chunk 1: [0 -------- 1000]
        # Chunk 2:        [800 -------- 1800]  (200 char overlap)
        # Chunk 3:               [1600 -------- 2600]
        #
        # Overlap region is indexed by both chunks, ensuring no information loss.
        # =============================================================================
        start = start + chunk_size - chunk_overlap

    logger.info(f"Created {len(chunks)} chunks from {len(text)} characters")
    return chunks


def process_pdf_to_chunks(pdf_path: str) -> List[DocumentChunk]:
    """
    Extract text from PDF and split into chunks with metadata.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of DocumentChunk objects ready for embedding

    Educational Notes:
        This function combines extraction and chunking, maintaining metadata
        about the source (page number, file name) for each chunk.

        The chunk ID is generated from a hash of the content, making it
        idempotent - re-running with the same document produces the same IDs.
    """
    # Extract text from all pages
    pages = extract_text_from_pdf(pdf_path)

    # Get source file name for metadata
    source_file = os.path.basename(pdf_path)
    title = source_file.replace(".pdf", "").replace("_", " ").replace("-", " ")

    chunks = []
    chunk_index = 0

    for page_data in pages:
        page_number = page_data["page_number"]
        page_text = page_data["text"]

        # Chunk the page text
        page_chunks = chunk_text(page_text)

        for chunk_text_content in page_chunks:
            # =============================================================================
            # CHUNK ID GENERATION
            # =============================================================================
            # Generate a deterministic ID based on content hash.
            # Benefits:
            # 1. Idempotent: Same content = same ID
            # 2. Deduplication: Prevents duplicate chunks
            # 3. Updates: merge_or_upload works correctly
            #
            # Alternative strategies:
            # - UUID: Unique but not idempotent
            # - Sequential: Simple but breaks on re-indexing
            # - Source-based: "{file}_{page}_{chunk}" - readable but long
            # =============================================================================
            content_hash = hashlib.md5(chunk_text_content.encode()).hexdigest()[:12]
            chunk_id = f"{source_file.replace('.', '_')}_{page_number}_{content_hash}"

            doc_chunk = DocumentChunk(
                id=chunk_id,
                title=f"{title} - Page {page_number}",
                chunk=chunk_text_content,
                page_number=page_number,
                chunk_index=chunk_index,
                source_file=source_file
            )

            chunks.append(doc_chunk)
            chunk_index += 1

    logger.info(f"Created {len(chunks)} chunks from PDF")
    return chunks


# =============================================================================
# EMBEDDING GENERATION
# =============================================================================
#
# INTERVIEW TIP: Embedding Best Practices
# =======================================
#
# 1. BATCH PROCESSING:
#    - Azure OpenAI allows up to 2048 texts per batch
#    - Batch for efficiency, but handle rate limits
#    - Implement exponential backoff for 429 errors
#
# 2. RATE LIMITS:
#    - TPM (Tokens Per Minute): Usually 10,000 - 240,000
#    - RPM (Requests Per Minute): Usually 60 - 3,500
#    - Use batching to maximize efficiency within limits
#
# 3. ERROR HANDLING:
#    - 429 Too Many Requests: Retry with exponential backoff
#    - 400 Bad Request: Check input length (max 8191 tokens)
#    - 503 Service Unavailable: Temporary, retry after delay
#
# 4. VECTOR NORMALIZATION:
#    - text-embedding-3-* outputs normalized vectors
#    - ||vector|| = 1 (unit length)
#    - Cosine similarity = dot product for normalized vectors
# =============================================================================

def create_openai_client() -> AzureOpenAI:
    """
    Create an Azure OpenAI client for embedding generation.

    Returns:
        Configured AzureOpenAI client

    Educational Notes:
        The client can authenticate via:
        1. API Key: Simple but less secure
        2. Azure AD Token: Recommended for production
        3. Managed Identity: Best for Azure-hosted apps
    """
    # =============================================================================
    # AUTHENTICATION OPTIONS
    # =============================================================================
    # 1. API Key (used here for simplicity):
    #    client = AzureOpenAI(api_key="...", azure_endpoint="...")
    #
    # 2. Azure AD Token (recommended for production):
    #    from azure.identity import DefaultAzureCredential
    #    credential = DefaultAzureCredential()
    #    token = credential.get_token("https://cognitiveservices.azure.com/.default")
    #    client = AzureOpenAI(azure_ad_token=token.token, azure_endpoint="...")
    #
    # 3. Managed Identity (for Azure-hosted apps):
    #    Automatically uses the VM/App Service's identity
    # =============================================================================

    client = AzureOpenAI(
        api_key=AZURE_API_KEY,
        api_version="2024-02-01",
        azure_endpoint=AZURE_OPENAI_ENDPOINT
    )

    return client


async def generate_embeddings(
    chunks: List[DocumentChunk],
    batch_size: int = 100,
    max_retries: int = 3
) -> List[DocumentChunk]:
    """
    Generate embeddings for document chunks using Azure OpenAI.

    Args:
        chunks: List of DocumentChunk objects
        batch_size: Number of chunks to embed per API call
        max_retries: Maximum retry attempts for failed batches

    Returns:
        List of DocumentChunk objects with chunk_vector populated

    Educational Notes:
        This function implements:
        1. Batch processing for efficiency
        2. Exponential backoff for rate limit handling
        3. Progress tracking for large documents
    """
    logger.info(f"Generating embeddings for {len(chunks)} chunks...")

    client = create_openai_client()
    processed_chunks = []

    # Process in batches
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        batch_texts = [chunk.chunk for chunk in batch]

        # =============================================================================
        # EXPONENTIAL BACKOFF
        # =============================================================================
        # When we hit rate limits (429 errors), we wait and retry.
        # Wait time doubles with each retry: 1s, 2s, 4s, 8s...
        #
        # Why exponential?
        # - Linear backoff (1s, 2s, 3s) may not be enough for sustained load
        # - Exponential quickly backs off, allowing the system to recover
        # - Maximum retries prevent infinite loops
        # =============================================================================
        retry_count = 0
        wait_time = 1

        while retry_count < max_retries:
            try:
                # =============================================================================
                # EMBEDDING API CALL
                # =============================================================================
                # The embeddings.create() method accepts:
                # - input: Single text or list of texts (up to 2048)
                # - model: Deployment name in Azure (not model name)
                #
                # Response structure:
                # {
                #   "data": [
                #     {"embedding": [0.1, 0.2, ...], "index": 0},
                #     {"embedding": [0.3, 0.4, ...], "index": 1},
                #     ...
                #   ],
                #   "usage": {"prompt_tokens": 150, "total_tokens": 150}
                # }
                # =============================================================================
                response = client.embeddings.create(
                    input=batch_texts,
                    model=EMBEDDING_DEPLOYMENT
                )

                # Extract embeddings and assign to chunks
                for j, embedding_data in enumerate(response.data):
                    batch[j].chunk_vector = embedding_data.embedding

                processed_chunks.extend(batch)

                # Progress logging
                logger.info(f"Embedded batch {i // batch_size + 1}/{(len(chunks) - 1) // batch_size + 1}")
                break

            except Exception as e:
                error_str = str(e)

                if "429" in error_str or "rate limit" in error_str.lower():
                    # =============================================================================
                    # RATE LIMIT HANDLING
                    # =============================================================================
                    # Azure OpenAI returns 429 when:
                    # - TPM (Tokens Per Minute) exceeded
                    # - RPM (Requests Per Minute) exceeded
                    #
                    # The response often includes Retry-After header with recommended wait time.
                    # We use exponential backoff as a fallback.
                    # =============================================================================
                    retry_count += 1
                    logger.warning(f"Rate limited. Waiting {wait_time}s before retry {retry_count}/{max_retries}")
                    time.sleep(wait_time)
                    wait_time *= 2  # Exponential increase
                else:
                    logger.error(f"Embedding error: {e}")
                    raise

        if retry_count == max_retries:
            raise Exception(f"Max retries exceeded for batch starting at {i}")

    # Validate all chunks have embeddings
    for chunk in processed_chunks:
        if chunk.chunk_vector is None:
            raise ValueError(f"Chunk {chunk.id} missing embedding")

        # Verify dimensions
        if len(chunk.chunk_vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Chunk {chunk.id} has wrong dimensions: "
                f"{len(chunk.chunk_vector)} != {EMBEDDING_DIMENSIONS}"
            )

    logger.info(f"Generated embeddings for {len(processed_chunks)} chunks")
    return processed_chunks


# =============================================================================
# INDEX UPLOAD
# =============================================================================
#
# INTERVIEW TIP: Document Upload Strategies
# =========================================
#
# 1. UPLOAD ACTIONS:
#    - upload: Add new documents (fails if exists)
#    - merge: Update existing documents (fails if not exists)
#    - merge_or_upload: Upsert (recommended for idempotency)
#    - delete: Remove documents
#
# 2. BATCH LIMITS:
#    - Max 1000 documents per batch
#    - Max 16 MB per batch
#    - For large documents, may need smaller batches
#
# 3. CONSISTENCY:
#    - Writes are eventually consistent
#    - Documents searchable within seconds (usually <1s)
#    - Use refresh=True for immediate consistency (slower)
#
# 4. ERROR HANDLING:
#    - Partial failures: Some docs in batch may fail
#    - Check results for individual document status
#    - Implement retry logic for failed documents
# =============================================================================

async def upload_to_index(
    chunks: List[DocumentChunk],
    batch_size: int = 100
) -> int:
    """
    Upload document chunks to Azure AI Search index.

    Args:
        chunks: List of DocumentChunk objects with embeddings
        batch_size: Number of documents per upload batch

    Returns:
        Number of successfully uploaded documents

    Educational Notes:
        This function uses merge_or_upload for idempotency:
        - If document exists: Update it
        - If document doesn't exist: Create it

        This allows re-running the indexing process without duplicates.
    """
    logger.info(f"Uploading {len(chunks)} chunks to index '{INDEX_NAME}'...")

    # Use API key authentication for search operations (more reliable for newly created services)
    if AZURE_SEARCH_API_KEY:
        credential = AzureKeyCredential(AZURE_SEARCH_API_KEY)
        logger.info("Using API key authentication for search upload")
    else:
        try:
            credential = DefaultAzureCredential()
        except Exception:
            credential = AzureCliCredential()

    search_client = SearchClient(
        endpoint=SEARCH_ENDPOINT,
        index_name=INDEX_NAME,
        credential=credential
    )

    uploaded_count = 0

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        # Convert DocumentChunk objects to dictionaries for upload
        documents = []
        for chunk in batch:
            doc = {
                "id": chunk.id,
                "title": chunk.title,
                "chunk": chunk.chunk,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "source_file": chunk.source_file,
                "chunk_vector": chunk.chunk_vector
            }
            documents.append(doc)

        try:
            # =============================================================================
            # UPLOAD DOCUMENTS
            # =============================================================================
            # merge_or_upload_documents() returns IndexDocumentsResult with:
            # - results: List of IndexingResult for each document
            #   - key: Document ID
            #   - succeeded: True if upload succeeded
            #   - error_message: Error details if failed
            #   - status_code: HTTP status (200, 201, 409, etc.)
            #
            # We check each result to handle partial failures.
            # =============================================================================
            result = search_client.merge_or_upload_documents(documents)

            # Check results for any failures
            succeeded = sum(1 for r in result if r.succeeded)
            failed = sum(1 for r in result if not r.succeeded)

            if failed > 0:
                for r in result:
                    if not r.succeeded:
                        logger.warning(f"Failed to upload {r.key}: {r.error_message}")

            uploaded_count += succeeded
            logger.info(f"Batch {i // batch_size + 1}: {succeeded} succeeded, {failed} failed")

        except Exception as e:
            logger.error(f"Batch upload error: {e}")
            raise

    logger.info(f"Successfully uploaded {uploaded_count} documents")
    return uploaded_count


# =============================================================================
# MAIN PIPELINE
# =============================================================================

async def index_pdf(pdf_path: str) -> bool:
    """
    Complete pipeline to index a PDF document.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        True if indexing completed successfully

    Pipeline:
        1. Extract text from PDF (page by page)
        2. Chunk text with overlap
        3. Generate embeddings for each chunk
        4. Upload to Azure AI Search index
    """
    logger.info("=" * 60)
    logger.info("Starting PDF indexing pipeline")
    logger.info("=" * 60)

    print_config()

    # Step 1: Extract and chunk PDF
    logger.info("\n[Step 1/3] Extracting and chunking PDF...")
    chunks = process_pdf_to_chunks(pdf_path)
    logger.info(f"Created {len(chunks)} chunks")

    # Step 2: Generate embeddings
    logger.info("\n[Step 2/3] Generating embeddings...")
    chunks_with_embeddings = await generate_embeddings(chunks)
    logger.info(f"Generated embeddings for {len(chunks_with_embeddings)} chunks")

    # Step 3: Upload to index
    logger.info("\n[Step 3/3] Uploading to Azure AI Search...")
    uploaded = await upload_to_index(chunks_with_embeddings)

    logger.info("\n" + "=" * 60)
    logger.info("Indexing complete!")
    logger.info(f"Total chunks indexed: {uploaded}")
    logger.info(f"Index: {INDEX_NAME}")
    logger.info("=" * 60)
    logger.info("\nNext step: Run 'python -m l300.interactive_qa' to start Q&A")

    return True


def main():
    """Main entry point for CLI."""
    pdf_path = PDF_SOURCE_PATH

    # Allow command-line override
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]

    logger.info(f"PDF source: {pdf_path}")

    try:
        success = asyncio.run(index_pdf(pdf_path))
        sys.exit(0 if success else 1)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Indexing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
