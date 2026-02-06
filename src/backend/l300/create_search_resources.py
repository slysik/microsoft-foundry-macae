"""
Azure AI Search Resource Creation Module

This module creates Azure AI Search service and vector index with HNSW algorithm
and semantic ranking configuration.

=============================================================================
INTERVIEW TIP: Azure AI Search Service Lifecycle
=============================================================================
1. CREATE SERVICE: Provision Azure AI Search (takes 1-5 minutes)
2. CREATE INDEX: Define schema with fields, vector config, semantic config
3. UPLOAD DOCUMENTS: Push documents to index
4. QUERY: Search using various query types
5. MANAGE: Update index, scale replicas/partitions

Key SDK Classes:
- SearchManagementClient: Create/manage search services (azure-mgmt-search)
- SearchIndexClient: Create/manage indexes (azure-search-documents)
- SearchClient: Query and upload documents (azure-search-documents)
=============================================================================

Usage:
    python -m l300.create_search_resources

    Or programmatically:
    from l300.create_search_resources import create_all_resources
    await create_all_resources()
"""

import asyncio
import logging
import os
import sys
from typing import Optional

# Azure SDK imports
from azure.identity import DefaultAzureCredential, AzureCliCredential
from azure.mgmt.search import SearchManagementClient
from azure.mgmt.search.models import (
    SearchService,
    Sku,
    HostingMode,
)
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    # Index and fields
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    # Vector search configuration
    VectorSearch,
    HnswAlgorithmConfiguration,
    HnswParameters,
    VectorSearchProfile,
    VectorSearchAlgorithmMetric,
    # Vectorizer for integrated embeddings
    AzureOpenAIVectorizer,
    AzureOpenAIVectorizerParameters,
    # Semantic configuration
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    # Suggester for autocomplete
    SearchSuggester,
)
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from azure.core.credentials import AzureKeyCredential

# Local imports
try:
    from l300.config import (
        SUBSCRIPTION_ID,
        RESOURCE_GROUP,
        SEARCH_SERVICE_NAME,
        SEARCH_ENDPOINT,
        SEARCH_SKU,
        INDEX_NAME,
        EMBEDDING_DIMENSIONS,
        EMBEDDING_MODEL,
        EMBEDDING_DEPLOYMENT,
        AZURE_OPENAI_ENDPOINT,
        AZURE_SEARCH_API_KEY,
        HNSW_CONFIG,
        SEMANTIC_CONFIG,
        print_config,
    )
except ModuleNotFoundError:
    from config import (
        SUBSCRIPTION_ID,
        RESOURCE_GROUP,
        SEARCH_SERVICE_NAME,
        SEARCH_ENDPOINT,
        SEARCH_SKU,
        INDEX_NAME,
        EMBEDDING_DIMENSIONS,
        EMBEDDING_MODEL,
        EMBEDDING_DEPLOYMENT,
        AZURE_OPENAI_ENDPOINT,
        AZURE_SEARCH_API_KEY,
        HNSW_CONFIG,
        SEMANTIC_CONFIG,
        print_config,
    )

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# SEARCH SERVICE CREATION
# =============================================================================
#
# INTERVIEW TIP: Search Service Provisioning
# ==========================================
# Creating a search service involves:
# 1. Selecting SKU (tier) based on requirements
# 2. Choosing region (same as AI project for latency)
# 3. Configuring replicas and partitions
#
# SKU Selection Guide:
# - Free: Learning/POC (50MB, 3 indexes, no SLA)
# - Basic: Small production (2GB, 15 indexes, 99.9% SLA)
# - Standard S1: Medium (25GB, 50 indexes, semantic ranking)
# - Standard S2/S3: Large (100-200GB, high throughput)
# - Storage Optimized L1/L2: Analytics (up to 2TB)
#
# Provisioning typically takes 1-5 minutes.
# =============================================================================

async def create_search_service(
    subscription_id: str,
    resource_group: str,
    service_name: str,
    location: str = "eastus",
    sku: str = "basic"
) -> Optional[str]:
    """
    Create an Azure AI Search service.

    Args:
        subscription_id: Azure subscription ID
        resource_group: Resource group name
        service_name: Name for the search service
        location: Azure region (default: eastus)
        sku: Service tier (free, basic, standard, standard2, standard3)

    Returns:
        Search service endpoint URL or None if creation fails

    Example:
        endpoint = await create_search_service(
            subscription_id="xxx-xxx-xxx",
            resource_group="my-rg",
            service_name="my-search",
            sku="basic"
        )
    """
    logger.info(f"Creating search service '{service_name}' in {resource_group}...")

    # =============================================================================
    # CREDENTIAL SETUP
    # =============================================================================
    # DefaultAzureCredential tries multiple auth methods in order:
    # 1. Environment variables (AZURE_CLIENT_ID, AZURE_TENANT_ID, AZURE_CLIENT_SECRET)
    # 2. Managed Identity (when running in Azure)
    # 3. Azure CLI credentials (az login)
    # 4. Azure PowerShell credentials
    # 5. Interactive browser login (last resort)
    #
    # For local development, Azure CLI is typically used:
    #   az login
    #   az account set --subscription <subscription_id>
    # =============================================================================
    try:
        credential = DefaultAzureCredential()
    except Exception:
        logger.warning("DefaultAzureCredential failed, falling back to AzureCliCredential")
        credential = AzureCliCredential()

    # =============================================================================
    # SEARCH MANAGEMENT CLIENT
    # =============================================================================
    # This client manages the search SERVICE itself (not indexes or documents).
    # Operations: Create/delete service, get keys, scale replicas/partitions
    # =============================================================================
    mgmt_client = SearchManagementClient(credential, subscription_id)

    # =============================================================================
    # SERVICE DEFINITION
    # =============================================================================
    # SearchService model defines the service configuration:
    # - sku: Pricing tier and capabilities
    # - replica_count: Number of copies for high availability (default: 1)
    # - partition_count: Horizontal scaling for storage (default: 1)
    # - hosting_mode: 'default' for most cases, 'highDensity' for multi-tenant
    #
    # Search Units (SU) = replicas × partitions
    # - Basic: max 3 replicas, 1 partition (max 3 SU)
    # - Standard: max 12 replicas, 12 partitions (max 36 SU)
    # =============================================================================
    search_service = SearchService(
        location=location,
        sku=Sku(name=sku),
        replica_count=1,
        partition_count=1,
        hosting_mode=HostingMode.DEFAULT,
        tags={
            "project": "l300",
            "purpose": "interview-preparation"
        }
    )

    try:
        # Begin async create operation (returns LRO poller)
        # =============================================================================
        # LONG-RUNNING OPERATION (LRO)
        # =============================================================================
        # Search service creation is async and takes 1-5 minutes.
        # The SDK returns a "poller" that tracks the operation status.
        # We can either:
        # 1. Wait synchronously: poller.result() (blocks until complete)
        # 2. Poll periodically: poller.status(), poller.done()
        # 3. Provide callback: For notification when complete
        # =============================================================================
        poller = mgmt_client.services.begin_create_or_update(
            resource_group_name=resource_group,
            search_service_name=service_name,
            service=search_service
        )

        logger.info("Search service creation initiated. Waiting for completion...")
        logger.info("(This typically takes 1-5 minutes)")

        # Wait for completion
        result = poller.result()

        endpoint = f"https://{service_name}.search.windows.net"
        logger.info(f"Search service created successfully!")
        logger.info(f"Endpoint: {endpoint}")
        logger.info(f"Status: {result.status}")

        return endpoint

    except ResourceExistsError:
        logger.info(f"Search service '{service_name}' already exists")
        return f"https://{service_name}.search.windows.net"

    except Exception as e:
        logger.error(f"Failed to create search service: {e}")
        return None


# =============================================================================
# VECTOR INDEX CREATION
# =============================================================================
#
# INTERVIEW TIP: Index Schema Design
# ===================================
# A well-designed index schema considers:
# 1. What fields to store (id, content, metadata)
# 2. Which fields to search (searchable)
# 3. Which fields to filter on (filterable, facetable)
# 4. Vector field configuration (dimensions, algorithm)
# 5. Semantic ranking fields (title, content, keywords)
#
# Field Type Selection:
# - SearchFieldDataType.String: Text (most common)
# - SearchFieldDataType.Int32/Int64: Numbers
# - SearchFieldDataType.Boolean: True/false
# - SearchFieldDataType.DateTimeOffset: Timestamps
# - Collection(Single): Vector embeddings
# =============================================================================

async def create_vector_index(
    search_endpoint: str,
    index_name: str,
    embedding_dimensions: int = 3072,
    openai_endpoint: str = None,
    embedding_deployment: str = None
) -> bool:
    """
    Create a vector search index with HNSW algorithm and semantic configuration.

    Args:
        search_endpoint: Azure AI Search endpoint URL
        index_name: Name for the index
        embedding_dimensions: Dimension of embedding vectors (3072 for text-embedding-3-large)
        openai_endpoint: Azure OpenAI endpoint for integrated vectorizer
        embedding_deployment: Embedding model deployment name

    Returns:
        True if index created successfully, False otherwise

    Educational Notes:
        This function demonstrates:
        1. HNSW algorithm configuration
        2. Vector search profile setup
        3. Integrated vectorizer (Azure OpenAI)
        4. Semantic search configuration
        5. Suggester for autocomplete
    """
    logger.info(f"Creating vector index '{index_name}'...")

    # Use API key authentication for search index operations
    # This is more reliable than RBAC for newly created services
    if AZURE_SEARCH_API_KEY:
        credential = AzureKeyCredential(AZURE_SEARCH_API_KEY)
        logger.info("Using API key authentication for search index")
    else:
        try:
            credential = DefaultAzureCredential()
        except Exception:
            credential = AzureCliCredential()

    index_client = SearchIndexClient(endpoint=search_endpoint, credential=credential)

    # =============================================================================
    # FIELD DEFINITIONS
    # =============================================================================
    # Each field has specific purposes:
    #
    # id (key=True): Unique document identifier
    #   - Must be a string
    #   - Used for updates (merge_or_upload) and deletes
    #
    # title: Document title
    #   - searchable: Included in full-text search
    #   - filterable: Can use in $filter (title eq 'xyz')
    #   - Semantic title_field: High weight in re-ranking
    #
    # chunk: Text content (chunked from source)
    #   - searchable: Main content for BM25 matching
    #   - Semantic content_field: Used for semantic understanding
    #
    # page_number: Source page reference
    #   - filterable: Filter by page (page_number ge 5)
    #   - facetable: Get page distribution
    #
    # chunk_vector: Embedding vector
    #   - Collection(Single): Array of floats
    #   - vector_search_dimensions: Must match embedding model
    #   - vector_search_profile_name: Links to HNSW config
    # =============================================================================

    fields = [
        # Primary key field
        SimpleField(
            name="id",
            type=SearchFieldDataType.String,
            key=True,
            filterable=True,
            sortable=True
        ),

        # Document title (for semantic ranking and display)
        SearchableField(
            name="title",
            type=SearchFieldDataType.String,
            searchable=True,
            filterable=True,
            retrievable=True
        ),

        # Chunk content (main searchable text)
        SearchableField(
            name="chunk",
            type=SearchFieldDataType.String,
            searchable=True,
            retrievable=True
        ),

        # Page number for reference
        SimpleField(
            name="page_number",
            type=SearchFieldDataType.Int32,
            filterable=True,
            facetable=True,
            sortable=True
        ),

        # Chunk index within document
        SimpleField(
            name="chunk_index",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True
        ),

        # Source file name
        SearchableField(
            name="source_file",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True
        ),

        # =============================================================================
        # VECTOR FIELD CONFIGURATION
        # =============================================================================
        # The vector field stores embeddings for similarity search.
        #
        # Key properties:
        # - type: Collection(SearchFieldDataType.Single) = array of float32
        # - vector_search_dimensions: MUST match embedding model output
        #   - text-embedding-3-large: 3072
        #   - text-embedding-3-small: 1536
        #   - text-embedding-ada-002: 1536
        # - vector_search_profile_name: Links to algorithm config (HNSW)
        # - searchable: Must be True for vector search
        # - retrievable: Usually False (vectors are large, not useful to return)
        # =============================================================================
        SearchField(
            name="chunk_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            retrievable=False,
            vector_search_dimensions=embedding_dimensions,
            vector_search_profile_name="l300-vector-profile"
        ),
    ]

    # =============================================================================
    # HNSW ALGORITHM CONFIGURATION
    # =============================================================================
    # HnswAlgorithmConfiguration defines the graph-based ANN algorithm.
    #
    # Parameters (see config.py for detailed explanations):
    # - m: Max connections per node (default: 4, recommended: 4-48)
    # - ef_construction: Build-time quality (default: 400)
    # - ef_search: Query-time quality (default: 500)
    # - metric: Distance function (cosine, dotProduct, euclidean)
    #
    # Azure AI Search also supports:
    # - ExhaustiveKnnAlgorithmConfiguration: Brute-force (exact but slow)
    # - Useful for small indexes (<10K docs) or validation
    # =============================================================================

    hnsw_config = HnswAlgorithmConfiguration(
        name="l300-hnsw-config",
        parameters=HnswParameters(
            m=HNSW_CONFIG.m,
            ef_construction=HNSW_CONFIG.ef_construction,
            ef_search=HNSW_CONFIG.ef_search,
            metric=VectorSearchAlgorithmMetric.COSINE  # Best for text embeddings
        )
    )

    # =============================================================================
    # VECTOR SEARCH PROFILE
    # =============================================================================
    # A profile links:
    # 1. An algorithm configuration (HNSW or exhaustive KNN)
    # 2. An optional vectorizer (for query-time embedding generation)
    #
    # Vectorizer Integration:
    # - Without vectorizer: Client must send pre-computed vectors
    # - With vectorizer: Send text, Azure generates embeddings automatically
    #
    # Benefits of integrated vectorizer:
    # - Simpler client code (no embedding API calls)
    # - Consistent embedding model between index and query
    # - Reduced latency (one less network hop)
    # =============================================================================

    vectorizer = None
    if openai_endpoint and embedding_deployment:
        # =============================================================================
        # AZURE OPENAI VECTORIZER
        # =============================================================================
        # Configures automatic embedding generation using Azure OpenAI.
        #
        # Requirements:
        # - Azure OpenAI resource in same region (or with low latency)
        # - Deployed embedding model (text-embedding-3-large)
        # - Either API key or managed identity authentication
        #
        # When configured, you can search with text:
        #   search_client.search(
        #       search_text="machine learning",
        #       vector_queries=[VectorizableTextQuery(text="machine learning")]
        #   )
        # Instead of pre-computing vectors.
        # =============================================================================
        vectorizer = AzureOpenAIVectorizer(
            vectorizer_name="l300-openai-vectorizer",
            parameters=AzureOpenAIVectorizerParameters(
                resource_url=openai_endpoint,
                deployment_name=embedding_deployment,
                model_name=EMBEDDING_MODEL
            )
        )

    vector_search = VectorSearch(
        algorithms=[hnsw_config],
        profiles=[
            VectorSearchProfile(
                name="l300-vector-profile",
                algorithm_configuration_name="l300-hnsw-config",
                vectorizer_name="l300-openai-vectorizer" if vectorizer else None
            )
        ],
        vectorizers=[vectorizer] if vectorizer else None
    )

    # =============================================================================
    # SEMANTIC SEARCH CONFIGURATION
    # =============================================================================
    # Semantic ranking uses Microsoft's language understanding models to
    # improve search relevance beyond keyword matching.
    #
    # Components:
    # 1. SemanticConfiguration: Defines which fields to analyze
    # 2. prioritized_fields: Fields in order of importance
    #    - title_field: Document title (highest weight)
    #    - content_fields: Main content for analysis
    #    - keywords_fields: Important terms (optional)
    #
    # How it works:
    # 1. Initial query (BM25/vector) retrieves top-50 candidates
    # 2. Semantic model analyzes each candidate's relevance
    # 3. Results re-ranked by semantic relevance score (0-4)
    #
    # Query usage:
    #   search_client.search(
    #       search_text="how to handle errors",
    #       query_type="semantic",
    #       semantic_configuration_name="l300-semantic-config"
    #   )
    # =============================================================================

    semantic_config = SemanticConfiguration(
        name=SEMANTIC_CONFIG.config_name,
        prioritized_fields=SemanticPrioritizedFields(
            title_field=SemanticField(field_name="title"),
            content_fields=[
                SemanticField(field_name="chunk")
            ]
        )
    )

    semantic_search = SemanticSearch(
        configurations=[semantic_config]
    )

    # =============================================================================
    # SUGGESTER CONFIGURATION (AUTOCOMPLETE)
    # =============================================================================
    # Suggesters enable as-you-type suggestions for search queries.
    #
    # How it works:
    # 1. During indexing, prefix sequences are generated for source fields
    # 2. "machine learning" → ["m", "ma", "mac", "mach", ..., "machine learning"]
    # 3. User types "mach" → matches all documents with "mach*" prefix
    #
    # Search modes:
    # - analyzingInfixMatching: Matches within words ("learn" → "machine learning")
    # - twoWayAnalyzingInfixMatching: Also matches from end
    #
    # Usage:
    #   search_client.autocomplete(
    #       search_text="mach",
    #       suggester_name="l300-suggester"
    #   )
    # =============================================================================

    suggester = SearchSuggester(
        name="l300-suggester",
        source_fields=["title", "chunk"]
    )

    # =============================================================================
    # CREATE THE INDEX
    # =============================================================================
    index = SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=semantic_search,
        suggesters=[suggester]
    )

    try:
        result = index_client.create_or_update_index(index)
        logger.info(f"Index '{result.name}' created successfully!")
        logger.info(f"Fields: {len(result.fields)}")
        logger.info(f"Vector search profile: l300-vector-profile")
        logger.info(f"Semantic config: {SEMANTIC_CONFIG.config_name}")
        logger.info(f"Suggester: l300-suggester")
        return True

    except Exception as e:
        logger.error(f"Failed to create index: {e}")
        return False


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

async def create_all_resources() -> bool:
    """
    Create all Azure AI Search resources (service and index).

    Returns:
        True if all resources created successfully, False otherwise
    """
    print_config()

    # Step 1: Create search service (if subscription ID provided)
    search_endpoint = SEARCH_ENDPOINT

    if SUBSCRIPTION_ID:
        endpoint = await create_search_service(
            subscription_id=SUBSCRIPTION_ID,
            resource_group=RESOURCE_GROUP,
            service_name=SEARCH_SERVICE_NAME,
            sku=SEARCH_SKU
        )
        if endpoint:
            search_endpoint = endpoint
        else:
            logger.warning("Search service creation failed. Using configured endpoint.")
    else:
        logger.info("No subscription ID provided. Assuming search service exists.")
        logger.info(f"Using endpoint: {search_endpoint}")

    # Step 2: Create vector index
    success = await create_vector_index(
        search_endpoint=search_endpoint,
        index_name=INDEX_NAME,
        embedding_dimensions=EMBEDDING_DIMENSIONS,
        openai_endpoint=AZURE_OPENAI_ENDPOINT,
        embedding_deployment=EMBEDDING_DEPLOYMENT
    )

    if success:
        logger.info("=" * 60)
        logger.info("All resources created successfully!")
        logger.info(f"Search Endpoint: {search_endpoint}")
        logger.info(f"Index Name: {INDEX_NAME}")
        logger.info("=" * 60)
        logger.info("Next step: Run 'python -m l300.index_document' to index the PDF")
        return True
    else:
        logger.error("Resource creation failed. Check logs above for details.")
        return False


def main():
    """Main entry point for CLI."""
    try:
        success = asyncio.run(create_all_resources())
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
