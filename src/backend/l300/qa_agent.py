"""
Q&A Agent Module

This module implements an Azure AI Foundry agent with Azure AI Search integration
for RAG-based question answering.

=============================================================================
INTERVIEW TIP: Azure AI Foundry Agents Architecture
=============================================================================
Azure AI Foundry agents are the evolution of OpenAI's Assistants API, with
native Azure integrations:

AGENT COMPONENTS:
1. Model: The LLM that generates responses (gpt-4o-mini, gpt-4o, etc.)
2. Instructions: System prompt defining agent behavior
3. Tools: Capabilities (azure_ai_search, code_interpreter, functions)
4. Tool Resources: Configuration for tools (index names, connections)

CONVERSATION FLOW:
1. Create Agent: Define model, instructions, tools
2. Create Thread: Conversation container with message history
3. Add Message: User input added to thread
4. Create Run: Agent processes thread and generates response
5. Stream Response: Get response incrementally (better UX)
6. Cleanup: Delete agent when done

RAG WITH AZURE AI SEARCH:
- Agent automatically queries the search index
- Retrieved chunks are injected into context
- LLM generates grounded response with citations
- No client-side retrieval code needed!

SDK ARCHITECTURE NOTE:
- azure-ai-projects: For managing connections (Azure AI Search, OpenAI, etc.)
- azure-ai-agents: For creating and running AI agents
=============================================================================

Usage:
    from l300.qa_agent import L300QAAgent

    async with L300QAAgent() as agent:
        await agent.create_agent()
        async for chunk in agent.ask("What is HNSW?"):
            print(chunk, end="", flush=True)
"""

import asyncio
import logging
import json
from typing import AsyncGenerator, Optional

from azure.core.rest import HttpRequest

# =============================================================================
# AZURE SDK IMPORTS
# =============================================================================
# The Azure AI Foundry SDK has a unified client pattern:
#
# AIProjectClient: Main entry point for all Azure AI Foundry operations
#   - client.agents: Access agent operations (create, run, stream)
#   - client.connections: Access project connections
#
# The agents operations are backed by azure-ai-agents package but accessed
# via AIProjectClient.agents property for proper initialization.
#
# NOTE: Using client.agents instead of standalone AgentsClient may improve
# portal visibility of agents created via SDK.
# =============================================================================

# Azure AI Projects SDK - unified client
from azure.ai.projects.aio import AIProjectClient
from azure.ai.projects.models import ConnectionType

# Azure AI Agents models - for type hints and enums
from azure.ai.agents.models import (
    # Message and thread models
    MessageRole,
    AgentThreadCreationOptions,
    ThreadMessageOptions,
    # Run status for polling
    RunStatus,
    # Streaming event handler
    AsyncAgentEventHandler,
)

# Authentication
from azure.identity.aio import DefaultAzureCredential, AzureCliCredential

# Local config
try:
    from l300.config import (
        AZURE_PROJECT_ENDPOINT,
        AZURE_API_KEY,
        INDEX_NAME,
        SEARCH_ENDPOINT,
        AGENT_CONFIG,
        SEMANTIC_CONFIG,
        print_config,
    )
except ModuleNotFoundError:
    from config import (
        AZURE_PROJECT_ENDPOINT,
        AZURE_API_KEY,
        INDEX_NAME,
        SEARCH_ENDPOINT,
        AGENT_CONFIG,
        SEMANTIC_CONFIG,
        print_config,
    )

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# STREAMING EVENT HANDLER
# =============================================================================

class StreamingHandler(AsyncAgentEventHandler):
    """
    Custom event handler for streaming agent responses.

    INTERVIEW TIP: Streaming Event Handlers
    ========================================
    The AsyncAgentEventHandler provides callbacks for different events:
    - on_message_delta: Text chunks as they're generated
    - on_thread_message: Complete message when finished
    - on_thread_run: Run status updates
    - on_error: Error handling

    This pattern is similar to OpenAI's streaming API but with
    Azure-specific extensions for tool use and citations.
    """

    def __init__(self):
        super().__init__()
        self.response_chunks = []
        self.complete = asyncio.Event()

    async def on_message_delta(self, delta) -> None:
        """Called when a text chunk is generated."""
        if hasattr(delta, 'text') and delta.text:
            if hasattr(delta.text, 'value'):
                self.response_chunks.append(delta.text.value)

    async def on_thread_message(self, message) -> None:
        """Called when a complete message is available."""
        pass

    async def on_thread_run(self, run) -> None:
        """Called when run status changes."""
        if run.status in [RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED]:
            self.complete.set()

    async def on_error(self, data) -> None:
        """Called on errors."""
        logger.error(f"Stream error: {data}")
        self.complete.set()


# =============================================================================
# Q&A AGENT CLASS
# =============================================================================

class L300QAAgent:
    """
    Azure AI Foundry agent for RAG-based Q&A on indexed documents.

    This agent uses Azure AI Search as a tool to retrieve relevant content
    from the indexed PDF, then generates grounded responses.

    INTERVIEW TIP: Agent vs. Direct LLM Call
    =========================================
    Why use an agent instead of direct OpenAI API calls?

    1. BUILT-IN RAG:
       - Agent handles retrieval automatically
       - No need to write search queries or manage context

    2. CONVERSATION MEMORY:
       - Threads maintain conversation history
       - Follow-up questions work naturally

    3. TOOL ORCHESTRATION:
       - Agent decides when to use tools
       - Can combine multiple tools (search + code)

    4. GROUNDING:
       - Responses cite source documents
       - Reduces hallucination

    Attributes:
        project_client: Azure AI Projects client (unified access to agents, connections)
        agent_id: ID of created agent (for cleanup)
        credential: Azure credential for authentication
    """

    def __init__(
        self,
        project_endpoint: str = AZURE_PROJECT_ENDPOINT,
        index_name: str = INDEX_NAME,
        model: str = AGENT_CONFIG.model,
        query_type: str = SEMANTIC_CONFIG.default_query_type
    ):
        """
        Initialize the Q&A agent.

        Args:
            project_endpoint: Azure AI Foundry project endpoint
            index_name: Azure AI Search index name
            model: LLM deployment name
            query_type: Search query type (simple, semantic, vector)

        Educational Notes:
            The project endpoint connects to an Azure AI Foundry project which
            contains connections to Azure AI Search, Azure OpenAI, and other
            services. These connections are managed in the Azure portal.

            Using AIProjectClient.agents provides proper initialization that
            may improve portal visibility of created agents.
        """
        self.project_endpoint = project_endpoint
        self.index_name = index_name
        self.model = model
        self.query_type = query_type

        # Will be set after initialization
        self.project_client: Optional[AIProjectClient] = None
        self.credential: Optional[DefaultAzureCredential] = None
        self.agent_id: Optional[str] = None

    async def __aenter__(self):
        """Async context manager entry."""
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit with cleanup."""
        await self.close()

    async def initialize(self):
        """
        Initialize the AIProjectClient which provides unified access to agents and connections.

        Educational Notes:
            AIProjectClient provides a unified interface:
            - client.agents: Agent operations (create, run, stream)
            - client.connections: Project connections (Azure AI Search, OpenAI, etc.)

            This is the recommended pattern as of azure-ai-agents 1.0.0 (GA).
        """
        logger.info("Initializing Azure AI clients...")

        # =============================================================================
        # AUTHENTICATION
        # =============================================================================
        # DefaultAzureCredential is recommended for production as it supports:
        # 1. Environment variables (CI/CD pipelines)
        # 2. Managed Identity (Azure-hosted apps)
        # 3. Azure CLI (local development)
        # =============================================================================
        try:
            self.credential = DefaultAzureCredential()
        except Exception as e:
            logger.warning(f"DefaultAzureCredential failed: {e}")
            logger.info("Falling back to AzureCliCredential")
            self.credential = AzureCliCredential()

        # Initialize AIProjectClient - unified access to agents and connections
        self.project_client = AIProjectClient(
            endpoint=self.project_endpoint,
            credential=self.credential
        )

        logger.info("Azure AI client initialized")

    async def _resolve_search_connection(self) -> Optional[str]:
        """
        Find the Azure AI Search connection ID in the project.

        Returns:
            Connection ID string or None if not found

        Educational Notes:
            Azure AI Foundry projects have "connections" that link to external
            resources like Azure AI Search, Azure OpenAI, storage, etc.

            The connection ID is needed to configure the azure_ai_search tool.
            We iterate through project connections to find one of type AZURE_AI_SEARCH.

            Connection ID format:
            /subscriptions/{sub}/resourceGroups/{rg}/providers/Microsoft.MachineLearningServices/...
        """
        logger.info("Resolving Azure AI Search connection...")

        try:
            # List all connections in the project
            connections = self.project_client.connections.list()
            async for connection in connections:
                # =============================================================================
                # CONNECTION TYPES
                # =============================================================================
                # Azure AI Foundry supports various connection types:
                # - AZURE_AI_SEARCH: For RAG with search indexes
                # - AZURE_OPENAI: For direct OpenAI API calls
                # - AZURE_BLOB: For file storage
                # - SERVERLESS: For MaaS (Models as a Service)
                #
                # Each connection has:
                # - id: Full ARM resource ID
                # - name: Display name
                # - type: Connection type enum
                # =============================================================================
                if connection.type == ConnectionType.AZURE_AI_SEARCH:
                    logger.info(f"Found search connection: {connection.name}")
                    logger.info(f"Connection ID: {connection.id}")
                    return connection.id

            logger.warning("No Azure AI Search connection found in project")
            return None

        except Exception as e:
            logger.error(f"Error resolving connection: {e}")
            return None

    async def create_agent(self) -> str:
        """
        Create the Q&A agent with Azure AI Search tool.

        Returns:
            Agent ID string

        Raises:
            ValueError: If agent creation fails

        Educational Notes:
            This method demonstrates the Azure AI Foundry agent creation pattern:

            1. Get connection ID for Azure AI Search
            2. Configure the azure_ai_search tool
            3. Create agent with model, instructions, and tools
            4. Agent is now ready to receive questions

            The agent automatically:
            - Decides when to search the index
            - Formulates search queries from user questions
            - Incorporates retrieved content into responses
            - Cites sources in the response
        """
        logger.info("Creating Q&A agent...")

        # Resolve the search connection
        connection_id = await self._resolve_search_connection()

        # =============================================================================
        # AZURE AI SEARCH TOOL CONFIGURATION
        # =============================================================================
        # The azure_ai_search tool tells the agent how to use Azure AI Search:
        #
        # - index_connection_id: Link to the search service connection
        # - index_name: Which index to search
        # - query_type: How to search (simple, semantic, vector)
        #
        # Query Type Options:
        # - simple: BM25 keyword matching (fast, exact terms)
        # - semantic: BM25 + semantic re-ranking (natural language)
        # - vector: Embedding similarity only (conceptual search)
        #
        # SEMANTIC is recommended for Q&A as it understands user intent.
        # =============================================================================

        # =============================================================================
        # AGENT CREATION
        # =============================================================================
        # The agent is created with:
        #
        # model: LLM deployment name (e.g., "gpt-4o-mini")
        #        Must match a deployment in the connected Azure OpenAI resource
        #
        # name: Display name for the agent
        #
        # instructions: System prompt defining agent behavior
        #               This is crucial for response quality
        #
        # tools: List of tool definitions (dict-based format for compatibility)
        #        The agent will use these when appropriate
        #
        # tool_resources: Configuration for the tools
        #        Contains index connection, name, and query type
        #
        # temperature: Randomness in responses (0 = deterministic, 1 = creative)
        #              Lower values better for factual Q&A
        # =============================================================================

        try:
            # Use project_client.agents for unified access (GA pattern)
            agent = await self.project_client.agents.create_agent(
                model=self.model,
                name=AGENT_CONFIG.name,
                instructions=(
                    f"{AGENT_CONFIG.instructions} "
                    "Always use the Azure AI Search tool and configured index for knowledge retrieval."
                ),
                # Use dict-based tool definition (compatible across SDK versions)
                tools=[{"type": "azure_ai_search"}],
                tool_resources={
                    "azure_ai_search": {
                        "indexes": [
                            {
                                "index_connection_id": connection_id,
                                "index_name": self.index_name,
                                "query_type": self.query_type,
                            }
                        ]
                    }
                },
                temperature=0.3,  # Lower temperature for more factual responses
            )

            self.agent_id = agent.id
            logger.info(f"Agent created: {self.agent_id}")

            return self.agent_id

        except Exception as e:
            logger.error(f"Failed to create agent: {e}")
            raise ValueError(f"Agent creation failed: {e}")

    async def ask(
        self,
        question: str,
        stream: bool = True
    ) -> AsyncGenerator[str, None]:
        """
        Ask a question and stream the response.

        Args:
            question: The user's question
            stream: Whether to stream the response (default: True)

        Yields:
            Response text chunks (if streaming)

        Educational Notes:
            This method demonstrates the RAG query flow:

            1. Create thread with user message
            2. Run agent on the thread
            3. Agent automatically:
               - Analyzes the question
               - Decides to use azure_ai_search tool
               - Formulates search query
               - Retrieves relevant chunks
               - Generates grounded response
            4. Stream response chunks back to user

            The agent handles the entire RAG pipeline internally!
        """
        if not self.agent_id:
            raise ValueError("Agent not initialized. Call create_agent() first.")

        # =============================================================================
        # CREATE THREAD WITH MESSAGE
        # =============================================================================
        # The azure-ai-agents SDK combines thread creation and running in one call.
        # We pass the user's question via AgentThreadCreationOptions.
        #
        # This is more efficient than separate create_thread + create_message calls.
        # =============================================================================
        thread_options = AgentThreadCreationOptions(
            messages=[
                ThreadMessageOptions(
                    role=MessageRole.USER,
                    content=question
                )
            ]
        )

        logger.info(f"Processing question: {question[:50]}...")

        # =============================================================================
        # CREATE THREAD AND RUN
        # =============================================================================
        # create_thread_and_process_run combines:
        # 1. Create thread with messages
        # 2. Run the agent on the thread
        # 3. Poll for completion (handled internally)
        #
        # For streaming, we would use event handlers, but for simplicity
        # we use the non-streaming version and yield the complete response.
        # =============================================================================

        try:
            # Run the agent and wait for completion using unified client
            run = await self.project_client.agents.create_thread_and_process_run(
                agent_id=self.agent_id,
                thread=thread_options,
            )

            logger.info(f"Run completed with status: {run.status}")

            # =============================================================================
            # EXTRACT RESPONSE
            # =============================================================================
            # After the run completes, we need to get the assistant's response.
            # The azure-ai-agents SDK doesn't expose a direct method to list messages,
            # so we use send_request to make a raw HTTP call to the messages endpoint.
            #
            # The thread_id is available in the run object.
            # =============================================================================
            if run.status == RunStatus.COMPLETED:
                # Get thread messages using raw HTTP request
                thread_id = run.thread_id

                # Construct the messages URL
                # The base URL is derived from the agents client
                messages_url = f"/threads/{thread_id}/messages"

                # Create HTTP request
                # Use the same API version as the SDK (2025-05-15-preview)
                request = HttpRequest(
                    method="GET",
                    url=messages_url,
                    params={"api-version": "2025-05-15-preview"}
                )

                # Send request using the unified client
                response = await self.project_client.agents.send_request(request)

                if response.status_code == 200:
                    messages_data = json.loads(response.content)

                    # Find the assistant's response (most recent assistant message)
                    for message in messages_data.get("data", []):
                        if message.get("role") == "assistant":
                            # Extract text content from the message
                            for content_block in message.get("content", []):
                                if content_block.get("type") == "text":
                                    text_value = content_block.get("text", {}).get("value", "")
                                    if text_value:
                                        yield text_value
                                        return

                    yield "No assistant response found in thread."
                else:
                    logger.error(f"Failed to get messages: {response.status_code}")
                    logger.error(f"Response content: {response.content}")
                    yield f"Error retrieving response: HTTP {response.status_code}"
            else:
                yield f"Error: Run ended with status {run.status}"
                if hasattr(run, 'last_error') and run.last_error:
                    yield f"\nError details: {run.last_error}"

        except Exception as e:
            logger.error(f"Error during agent execution: {e}")
            yield f"Error: {e}"

    async def close(self):
        """
        Clean up agent resources.

        Educational Notes:
            It's important to delete agents when done because:
            1. Agents consume resources in Azure
            2. There may be limits on number of agents
            3. Prevents orphaned resources

            In production, use a global registry pattern to track and
            cleanup agents on application shutdown (see agent_registry.py
            in the main codebase).
        """
        logger.info("Cleaning up agent resources...")

        try:
            if self.agent_id and self.project_client:
                await self.project_client.agents.delete_agent(self.agent_id)
                logger.info(f"Agent {self.agent_id} deleted")
        except Exception as e:
            logger.warning(f"Error deleting agent: {e}")

        # Close clients
        try:
            if self.project_client:
                await self.project_client.close()
            if self.credential:
                await self.credential.close()
        except Exception as e:
            logger.warning(f"Error closing clients: {e}")


# =============================================================================
# SIMPLE QUERY INTERFACE
# =============================================================================

async def simple_query(question: str) -> str:
    """
    Simple interface for one-off questions.

    Args:
        question: The question to ask

    Returns:
        Complete response string

    Example:
        answer = await simple_query("What is HNSW?")
        print(answer)
    """
    async with L300QAAgent() as agent:
        await agent.create_agent()

        response_parts = []
        async for chunk in agent.ask(question):
            response_parts.append(chunk)

        return "".join(response_parts)


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

async def main():
    """Main function for testing the agent."""
    print_config()

    print("\n" + "=" * 60)
    print("L300 Q&A Agent Test")
    print("=" * 60)

    async with L300QAAgent() as agent:
        await agent.create_agent()

        test_question = "What are the key concepts I should understand about Azure AI Search?"

        print(f"\nQuestion: {test_question}")
        print("\nAnswer: ", end="")

        async for chunk in agent.ask(test_question):
            print(chunk, end="", flush=True)

        print("\n")


if __name__ == "__main__":
    asyncio.run(main())
