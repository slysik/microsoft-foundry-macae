# MACAE to Databricks Multi-Agent Architecture Comparison

> **Purpose**: Learning exercise for Ryder AI Engineer interview prep - understanding how to replicate Azure AI Foundry multi-agent patterns using Databricks Mosaic AI Agent Framework.

## Executive Summary

| Aspect | Azure AI Foundry (MACAE) | Databricks Mosaic AI |
|--------|--------------------------|----------------------|
| **Agent Framework** | `agent_framework` (Microsoft) | LangGraph + MLflow ResponsesAgent |
| **Orchestration** | MagenticBuilder | StateGraph / Multi-Agent Supervisor |
| **RAG Integration** | Azure AI Search | Databricks Vector Search |
| **Tool Protocol** | MCP (Model Context Protocol) | Unity Catalog Functions + MCP |
| **Code Execution** | HostedCodeInterpreterTool | Unity Catalog Code Interpreter |
| **Human-in-Loop** | HumanApprovalMagenticManager | LangGraph `interrupt()` function |
| **State Management** | InMemoryCheckpointStorage | InMemorySaver / Cosmos DB |
| **Deployment** | Azure Container Apps | Databricks Model Serving |

---

## 1. Agent Architecture Comparison

### Azure AI Foundry: FoundryAgentTemplate

```python
# MACAE Pattern (src/backend/v4/magentic_agents/foundry_agent.py)
from agent_framework import ChatAgent, ChatMessage, HostedCodeInterpreterTool, Role
from agent_framework_azure_ai import AzureAIAgentClient

class FoundryAgentTemplate(AzureAgentBase):
    def __init__(self, agent_name, agent_description, agent_instructions,
                 model_deployment_name, mcp_config, search_config, ...):
        # Initialize with Azure AI Project client
        self.project_client = config.get_ai_project_client()

    async def _after_open(self):
        # Create ChatAgent with tools
        self._agent = ChatAgent(
            id=agent_id,
            chat_client=chat_client,
            instructions=self.agent_instructions,
            tools=tools,
            tool_choice="auto",
            temperature=0.1,
        )

    async def invoke(self, prompt: str):
        messages = [ChatMessage(role=Role.USER, text=prompt)]
        async for update in self._agent.run_stream(messages):
            yield update
```

### Databricks Equivalent: LangGraph + ResponsesAgent

```python
# Databricks Pattern using LangGraph + MLflow
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_databricks import ChatDatabricks
from databricks_langchain import UCFunctionTool

class DatabricksAgentTemplate(ResponsesAgent):
    """Equivalent to FoundryAgentTemplate for Databricks"""

    def __init__(self, agent_name: str, instructions: str,
                 model_endpoint: str, tools: list = None):
        self.agent_name = agent_name
        self.instructions = instructions
        self.llm = ChatDatabricks(endpoint=model_endpoint, temperature=0.1)
        self.tools = tools or []
        self._build_graph()

    def _build_graph(self):
        """Build LangGraph StateGraph (equivalent to ChatAgent setup)"""
        from typing import Annotated, TypedDict
        from langgraph.graph.message import add_messages

        class AgentState(TypedDict):
            messages: Annotated[list, add_messages]

        # Bind tools to LLM
        llm_with_tools = self.llm.bind_tools(self.tools) if self.tools else self.llm

        def agent_node(state: AgentState):
            # Prepend system instructions
            system_msg = {"role": "system", "content": self.instructions}
            messages = [system_msg] + state["messages"]
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}

        # Build graph
        builder = StateGraph(AgentState)
        builder.add_node("agent", agent_node)

        if self.tools:
            tool_node = ToolNode(tools=self.tools)
            builder.add_node("tools", tool_node)
            builder.add_conditional_edges(
                "agent",
                self._should_continue,
                {"tools": "tools", "end": END}
            )
            builder.add_edge("tools", "agent")
        else:
            builder.add_edge("agent", END)

        builder.add_edge(START, "agent")
        self.graph = builder.compile()

    def _should_continue(self, state):
        last_msg = state["messages"][-1]
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            return "tools"
        return "end"

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """MLflow ResponsesAgent interface"""
        messages = [{"role": m.role, "content": m.content} for m in request.input]
        result = self.graph.invoke({"messages": messages})
        # Format response
        return ResponsesAgentResponse(output=[...])
```

---

## 2. RAG Integration Comparison

### Azure AI Foundry: Azure AI Search

```python
# MACAE Pattern (foundry_agent.py:180-213)
async def _create_azure_search_enabled_client(self):
    # Create agent with Azure AI Search tool
    azure_agent = await self.client.create_agent(
        model=self.model_deployment_name,
        name=self.agent_name,
        instructions=self.agent_instructions,
        tools=[{"type": "azure_ai_search"}],
        tool_resources={
            "azure_ai_search": {
                "indexes": [{
                    "index_connection_id": resolved_connection_id,
                    "index_name": index_name,
                    "query_type": query_type,  # "simple" | "semantic" | "hybrid"
                }]
            }
        },
    )
```

### Databricks Equivalent: Vector Search + Retriever Tool

```python
# Databricks Pattern using Vector Search
from databricks.vector_search.client import VectorSearchClient
from langchain_databricks import DatabricksVectorSearch
from langchain.tools.retriever import create_retriever_tool

def create_rag_tool(index_name: str, endpoint_name: str):
    """Create RAG retriever tool using Databricks Vector Search"""

    # Initialize Vector Search client
    vsc = VectorSearchClient()

    # Create retriever
    retriever = DatabricksVectorSearch(
        index_name=index_name,  # e.g., "catalog.schema.contract_docs_index"
        endpoint=endpoint_name,
        text_column="content",
        columns=["doc_id", "title", "content"],
    ).as_retriever(
        search_kwargs={"k": 5}  # Top-k results
    )

    # Wrap as tool
    return create_retriever_tool(
        retriever,
        name="search_documents",
        description="Search through contract documents for relevant information"
    )

# Usage in agent
rag_tool = create_rag_tool(
    index_name="compliance_catalog.contracts.doc_index",
    endpoint_name="contract-vs-endpoint"
)
agent = DatabricksAgentTemplate(
    agent_name="ContractSummaryAgent",
    instructions="You are a contract summary specialist...",
    model_endpoint="databricks-meta-llama-3-3-70b-instruct",
    tools=[rag_tool]
)
```

---

## 3. Orchestration Comparison

### Azure AI Foundry: MagenticBuilder

```python
# MACAE Pattern (orchestration_manager.py:134-153)
from agent_framework import MagenticBuilder, InMemoryCheckpointStorage

async def init_orchestration(agents, team_config, user_id):
    # Create orchestrator manager
    manager = HumanApprovalMagenticManager(
        user_id=user_id,
        chat_client=chat_client,
        max_round_count=orchestration_config.max_rounds,
    )

    # Build participant map
    participants = {agent.name: agent._agent for agent in agents}

    # Assemble workflow
    storage = InMemoryCheckpointStorage()
    builder = (
        MagenticBuilder()
        .participants(**participants)
        .with_standard_manager(manager=manager, max_round_count=10)
        .with_checkpointing(storage)
    )

    workflow = builder.build()
    return workflow
```

### Databricks Equivalent: LangGraph Supervisor Pattern

```python
# Databricks Pattern using LangGraph Supervisor
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import Literal, TypedDict, Annotated
from langgraph.graph.message import add_messages

class OrchestratorState(TypedDict):
    messages: Annotated[list, add_messages]
    next_agent: str
    round_count: int
    final_result: str

class DatabricksOrchestrationManager:
    """Equivalent to OrchestrationManager for Databricks"""

    def __init__(self, agents: dict, max_rounds: int = 10, user_id: str = None):
        self.agents = agents  # {"agent_name": agent_graph}
        self.max_rounds = max_rounds
        self.user_id = user_id
        self.checkpointer = InMemorySaver()
        self._build_supervisor_graph()

    def _build_supervisor_graph(self):
        """Build supervisor orchestration graph"""
        from langchain_databricks import ChatDatabricks

        # Supervisor LLM
        supervisor_llm = ChatDatabricks(
            endpoint="databricks-meta-llama-3-3-70b-instruct",
            temperature=0.1
        )

        # Agent options for routing
        agent_names = list(self.agents.keys())
        options = agent_names + ["FINISH"]

        # Supervisor prompt
        supervisor_prompt = f"""You are a supervisor orchestrating a team of agents: {agent_names}.
        Based on the conversation, decide which agent should act next, or FINISH if done.
        Respond with just the agent name or FINISH."""

        def supervisor_node(state: OrchestratorState):
            """Decide which agent to call next"""
            if state["round_count"] >= self.max_rounds:
                return {"next_agent": "FINISH"}

            messages = [{"role": "system", "content": supervisor_prompt}] + state["messages"]
            response = supervisor_llm.invoke(messages)
            next_agent = response.content.strip()

            return {
                "next_agent": next_agent,
                "round_count": state["round_count"] + 1
            }

        def create_agent_node(agent_name: str):
            """Create node that invokes a specific agent"""
            def agent_node(state: OrchestratorState):
                agent = self.agents[agent_name]
                result = agent.invoke({"messages": state["messages"]})
                return {"messages": result["messages"]}
            return agent_node

        def route_to_agent(state: OrchestratorState) -> str:
            """Route based on supervisor decision"""
            if state["next_agent"] == "FINISH":
                return "finish"
            return state["next_agent"]

        def finish_node(state: OrchestratorState):
            """Compile final result"""
            return {"final_result": state["messages"][-1].content}

        # Build graph
        builder = StateGraph(OrchestratorState)

        # Add supervisor node
        builder.add_node("supervisor", supervisor_node)

        # Add agent nodes
        for name in agent_names:
            builder.add_node(name, create_agent_node(name))
            builder.add_edge(name, "supervisor")  # Return to supervisor after agent

        # Add finish node
        builder.add_node("finish", finish_node)

        # Add conditional routing from supervisor
        builder.add_conditional_edges(
            "supervisor",
            route_to_agent,
            {name: name for name in agent_names} | {"finish": "finish"}
        )

        # Entry point
        builder.add_edge(START, "supervisor")
        builder.add_edge("finish", END)

        # Compile with checkpointing
        self.workflow = builder.compile(checkpointer=self.checkpointer)

    async def run_orchestration(self, task: str, thread_id: str):
        """Execute workflow (equivalent to run_orchestration)"""
        config = {"configurable": {"thread_id": thread_id}}

        async for event in self.workflow.astream(
            {"messages": [{"role": "user", "content": task}], "round_count": 0},
            config=config
        ):
            yield event  # Stream events to caller
```

---

## 4. Human-in-the-Loop Comparison

### Azure AI Foundry: HumanApprovalMagenticManager

```python
# MACAE Pattern (human_approval_manager.py)
class HumanApprovalMagenticManager:
    """Handles human approval checkpoints during orchestration"""

    async def request_approval(self, context: str):
        # Send WebSocket request to frontend
        await connection_config.send_status_update_async({
            "type": WebsocketMessageType.APPROVAL_REQUEST,
            "data": {"context": context, "request_id": request_id}
        })
        # Wait for user response
        response = await orchestration_config.wait_for_approval(request_id)
        return response.approved
```

### Databricks Equivalent: LangGraph interrupt()

```python
# Databricks Pattern using LangGraph interrupt
from langgraph.types import interrupt, Command

def create_approval_tool():
    """Create tool with human approval checkpoint"""
    from langchain_core.tools import tool

    @tool
    def execute_with_approval(action: str, details: str):
        """Execute action after human approval"""
        # Interrupt execution for human review
        response = interrupt({
            "action": action,
            "details": details,
            "message": f"Please approve: {action}"
        })

        if response.get("approved"):
            return f"Action '{action}' executed successfully"
        else:
            return f"Action '{action}' was rejected: {response.get('reason', 'No reason provided')}"

    return execute_with_approval

# In graph execution
async def run_with_approval(workflow, task: str, thread_id: str):
    """Run workflow with human-in-the-loop handling"""
    config = {"configurable": {"thread_id": thread_id}}

    # Start execution
    result = await workflow.ainvoke(
        {"messages": [{"role": "user", "content": task}]},
        config=config
    )

    # Check if interrupted for approval
    if hasattr(result, "__interrupt__"):
        interrupt_data = result.__interrupt__

        # Send to frontend via WebSocket (application-specific)
        approval = await request_frontend_approval(interrupt_data)

        # Resume with approval response
        result = await workflow.ainvoke(
            Command(resume={"approved": approval.approved}),
            config=config
        )

    return result
```

---

## 5. Tool Integration Comparison

### Azure AI Foundry: MCP Tools

```python
# MACAE Pattern (MCP Configuration)
mcp_config = MCPConfig(
    server_url="http://mcp-server:8080",
    tool_name="compliance_tools"
)

# Tools collected in _collect_tools()
tools = []
if self.mcp_tool:
    tools.append(self.mcp_tool)
if self.enable_code_interpreter:
    tools.append(HostedCodeInterpreterTool())
```

### Databricks Equivalent: Unity Catalog Functions + MCP

```python
# Databricks Pattern - Unity Catalog Functions
from databricks_langchain import UCFunctionTool

# Create tool from Unity Catalog function
compliance_tool = UCFunctionTool(
    function_name="compliance_catalog.tools.check_compliance",
    description="Check document compliance against policy requirements"
)

# Or define as Python function and register
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import CreateFunction

def register_compliance_function():
    """Register compliance check as Unity Catalog function"""
    w = WorkspaceClient()

    w.functions.create(
        name="check_compliance",
        catalog_name="compliance_catalog",
        schema_name="tools",
        input_params=[
            {"name": "document_text", "type_text": "STRING"},
            {"name": "policy_id", "type_text": "STRING"}
        ],
        data_type="STRING",
        routine_body="EXTERNAL",
        routine_definition="""
        # Compliance check logic
        return compliance_result
        """,
        language="PYTHON"
    )

# MCP Integration (Databricks supports MCP)
from langchain_core.tools import StructuredTool

def create_mcp_tool(mcp_server_url: str, tool_name: str):
    """Create tool from MCP server"""
    import httpx

    async def call_mcp_tool(**kwargs):
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{mcp_server_url}/tools/{tool_name}/execute",
                json=kwargs
            )
            return response.json()

    return StructuredTool.from_function(
        func=call_mcp_tool,
        name=tool_name,
        description=f"MCP tool: {tool_name}"
    )
```

---

## 6. Team Configuration Comparison

### Azure AI Foundry: JSON Team Config

```json
// MACAE Pattern (data/agent_teams/contract_compliance_team.json)
{
  "team_id": "team-compliance-1",
  "name": "Contract Compliance Review Team",
  "deployment_name": "gpt-4.1-mini",
  "agents": [
    {
      "name": "ContractSummaryAgent",
      "system_message": "You are the Summary Agent...",
      "use_rag": true,
      "use_mcp": false,
      "index_name": "contract-summary-doc-index"
    }
  ]
}
```

### Databricks Equivalent: MLflow Model Config

```python
# Databricks Pattern using MLflow ModelConfig
import mlflow

team_config = {
    "team_id": "team-compliance-1",
    "name": "Contract Compliance Review Team",
    "model_serving_endpoint": "databricks-meta-llama-3-3-70b-instruct",
    "agents": [
        {
            "name": "ContractSummaryAgent",
            "system_message": "You are the Summary Agent...",
            "use_rag": True,
            "vector_search_index": "compliance_catalog.contracts.summary_index",
            "vector_search_endpoint": "contract-vs-endpoint",
            "tools": ["search_documents"]
        },
        {
            "name": "ContractRiskAgent",
            "system_message": "You are the Risk Agent...",
            "use_rag": True,
            "vector_search_index": "compliance_catalog.contracts.risk_index",
            "tools": ["search_documents", "calculate_risk_score"]
        }
    ]
}

# Load config in agent
model_config = mlflow.models.ModelConfig(development_config=team_config)
agent_configs = model_config.get("agents")
```

---

## 7. Key Architectural Differences

| Component | Azure AI Foundry | Databricks | Migration Notes |
|-----------|------------------|------------|-----------------|
| **Agent Base Class** | `ChatAgent` | `ResponsesAgent` | Wrap LangGraph in ResponsesAgent |
| **Message Format** | `ChatMessage(role, text)` | LangChain `BaseMessage` | Convert message types |
| **Streaming** | `run_stream()` | `astream()` | Similar async generator pattern |
| **Tools** | `tools` param + MCP | Unity Catalog + tools binding | Register tools in catalog |
| **Search** | Native `azure_ai_search` | `DatabricksVectorSearch` | Create retriever tools |
| **Orchestration** | `MagenticBuilder` | `StateGraph` | Build supervisor graph |
| **Checkpointing** | `InMemoryCheckpointStorage` | `InMemorySaver` | Direct equivalent |
| **Deployment** | Azure Container Apps | Model Serving Endpoint | MLflow log_model |

---

## 8. Deployment Comparison

### Azure AI Foundry Deployment

```python
# Deployed as Azure Container App with FastAPI
# src/backend/app.py
@app.websocket("/ws/{user_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: str):
    await manager.run_orchestration(user_id, task)
```

### Databricks Deployment

```python
# Log and deploy as Model Serving endpoint
import mlflow

# Log the agent
with mlflow.start_run():
    mlflow.pyfunc.log_model(
        artifact_path="agent",
        python_model=DatabricksOrchestrationManager(...),
        registered_model_name="contract_compliance_agent",
        pip_requirements=[
            "langgraph==1.0.5",
            "langchain-databricks",
            "databricks-langchain",
            "mlflow>=2.18"
        ]
    )

# Deploy to endpoint via UI or API
from databricks.sdk import WorkspaceClient
w = WorkspaceClient()

w.serving_endpoints.create(
    name="contract-compliance-agent",
    config={
        "served_entities": [{
            "entity_name": "contract_compliance_agent",
            "entity_version": "1",
            "workload_size": "Small",
            "scale_to_zero_enabled": True
        }]
    }
)
```

---

## 9. Complete Prototype Structure

```
databricks_multi_agent/
├── config/
│   ├── __init__.py
│   ├── settings.py              # Databricks endpoint configs
│   └── team_configs/
│       └── contract_compliance.yaml
├── agents/
│   ├── __init__.py
│   ├── base_agent.py            # DatabricksAgentTemplate
│   ├── summary_agent.py
│   ├── risk_agent.py
│   └── compliance_agent.py
├── tools/
│   ├── __init__.py
│   ├── rag_tools.py             # Vector Search retriever tools
│   ├── uc_functions.py          # Unity Catalog function tools
│   └── mcp_tools.py             # MCP integration
├── orchestration/
│   ├── __init__.py
│   ├── supervisor.py            # LangGraph supervisor orchestration
│   ├── human_approval.py        # interrupt() based approval
│   └── callbacks.py             # Streaming callbacks
├── notebooks/
│   ├── 01_setup_vector_search.py
│   ├── 02_create_agents.py
│   ├── 03_test_orchestration.py
│   └── 04_deploy_endpoint.py
└── tests/
    ├── test_agents.py
    └── test_orchestration.py
```

---

## References

- [Databricks Mosaic AI Agent Framework](https://www.databricks.com/product/machine-learning/retrieval-augmented-generation)
- [Author AI agents in code](https://docs.databricks.com/aws/en/generative-ai/agent-framework/author-agent)
- [Multi-Agent Supervisor](https://docs.databricks.com/aws/en/generative-ai/agent-bricks/multi-agent-supervisor)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [LangGraph Supervisor Library](https://github.com/langchain-ai/langgraph-supervisor-py)
- [Multi-Agent Supervisor Architecture Blog](https://www.databricks.com/blog/multi-agent-supervisor-architecture-orchestrating-enterprise-ai-scale)
