# MACAE Processing Flow & Azure Resource Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                                    AZURE CLOUD                                       │
│  ┌─────────────────────────────────────────────────────────────────────────────┐    │
│  │                         Container Apps Environment                           │    │
│  │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │    │
│  │  │    Frontend     │    │     Backend     │    │   MCP Server    │         │    │
│  │  │  (React + TS)   │◄──►│   (FastAPI)     │◄──►│   (FastMCP)     │         │    │
│  │  │  ca-frontend-*  │    │  ca-backend-*   │    │  ca-mcp-*       │         │    │
│  │  └─────────────────┘    └────────┬────────┘    └─────────────────┘         │    │
│  └──────────────────────────────────┼──────────────────────────────────────────┘    │
│                                     │                                               │
│  ┌──────────────────────────────────┼──────────────────────────────────────────┐    │
│  │                    Azure AI Foundry Project                                  │    │
│  │  ┌─────────────────┬─────────────┴───────────┬─────────────────┐           │    │
│  │  │  Model Deploy   │    Agent Service        │  Connections     │           │    │
│  │  │  • gpt-4.1      │    • Create agents      │  • AI Search     │           │    │
│  │  │  • gpt-4.1-mini │    • Run threads        │  • Cosmos DB     │           │    │
│  │  │  • o4-mini      │    • Tool execution     │  • Bing Search   │           │    │
│  │  └─────────────────┴─────────────────────────┴─────────────────┘           │    │
│  └──────────────────────────────────────────────────────────────────────────────┘    │
│                                     │                                               │
│  ┌──────────────────────────────────┼──────────────────────────────────────────┐    │
│  │                         Data Services                                        │    │
│  │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │    │
│  │  │   Cosmos DB     │    │  Azure AI Search │    │  Blob Storage   │         │    │
│  │  │  • Teams        │    │  • RAG indexes   │    │  • Documents    │         │    │
│  │  │  • Plans        │    │  • HR data       │    │  • Contracts    │         │    │
│  │  │  • Sessions     │    │  • Product info  │    │  • Marketing    │         │    │
│  │  └─────────────────┘    └─────────────────┘    └─────────────────┘         │    │
│  └──────────────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Complete Request Processing Flow

### Phase 1: User Session Initialization

```
┌──────────┐     GET /api/v4/init_team      ┌──────────┐     Query Teams     ┌──────────┐
│ Frontend │ ──────────────────────────────► │ Backend  │ ──────────────────► │ Cosmos   │
│          │                                 │          │ ◄────────────────── │   DB     │
└──────────┘                                 └────┬─────┘                     └──────────┘
     │                                            │
     │ WebSocket /api/v4/socket/{process_id}     │
     └───────────────────────────────────────────►│
                                                  │
                    ┌─────────────────────────────┴─────────────────────────────┐
                    │              OrchestrationManager.get_current_or_new_orchestration()
                    │              ┌──────────────────────────────────────────┐ │
                    │              │        MagenticAgentFactory              │ │
                    │              │  ┌────────────────────────────────────┐  │ │
                    │              │  │ For each agent in team config:     │  │ │
                    │              │  │   1. Create FoundryAgentTemplate   │  │ │
                    │              │  │   2. Connect to AI Foundry         │  │ │
                    │              │  │   3. Configure tools (RAG/MCP)     │  │ │
                    │              │  │   4. Register in agent_registry    │  │ │
                    │              │  └────────────────────────────────────┘  │ │
                    │              │                    ↓                      │ │
                    │              │  Create ProxyAgent (human clarification) │ │
                    │              └──────────────────────────────────────────┘ │
                    │                                  ↓                        │
                    │              MagenticBuilder.build() → Workflow           │
                    └───────────────────────────────────────────────────────────┘
```

### Phase 2: Task Submission & RAI Validation

```
┌──────────┐    POST /api/v4/process_request    ┌──────────┐
│ Frontend │ ──────────────────────────────────► │ Backend  │
│          │    { description: "Create an       │          │
│          │      employee onboarding plan" }   │          │
└──────────┘                                    └────┬─────┘
                                                     │
        ┌────────────────────────────────────────────┼────────────────────────────────────────┐
        │                                            ▼                                         │
        │    ┌─────────────────────────────────────────────────────────────────────────┐      │
        │    │                        RAI Safety Check                                  │      │
        │    │  ┌─────────────────────────────────────────────────────────────────┐   │      │
        │    │  │  1. rai_success() validates user input                          │   │      │
        │    │  │  2. Creates temporary RAIAgent with safety classifier prompt    │   │      │
        │    │  │  3. Calls Azure AI Foundry → gpt model                          │   │      │
        │    │  │  4. Returns TRUE (unsafe) or FALSE (safe)                       │   │      │
        │    │  └─────────────────────────────────────────────────────────────────┘   │      │
        │    │                              ↓                                          │      │
        │    │              [PASS] Create Plan in Cosmos DB                           │      │
        │    │              [FAIL] Return 400 Error to Frontend                       │      │
        │    └─────────────────────────────────────────────────────────────────────────┘      │
        │                                    ↓                                                 │
        │           BackgroundTasks.add_task(run_orchestration_task)                         │
        │                     (Non-blocking async execution)                                  │
        └─────────────────────────────────────────────────────────────────────────────────────┘
```

### Phase 3: Magentic Orchestration Flow

```
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│                              OrchestrationManager.run_orchestration()                      │
│                                                                                           │
│   ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│   │                    workflow.run_stream(task_text)                                │    │
│   │                                                                                  │    │
│   │   ┌────────────────────────────────────────────────────────────────────────┐   │    │
│   │   │            HumanApprovalMagenticManager (Orchestrator)                  │   │    │
│   │   │                                                                         │   │    │
│   │   │    STEP 1: Create Plan                                                  │   │    │
│   │   │    ┌────────────────────────────────────────────────────────────┐      │   │    │
│   │   │    │  • Analyze task + available agents                         │      │   │    │
│   │   │    │  • Generate Task Ledger (facts + plan steps)               │      │   │    │
│   │   │    │  • Convert to MPlan structure                              │      │   │    │
│   │   │    │                                                            │      │   │    │
│   │   │    │  Example Plan:                                             │      │   │    │
│   │   │    │  - EnhancedResearchAgent: gather industry trends           │      │   │    │
│   │   │    │  - DocumentCreationAgent: draft onboarding schedule        │      │   │    │
│   │   │    │  - ProxyAgent: review for clarity                          │      │   │    │
│   │   │    │  - MagenticManager: finalize and present                   │      │   │    │
│   │   │    └────────────────────────────────────────────────────────────┘      │   │    │
│   │   │                              ↓                                          │   │    │
│   │   │    STEP 2: Human Approval Gate                                          │   │    │
│   │   │    ┌────────────────────────────────────────────────────────────┐      │   │    │
│   │   │    │  • Send PlanApprovalRequest via WebSocket                  │      │   │    │
│   │   │    │  • _wait_for_user_approval() with timeout                  │      │   │    │
│   │   │    │  • User reviews plan in UI → clicks Approve/Reject         │      │   │    │
│   │   │    │  • POST /api/v4/plan_approval triggers approval            │      │   │    │
│   │   │    └────────────────────────────────────────────────────────────┘      │   │    │
│   │   │                              ↓                                          │   │    │
│   │   │    STEP 3: Round-Based Execution                                        │   │    │
│   │   │    ┌────────────────────────────────────────────────────────────┐      │   │    │
│   │   │    │  FOR each round (max_rounds configurable):                 │      │   │    │
│   │   │    │                                                            │      │   │    │
│   │   │    │    a) create_progress_ledger()                             │      │   │    │
│   │   │    │       - Is request satisfied?                              │      │   │    │
│   │   │    │       - Is progress being made?                            │      │   │    │
│   │   │    │       - Who speaks next?                                   │      │   │    │
│   │   │    │       - What instruction to give?                          │      │   │    │
│   │   │    │                                                            │      │   │    │
│   │   │    │    b) Select next agent based on progress_ledger           │      │   │    │
│   │   │    │                                                            │      │   │    │
│   │   │    │    c) Execute agent.run_stream()                           │      │   │    │
│   │   │    │       └─► Stream events via WebSocket                      │      │   │    │
│   │   │    │                                                            │      │   │    │
│   │   │    │    d) Continue until satisfied or max_rounds               │      │   │    │
│   │   │    └────────────────────────────────────────────────────────────┘      │   │    │
│   │   │                              ↓                                          │   │    │
│   │   │    STEP 4: Final Answer                                                 │   │    │
│   │   │    ┌────────────────────────────────────────────────────────────┐      │   │    │
│   │   │    │  • prepare_final_answer() synthesizes all agent outputs    │      │   │    │
│   │   │    │  • Send FINAL_RESULT_MESSAGE via WebSocket                 │      │   │    │
│   │   │    │  • Update Plan status in Cosmos DB                         │      │   │    │
│   │   │    └────────────────────────────────────────────────────────────┘      │   │    │
│   │   └─────────────────────────────────────────────────────────────────────────┘   │    │
│   └─────────────────────────────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

### Phase 4: Agent Execution Detail

```
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│                              Agent Execution (FoundryAgentTemplate)                        │
│                                                                                           │
│   ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│   │                         Mode: Azure AI Search (RAG)                              │    │
│   │                                                                                  │    │
│   │    ┌─────────────┐        ┌─────────────────┐        ┌─────────────────┐       │    │
│   │    │   Agent     │ ──────►│ Azure AI Foundry │ ──────►│ Azure AI Search │       │    │
│   │    │  Receives   │        │   Agent Service  │        │   (RAG Index)   │       │    │
│   │    │  Instruction│ ◄──────│  gpt-4.1 Model   │ ◄──────│                 │       │    │
│   │    └─────────────┘        └─────────────────┘        └─────────────────┘       │    │
│   │                                                                                  │    │
│   │    Flow:                                                                         │    │
│   │    1. Agent receives instruction from orchestrator                               │    │
│   │    2. Calls Azure AI Foundry Agent Service                                       │    │
│   │    3. Agent uses azure_ai_search tool to query index                            │    │
│   │    4. Search returns relevant documents                                          │    │
│   │    5. GPT model generates response grounded in retrieved context                │    │
│   │    6. Response streamed back to orchestrator                                    │    │
│   └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                           │
│   ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│   │                         Mode: MCP Tools                                          │    │
│   │                                                                                  │    │
│   │    ┌─────────────┐        ┌─────────────────┐        ┌─────────────────┐       │    │
│   │    │   Agent     │ ──────►│ Azure AI Foundry │ ──────►│   MCP Server    │       │    │
│   │    │  Receives   │        │  gpt-4.1 Model   │        │  (FastMCP)      │       │    │
│   │    │  Instruction│ ◄──────│  + Tool Calling  │ ◄──────│                 │       │    │
│   │    └─────────────┘        └─────────────────┘        └─────────────────┘       │    │
│   │                                                                                  │    │
│   │    Flow:                                                                         │    │
│   │    1. Agent receives instruction from orchestrator                               │    │
│   │    2. GPT model decides to use MCP tool                                         │    │
│   │    3. Tool call sent to MCP Server container                                    │    │
│   │    4. MCP executes domain-specific logic (HR, Marketing, etc.)                  │    │
│   │    5. Results returned to GPT for interpretation                                │    │
│   │    6. Response streamed back to orchestrator                                    │    │
│   └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                           │
│   ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│   │                         ProxyAgent (Human Clarification)                         │    │
│   │                                                                                  │    │
│   │    ┌─────────────┐        ┌─────────────────┐        ┌─────────────────┐       │    │
│   │    │ Orchestrator│ ──────►│   ProxyAgent    │ ──────►│    Frontend     │       │    │
│   │    │ "Ask user   │        │  Sends request  │  WS    │   Shows dialog  │       │    │
│   │    │  for more   │ ◄──────│  via WebSocket  │ ◄──────│   User types    │       │    │
│   │    │  details"   │        │                 │        │   response      │       │    │
│   │    └─────────────┘        └─────────────────┘        └─────────────────┘       │    │
│   │                                                                                  │    │
│   │    Flow:                                                                         │    │
│   │    1. Orchestrator selects ProxyAgent for clarification                         │    │
│   │    2. ProxyAgent sends UserClarificationRequest via WebSocket                   │    │
│   │    3. Frontend displays clarification dialog                                    │    │
│   │    4. User submits answer → POST /api/v4/user_clarification                    │    │
│   │    5. ProxyAgent receives answer, yields to orchestrator                        │    │
│   │    6. Orchestrator continues with clarified information                         │    │
│   └─────────────────────────────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Azure Resources & Their Roles

| Resource | Type | Purpose |
|----------|------|---------|
| **ca-frontend-*** | Container App | React frontend serving UI |
| **ca-backend-*** | Container App | FastAPI backend orchestration |
| **ca-mcp-*** | Container App | MCP tool server |
| **aif-*** | AI Foundry Account | Hosts AI project & connections |
| **proj-*** | AI Foundry Project | Agent service, model deployments |
| **cosmos-*** | Cosmos DB | Stores teams, plans, sessions, agents |
| **search-*** | Azure AI Search | RAG indexes for domain knowledge |
| **kv-*** | Key Vault | Secrets management |
| **log-*** | Log Analytics | Centralized logging |
| **cr-*** | Container Registry | Docker images for apps |

---

## Event Types (WebSocket Messages)

| Event Type | Direction | Purpose |
|------------|-----------|---------|
| `PLAN_APPROVAL_REQUEST` | Backend → Frontend | Request user approval for execution plan |
| `PLAN_APPROVAL_RESPONSE` | Frontend → Backend | User approves/rejects plan |
| `USER_CLARIFICATION_REQUEST` | Backend → Frontend | Agent needs more info from user |
| `USER_CLARIFICATION_RESPONSE` | Frontend → Backend | User provides clarification |
| `AGENT_MESSAGE` | Backend → Frontend | Streaming agent response |
| `FINAL_RESULT_MESSAGE` | Backend → Frontend | Complete orchestration result |
| `ERROR_MESSAGE` | Backend → Frontend | Error notification |
| `TIMEOUT_NOTIFICATION` | Backend → Frontend | Request timeout alert |

---

## Team Configuration → Agent Mapping

```json
// Example: data/agent_teams/hr_employee_onboarding_team.json
{
  "name": "Human Resources Team",
  "deployment_name": "gpt-4.1",
  "agents": [
    {
      "name": "EnhancedResearchAgent",
      "use_rag": true,                    // → Azure AI Search tool
      "index_name": "hr-policies-index",
      "use_mcp": false,
      "coding_tools": false
    },
    {
      "name": "DocumentCreationAgent",
      "use_rag": false,
      "use_mcp": true,                    // → MCP Server tools
      "coding_tools": true                // → Code Interpreter
    },
    {
      "name": "ProxyAgent",               // → Human clarification
      "deployment_name": null             // No LLM needed
    }
  ]
}
```

**Agent Initialization Result:**
```
┌─────────────────────────────────────────────────────────────────┐
│ MagenticAgentFactory.get_agents()                               │
│                                                                 │
│  EnhancedResearchAgent                                          │
│  └─► FoundryAgentTemplate                                       │
│      └─► AzureAIAgentClient + azure_ai_search tool              │
│          └─► Connected to "hr-policies-index"                   │
│                                                                 │
│  DocumentCreationAgent                                          │
│  └─► FoundryAgentTemplate                                       │
│      └─► AzureAIAgentClient + MCP tool + Code Interpreter       │
│          └─► Connected to MCP Server container                  │
│                                                                 │
│  ProxyAgent                                                     │
│  └─► ProxyAgent (BaseAgent)                                     │
│      └─► WebSocket communication only (no LLM)                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Code Paths

| Step | File | Key Function |
|------|------|--------------|
| WebSocket setup | `v4/api/router.py:52` | `start_comms()` |
| Team init | `v4/api/router.py:97` | `init_team()` |
| Request processing | `v4/api/router.py:195` | `process_request()` |
| RAI validation | `common/utils/utils_af.py` | `rai_success()` |
| Orchestration init | `v4/orchestration/orchestration_manager.py:50` | `init_orchestration()` |
| Workflow execution | `v4/orchestration/orchestration_manager.py:223` | `run_orchestration()` |
| Plan creation | `v4/orchestration/human_approval_manager.py:81` | `plan()` |
| Progress tracking | `v4/orchestration/human_approval_manager.py:162` | `create_progress_ledger()` |
| Agent creation | `v4/magentic_agents/magentic_agent_factory.py:54` | `create_agent_from_config()` |
| Agent execution | `v4/magentic_agents/foundry_agent.py:295` | `invoke()` |
| Human clarification | `v4/magentic_agents/proxy_agent.py:121` | `run_stream()` |
