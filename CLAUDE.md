# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-Agent Custom Automation Engine (MACAE) is a solution accelerator that uses Azure AI Foundry's agent_framework to orchestrate multiple specialized AI agents for complex business automation tasks. The system uses a Magentic workflow architecture where agents collaborate on tasks like contract compliance review, RFP analysis, HR onboarding, and marketing automation.

## Architecture

### Core Components

**Backend (`src/backend/`):**
- **v4/**: Current agent_framework-based implementation
  - `magentic_agents/`: Agent implementations using agent_framework
    - `foundry_agent.py`: Template for Azure AI Search + MCP + Code Interpreter agents
    - `proxy_agent.py`: Proxy agent for web search (Bing) capabilities
    - `magentic_agent_factory.py`: Factory for creating agents from team configurations
  - `orchestration/`: Magentic workflow orchestration
    - `orchestration_manager.py`: Manages multi-agent workflows using MagenticBuilder
    - `human_approval_manager.py`: Handles human-in-the-loop approvals during execution
  - `api/router.py`: FastAPI WebSocket and REST endpoints
  - `common/services/`: Business logic services (teams, agents, plans, MCP)
  - `config/`: Settings and agent registry for lifecycle management

**Frontend (`src/frontend/`):**
- React + TypeScript application using Vite
- Fluent UI components
- Real-time WebSocket communication with backend

**MCP Server (`src/mcp_server/`):**
- FastMCP-based Model Context Protocol server
- Team-specific tools (HR, Marketing, Product, Tech Support)
- Data retrieval and formatting utilities

**Database:**
- Azure Cosmos DB for state persistence
- Stores team configurations, plans, and execution history

### Multi-Agent Workflow

1. **User submits task** → Backend creates a Plan
2. **Team selection** → System picks appropriate agent team from `data/agent_teams/*.json`
3. **Agent initialization** → MagenticAgentFactory creates agents with:
   - Azure AI Search integration (RAG)
   - MCP tool connections
   - Code Interpreter capabilities
4. **Orchestration** → MagenticBuilder coordinates agent execution:
   - Agents work sequentially or in parallel
   - HumanApprovalMagenticManager handles approval checkpoints
   - Callbacks stream progress via WebSocket
5. **Results** → Final output sent to frontend and persisted to Cosmos DB

### Agent Types

**FoundryAgentTemplate** (`foundry_agent.py`):
- Supports Azure AI Search for RAG
- Can use MCP tools for domain-specific operations
- Optional Code Interpreter for data analysis
- Used for specialized agents (Summary, Risk, Compliance)

**ProxyAgent** (`proxy_agent.py`):
- Wraps Bing Search connection
- Provides web grounding capabilities
- Used when agents need real-time information

## Development Commands

### Backend (Python)

```bash
# From repository root
cd src/backend

# Install dependencies
pip install -r requirements.txt

# Run backend locally (port 8000)
python app.py

# Run tests
cd src/backend
pytest
pytest tests/test_app.py  # Single file
pytest -v  # Verbose
pytest --cov  # With coverage

# Linting
flake8 src/backend  # Project has .flake8 config
```

### Frontend (React + TypeScript)

```bash
cd src/frontend

# Install dependencies
npm install

# Development server (port 3000)
npm run dev

# Build for production
npm run build

# Run tests
npm test
npm run test:ui  # With Vitest UI

# Linting
npm run lint
npm run lint:fix
```

### MCP Server

```bash
cd src/mcp_server

# Run MCP server (tested via Docker)
# See docs/docker_mcp_server_testing.md for details
```

### E2E Tests

```bash
cd tests/e2e-test

# Install dependencies
pip install -r requirements.txt

# Run e2e tests (requires deployed environment)
pytest tests/
```

## Deployment

This solution uses Azure Developer CLI (azd) for deployment. Requires azd 1.18.0+.

```bash
# Initialize (first time only)
azd init -t microsoft/Multi-Agent-Custom-Automation-Engine-Solution-Accelerator

# Deploy to Azure
azd up

# Deploy only infrastructure
azd provision

# Deploy only application code
azd deploy

# Clean up all resources
azd down
```

See `docs/DeploymentGuide.md` for detailed deployment options (GitHub Codespaces, VS Code Dev Containers, Local, VS Code Web).

## Configuration

### Team Configuration (`data/agent_teams/*.json`)

Agent teams are defined in JSON files specifying:
- `deployment_name`: Azure OpenAI model deployment
- `agents[]`: Array of agent definitions with:
  - `type`: Agent role (summary, risk, compliance, etc.)
  - `system_message`: Agent instructions
  - `use_rag`: Enable Azure AI Search
  - `use_mcp`: Enable MCP tool integration
  - `use_reasoning`: Enable reasoning capabilities
  - `index_name`: Azure Search index name
  - `coding_tools`: Enable Code Interpreter

Example: `data/agent_teams/contract_compliance_team.json`

### Environment Variables

Key environment variables (typically set via Azure deployment):
- `AZURE_AI_PROJECT_ENDPOINT`: Azure AI Foundry project endpoint
- `AZURE_CLIENT_ID`: Managed identity client ID
- `APPLICATIONINSIGHTS_CONNECTION_STRING`: Application Insights connection
- `COSMOS_DB_ENDPOINT`: Cosmos DB endpoint
- `AZURE_OPENAI_DEPLOYMENT_NAME`: Default GPT model deployment

## Key Patterns

### Agent Creation Flow

```python
# From team_service.py and magentic_agent_factory.py
team_config = await team_service.get_team_by_id(team_id)
agents = []
for agent_def in team_config.agents:
    agent = await MagenticAgentFactory.create_agent(
        agent_definition=agent_def,
        team_config=team_config,
        memory_store=memory_store,
        team_service=team_service
    )
    agents.append(agent)
```

### Orchestration Initialization

```python
# From orchestration_manager.py
workflow = await OrchestrationManager.init_orchestration(
    agents=agents,
    team_config=team_config,
    memory_store=memory_store,
    user_id=user_id
)
```

### Agent Lifecycle Management

Agents are registered globally and cleaned up on container shutdown via `agent_registry` (`v4/config/agent_registry.py`). Azure AI Foundry agents are deleted when the application stops to prevent orphaned resources.

## Testing

- Backend unit tests: `src/backend/tests/`
- Agent-specific tests: `src/tests/agents/`
- MCP server tests: `src/tests/mcp_server/`
- E2E tests: `tests/e2e-test/`
- Test configuration: `conftest.py` (root and test directories)

Use `pytest` for all Python testing. Frontend uses Vitest.

## Troubleshooting

- See `docs/TroubleShootingSteps.md` for common deployment issues
- Check agent logs in Application Insights (configured via `configure_azure_monitor`)
- WebSocket connection issues: verify process_id and user_id in connection manager
- Agent cleanup errors during shutdown are logged but don't prevent shutdown

## Important Files to Reference

- `src/backend/app.py`: FastAPI application entry point with lifecycle management
- `src/backend/v4/api/router.py`: WebSocket and REST API endpoints
- `src/backend/v4/orchestration/orchestration_manager.py`: Multi-agent workflow orchestration
- `src/backend/v4/magentic_agents/foundry_agent.py`: Core agent template
- `data/agent_teams/*.json`: Pre-configured agent teams for various use cases
