"""
Interactive Q&A CLI Module

This module provides a command-line interface for interacting with the
L300 Q&A agent. It demonstrates how to build user-friendly CLI tools
for AI applications.

=============================================================================
INTERVIEW TIP: Building AI CLI Applications
=============================================================================
Good AI CLI tools should:

1. STREAMING: Show responses as they generate (better UX)
2. COMMANDS: Support special commands (/help, /quit, etc.)
3. HISTORY: Allow users to reference previous queries
4. FORMATTING: Use colors and formatting for readability
5. ERROR HANDLING: Graceful degradation on errors
6. FEEDBACK: Show progress indicators for slow operations

Libraries:
- rich: Beautiful terminal formatting (tables, colors, progress)
- prompt_toolkit: Advanced input with history and completion
- typer/click: Command-line argument parsing

This implementation uses 'rich' for formatting and basic input for simplicity.
=============================================================================

Usage:
    python -m l300.interactive_qa

    # Or with custom config
    AZURE_SEARCH_INDEX_NAME=custom-index python -m l300.interactive_qa
"""

import asyncio
import sys
from typing import Optional

# Rich for beautiful terminal output
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.theme import Theme
from rich.style import Style

# Local imports
try:
    from l300.qa_agent import L300QAAgent
    from l300.config import (
        INDEX_NAME,
        SEARCH_ENDPOINT,
        AGENT_CONFIG,
        SEMANTIC_CONFIG,
        LLM_MODEL,
        EMBEDDING_MODEL,
        print_config,
    )
except ModuleNotFoundError:
    from qa_agent import L300QAAgent
    from config import (
        INDEX_NAME,
        SEARCH_ENDPOINT,
        AGENT_CONFIG,
        SEMANTIC_CONFIG,
        LLM_MODEL,
        EMBEDDING_MODEL,
        print_config,
    )

# =============================================================================
# CONSOLE CONFIGURATION
# =============================================================================
# Rich Console provides beautiful terminal output with colors, styles, and
# formatting. Custom themes allow consistent branding across the application.
# =============================================================================

custom_theme = Theme({
    "info": "cyan",
    "warning": "yellow",
    "error": "red bold",
    "success": "green",
    "user": "blue bold",
    "assistant": "green",
    "command": "magenta",
})

console = Console(theme=custom_theme)


# =============================================================================
# COMMAND HANDLERS
# =============================================================================

COMMANDS = {
    "/help": "Show available commands",
    "/quit": "Exit the Q&A session",
    "/exit": "Exit the Q&A session (alias)",
    "/clear": "Clear the screen",
    "/config": "Show current configuration",
    "/mode": "Change query type (usage: /mode simple|semantic)",
    "/stats": "Show index statistics",
    "/about": "About this application",
}


def show_welcome():
    """Display welcome message and instructions."""
    welcome_text = """
# L300 Azure AI Search Q&A

Welcome to the interactive Q&A system for Azure AI Foundry L300 documentation.

This system uses:
- **Azure AI Search** with vector indexing (HNSW algorithm)
- **Semantic ranking** for improved relevance
- **GPT-4o-mini** for generating grounded responses

## Quick Start
Just type your question and press Enter!

## Example Questions
- "What is HNSW and how does it work?"
- "Explain semantic ranking in Azure AI Search"
- "How do I handle rate limits?"
- "What's the difference between cosine and euclidean distance?"

## Commands
Type `/help` to see available commands.
"""

    console.print(Panel(
        Markdown(welcome_text),
        title="[bold cyan]L300 Q&A System[/bold cyan]",
        border_style="cyan"
    ))


def show_help():
    """Display available commands."""
    table = Table(title="Available Commands", show_header=True, header_style="bold magenta")
    table.add_column("Command", style="command")
    table.add_column("Description", style="info")

    for cmd, description in COMMANDS.items():
        table.add_row(cmd, description)

    console.print(table)
    console.print("\n[dim]Tip: You can also just type questions directly![/dim]")


def show_config():
    """Display current configuration."""
    table = Table(title="Current Configuration", show_header=True, header_style="bold cyan")
    table.add_column("Setting", style="bold")
    table.add_column("Value", style="green")

    table.add_row("Index Name", INDEX_NAME)
    table.add_row("Search Endpoint", SEARCH_ENDPOINT[:50] + "...")
    table.add_row("LLM Model", LLM_MODEL)
    table.add_row("Embedding Model", EMBEDDING_MODEL)
    table.add_row("Query Type", SEMANTIC_CONFIG.default_query_type)
    table.add_row("Agent Name", AGENT_CONFIG.name)

    console.print(table)


def show_about():
    """Display about information."""
    about_text = """
## About L300 Q&A System

This educational tool demonstrates:

### Key Concepts
1. **HNSW Algorithm** - Graph-based approximate nearest neighbor search
2. **Vector Similarity** - Cosine, dot product, euclidean metrics
3. **Semantic Ranking** - Microsoft's L2 re-ranking for relevance
4. **Hybrid Search** - Combining BM25 + vector + semantic
5. **RAG** - Retrieval-Augmented Generation pattern

### Architecture
- **Indexing**: PDF → Chunks → Embeddings → Azure AI Search
- **Query**: Question → Agent → Search → LLM → Response
- **Agent**: Azure AI Foundry with azure_ai_search tool

### Created For
Interview preparation and understanding Azure AI Search concepts.

### References
- [Azure AI Search Docs](https://learn.microsoft.com/azure/search/)
- [Azure AI Foundry](https://learn.microsoft.com/azure/ai-services/agents/)
"""

    console.print(Panel(
        Markdown(about_text),
        title="[bold cyan]About[/bold cyan]",
        border_style="cyan"
    ))


# =============================================================================
# INTERACTIVE SESSION
# =============================================================================

class InteractiveQASession:
    """
    Interactive CLI session for Q&A with the L300 agent.

    INTERVIEW TIP: Session Management
    ==================================
    A good CLI session should:
    1. Initialize resources once (not per query)
    2. Handle errors gracefully
    3. Clean up on exit (even on Ctrl+C)
    4. Maintain state (conversation history, settings)

    This implementation uses async context manager for proper cleanup.
    """

    def __init__(self):
        """Initialize session state."""
        self.agent: Optional[L300QAAgent] = None
        self.query_type = SEMANTIC_CONFIG.default_query_type
        self.running = True

    async def initialize(self):
        """Initialize the Q&A agent."""
        console.print("\n[info]Initializing Q&A agent...[/info]")

        # =============================================================================
        # PROGRESS INDICATOR
        # =============================================================================
        # Rich Progress provides beautiful spinners and progress bars.
        # For operations without known progress (like API calls), spinners work well.
        # =============================================================================
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True  # Remove spinner when done
        ) as progress:
            task = progress.add_task("Connecting to Azure AI...", total=None)

            self.agent = L300QAAgent(query_type=self.query_type)
            await self.agent.initialize()
            await self.agent.create_agent()

        console.print("[success]Agent ready![/success]\n")

    async def handle_command(self, command: str) -> bool:
        """
        Handle special commands.

        Args:
            command: The command string (including /)

        Returns:
            True if session should continue, False to exit
        """
        cmd = command.lower().strip()

        if cmd in ["/quit", "/exit", "/q"]:
            return False

        elif cmd == "/help":
            show_help()

        elif cmd == "/clear":
            console.clear()
            show_welcome()

        elif cmd == "/config":
            show_config()

        elif cmd == "/about":
            show_about()

        elif cmd.startswith("/mode"):
            # Parse mode change: /mode semantic
            parts = cmd.split()
            if len(parts) == 2 and parts[1] in ["simple", "semantic", "vector"]:
                self.query_type = parts[1]
                console.print(f"[success]Query mode changed to: {self.query_type}[/success]")
                console.print("[warning]Note: Mode change will apply to next agent instance.[/warning]")
            else:
                console.print("[warning]Usage: /mode simple|semantic|vector[/warning]")

        elif cmd == "/stats":
            await self.show_stats()

        else:
            console.print(f"[warning]Unknown command: {cmd}. Type /help for available commands.[/warning]")

        return True

    async def show_stats(self):
        """Display index statistics."""
        # In a full implementation, this would query the index for document counts, etc.
        # For now, show placeholder stats
        table = Table(title="Index Statistics", show_header=True, header_style="bold cyan")
        table.add_column("Metric", style="bold")
        table.add_column("Value", style="green")

        table.add_row("Index Name", INDEX_NAME)
        table.add_row("Query Type", self.query_type)
        table.add_row("Agent Status", "Active" if self.agent else "Not initialized")

        console.print(table)
        console.print("[dim]Note: Full stats require additional API calls to Azure AI Search.[/dim]")

    async def ask_question(self, question: str):
        """
        Send a question to the agent and stream the response.

        Args:
            question: The user's question

        Educational Notes:
            This method demonstrates streaming response handling:
            1. Show a "thinking" indicator
            2. Stream response chunks as they arrive
            3. Format the final response with Markdown
        """
        if not self.agent:
            console.print("[error]Agent not initialized. Please wait...[/error]")
            return

        # Show thinking indicator
        console.print("[assistant]Assistant:[/assistant] ", end="")

        response_parts = []

        try:
            async for chunk in self.agent.ask(question):
                # Print each chunk as it arrives (streaming effect)
                console.print(chunk, end="", highlight=False)
                response_parts.append(chunk)

            console.print()  # Newline after response

            # Optionally render the complete response as Markdown
            # (commented out to keep streaming output intact)
            # full_response = "".join(response_parts)
            # console.print(Panel(Markdown(full_response), title="Response", border_style="green"))

        except Exception as e:
            console.print(f"\n[error]Error: {e}[/error]")

    async def run(self):
        """
        Main interactive loop.

        Educational Notes:
            The main loop pattern:
            1. Display prompt
            2. Get user input
            3. Check for commands or process as question
            4. Repeat until exit

            Error handling wraps the entire loop to catch unexpected errors
            without crashing the application.
        """
        show_welcome()

        try:
            await self.initialize()
        except Exception as e:
            console.print(f"[error]Failed to initialize agent: {e}[/error]")
            console.print("[info]Please check your Azure configuration and try again.[/info]")
            return

        while self.running:
            try:
                # =============================================================================
                # USER INPUT
                # =============================================================================
                # In a production CLI, you might use prompt_toolkit for:
                # - Command history (up/down arrows)
                # - Auto-completion
                # - Multi-line input
                #
                # For simplicity, we use basic input() here.
                # =============================================================================
                console.print()  # Blank line for readability
                user_input = console.input("[user]You:[/user] ").strip()

                if not user_input:
                    continue

                # Check if it's a command
                if user_input.startswith("/"):
                    self.running = await self.handle_command(user_input)
                    continue

                # Process as a question
                await self.ask_question(user_input)

            except KeyboardInterrupt:
                # Handle Ctrl+C gracefully
                console.print("\n[info]Use /quit to exit, or press Ctrl+C again to force quit.[/info]")
                try:
                    # Wait briefly for another Ctrl+C
                    await asyncio.sleep(0.5)
                except KeyboardInterrupt:
                    self.running = False

            except EOFError:
                # Handle Ctrl+D (EOF)
                self.running = False

            except Exception as e:
                console.print(f"[error]Unexpected error: {e}[/error]")
                console.print("[info]Type /quit to exit or continue asking questions.[/info]")

        # Cleanup
        console.print("\n[info]Cleaning up...[/info]")
        if self.agent:
            await self.agent.close()
        console.print("[success]Goodbye![/success]\n")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

async def main():
    """Main entry point for the interactive CLI."""
    session = InteractiveQASession()
    await session.run()


def run():
    """Synchronous entry point for CLI."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        console.print("\n[info]Session terminated.[/info]")
        sys.exit(0)
    except Exception as e:
        console.print(f"[error]Fatal error: {e}[/error]")
        sys.exit(1)


if __name__ == "__main__":
    run()
