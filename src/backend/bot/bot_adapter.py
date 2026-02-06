"""
Bot Framework Adapter for MACAE.
Bridges Azure Bot Framework messages to MACAE orchestration.
"""

import logging
import uuid
from typing import Optional

from botbuilder.core import ActivityHandler, TurnContext
from botbuilder.schema import Activity, ActivityTypes

from common.config.app_config import config
from common.database.database_factory import DatabaseFactory
from common.models.messages_af import InputTask, Plan, PlanStatus
from common.utils.utils_af import rai_success
from v4.orchestration.orchestration_manager import OrchestrationManager

logger = logging.getLogger(__name__)


class MACAEBot(ActivityHandler):
    """
    Bot handler that bridges Azure Bot Framework to MACAE multi-agent system.

    For simple queries, responds directly using Azure OpenAI.
    For complex workflows, submits to MACAE orchestration and provides status.
    """

    def __init__(self):
        super().__init__()
        self.frontend_url = "https://app-macaeprodyijtg.azurewebsites.net"

    async def on_message_activity(self, turn_context: TurnContext):
        """Handle incoming messages from Bot Framework."""
        user_message = turn_context.activity.text
        user_id = self._get_user_id(turn_context)

        logger.info(f"Bot received message from user {user_id}: {user_message[:100]}...")

        try:
            # Send typing indicator
            await turn_context.send_activity(Activity(type=ActivityTypes.typing))

            # Initialize database and get team
            memory_store = await DatabaseFactory.get_database(user_id=user_id)
            user_current_team = await memory_store.get_current_team(user_id=user_id)

            if not user_current_team:
                await turn_context.send_activity(
                    f"👋 Welcome to MACAE! No team is configured yet.\n\n"
                    f"Please visit the MACAE frontend to set up your agent team:\n"
                    f"🔗 {self.frontend_url}"
                )
                return

            team = await memory_store.get_team_by_id(team_id=user_current_team.team_id)
            if not team:
                await turn_context.send_activity(
                    f"⚠️ Team configuration not found. Please reconfigure at:\n"
                    f"🔗 {self.frontend_url}"
                )
                return

            # RAI validation
            if not await rai_success(user_message, team, memory_store):
                await turn_context.send_activity(
                    "⚠️ Your request contains content that doesn't meet our safety guidelines. "
                    "Please try rephrasing your request."
                )
                return

            # Create plan and start orchestration
            session_id = str(uuid.uuid4())
            plan_id = str(uuid.uuid4())

            plan = Plan(
                id=plan_id,
                plan_id=plan_id,
                user_id=user_id,
                session_id=session_id,
                team_id=user_current_team.team_id,
                initial_goal=user_message,
                overall_status=PlanStatus.in_progress,
            )
            await memory_store.add_plan(plan)

            # Send acknowledgment
            await turn_context.send_activity(
                f"🚀 **Task Received!**\n\n"
                f"Your request has been submitted to the **{team.name}** agent team.\n\n"
                f"**Session ID:** `{session_id[:8]}...`\n\n"
                f"📊 For real-time updates and full interaction, visit:\n"
                f"🔗 {self.frontend_url}\n\n"
                f"_The agents are now working on your request..._"
            )

            # Start orchestration in background
            input_task = InputTask(
                session_id=session_id,
                description=user_message,
            )

            # Run orchestration (this runs in background on the server)
            orchestration_manager = OrchestrationManager()
            await orchestration_manager.run_orchestration(user_id, input_task)

            # Send completion notification
            # Note: In a production system, you'd want to track the result
            # and send it back when complete. For now, we direct to frontend.
            await turn_context.send_activity(
                f"✅ **Task Processing Complete**\n\n"
                f"The agent team has finished processing your request.\n\n"
                f"View detailed results at:\n"
                f"🔗 {self.frontend_url}"
            )

        except Exception as e:
            logger.error(f"Error processing bot message: {e}", exc_info=True)
            await turn_context.send_activity(
                f"❌ An error occurred while processing your request.\n\n"
                f"Error: {str(e)[:200]}\n\n"
                f"Please try again or use the web interface:\n"
                f"🔗 {self.frontend_url}"
            )

    async def on_members_added_activity(self, members_added, turn_context: TurnContext):
        """Welcome new users to the bot."""
        for member in members_added:
            if member.id != turn_context.activity.recipient.id:
                await turn_context.send_activity(
                    f"👋 **Welcome to MACAE - Multi-Agent Custom Automation Engine!**\n\n"
                    f"I can help you with:\n"
                    f"• 📋 Contract compliance review\n"
                    f"• 📄 RFP analysis\n"
                    f"• 👥 HR onboarding workflows\n"
                    f"• 📊 Marketing automation\n"
                    f"• 🛒 Retail customer service\n\n"
                    f"Simply type your request and I'll route it to the appropriate agent team.\n\n"
                    f"For the full experience with real-time updates, visit:\n"
                    f"🔗 {self.frontend_url}"
                )

    def _get_user_id(self, turn_context: TurnContext) -> str:
        """Extract or generate a user ID from the turn context."""
        # Try to get user ID from activity
        if turn_context.activity.from_property and turn_context.activity.from_property.id:
            # Hash the channel user ID to create a consistent GUID-like ID
            channel_user_id = turn_context.activity.from_property.id
            # Use a deterministic UUID based on the channel user ID
            return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"macae-bot-{channel_user_id}"))

        # Fallback to a default user ID
        return "00000000-0000-0000-0000-000000000000"
