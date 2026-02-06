"""
Bot Framework router for MACAE.
Provides the /api/messages endpoint for Azure Bot Framework.
"""

import logging
import os
from typing import Optional

from botbuilder.core import BotFrameworkAdapter, BotFrameworkAdapterSettings
from botbuilder.schema import Activity
from fastapi import APIRouter, Request, Response

from bot.bot_adapter import MACAEBot

logger = logging.getLogger(__name__)

# Bot Framework Adapter Settings
# These come from the Azure Bot resource configuration
SETTINGS = BotFrameworkAdapterSettings(
    app_id=os.environ.get("MicrosoftAppId", ""),
    app_password=os.environ.get("MicrosoftAppPassword", ""),
)

# Create adapter and bot
ADAPTER = BotFrameworkAdapter(SETTINGS)
BOT = MACAEBot()


# Error handler for the adapter
async def on_error(context, error):
    """Handle errors from the bot adapter."""
    logger.error(f"Bot adapter error: {error}", exc_info=True)
    await context.send_activity("Sorry, an error occurred. Please try again.")


ADAPTER.on_turn_error = on_error

# Create router
bot_router = APIRouter()


@bot_router.post("/api/messages")
async def messages(request: Request) -> Response:
    """
    Main endpoint for Azure Bot Framework messages.

    This endpoint receives all messages from Azure Bot channels
    (Teams, Web Chat, etc.) and routes them to the MACAE bot handler.
    """
    # Check content type
    if "application/json" in request.headers.get("Content-Type", ""):
        body = await request.json()
    else:
        return Response(status_code=415)

    # Parse the activity from the request body
    activity = Activity().deserialize(body)

    # Get the authorization header
    auth_header = request.headers.get("Authorization", "")

    try:
        # Process the activity through the adapter
        response = await ADAPTER.process_activity(activity, auth_header, BOT.on_turn)
        if response:
            return Response(
                content=response.body,
                status_code=response.status,
                media_type="application/json",
            )
        return Response(status_code=201)
    except Exception as e:
        logger.error(f"Error processing bot activity: {e}", exc_info=True)
        return Response(status_code=500)


@bot_router.get("/api/messages")
async def messages_get():
    """Health check endpoint for bot."""
    return {"status": "MACAE Bot is running", "endpoint": "/api/messages"}
