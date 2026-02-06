"""
FastAPI Dependencies for v4 API

This module contains reusable dependencies to extract common patterns from endpoints:
- User authentication and validation
- Team configuration retrieval
- Database access

Usage:
    @app_v4.post("/endpoint")
    async def my_endpoint(user_id: str = Depends(get_current_user_id)):
        # user_id is now available and validated
        ...
"""

import logging
from typing import Annotated, Optional, Tuple

from fastapi import Depends, HTTPException, Request

from auth.auth_utils import get_authenticated_user_details
from common.database.database_base import DatabaseBase
from common.database.database_factory import DatabaseFactory
from common.models.messages_af import TeamConfiguration
from common.utils.event_utils import track_event_if_configured

logger = logging.getLogger(__name__)


async def get_current_user_id(request: Request) -> str:
    """
    Extract and validate user ID from request headers.

    This dependency handles:
    - Extracting authenticated user details from headers
    - Validating user_principal_id exists
    - Tracking events for missing users
    - Raising appropriate HTTP exceptions

    Usage:
        @app_v4.post("/endpoint")
        async def my_endpoint(user_id: str = Depends(get_current_user_id)):
            # user_id is guaranteed to be valid here
            ...

    Raises:
        HTTPException: 401 if user ID is missing or invalid
    """
    authenticated_user = get_authenticated_user_details(request_headers=request.headers)
    user_id = authenticated_user.get("user_principal_id")

    if not user_id:
        track_event_if_configured(
            "UserIdNotFound",
            {"status_code": 401, "detail": "Missing or invalid user information"},
        )
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid user information",
        )

    return user_id


# Type alias for dependency injection
CurrentUserId = Annotated[str, Depends(get_current_user_id)]


async def get_memory_store(user_id: str = Depends(get_current_user_id)) -> DatabaseBase:
    """
    Get the database/memory store for the current user.

    This dependency:
    - Requires a valid user_id (via get_current_user_id)
    - Creates/retrieves the database instance for that user

    Usage:
        @app_v4.post("/endpoint")
        async def my_endpoint(
            user_id: str = Depends(get_current_user_id),
            memory_store: DatabaseBase = Depends(get_memory_store)
        ):
            ...
    """
    return await DatabaseFactory.get_database(user_id=user_id)


# Type alias for dependency injection
MemoryStore = Annotated[DatabaseBase, Depends(get_memory_store)]


async def get_current_team_config(
    user_id: str = Depends(get_current_user_id),
    memory_store: DatabaseBase = Depends(get_memory_store),
) -> TeamConfiguration:
    """
    Get the current team configuration for the user.

    This dependency:
    - Gets the user's current team from memory store
    - Retrieves full team configuration
    - Raises 404 if no team is configured or found

    Usage:
        @app_v4.post("/endpoint")
        async def my_endpoint(
            user_id: str = Depends(get_current_user_id),
            team: TeamConfiguration = Depends(get_current_team_config)
        ):
            # team is guaranteed to exist here
            ...

    Raises:
        HTTPException: 404 if team not found or not configured
    """
    try:
        user_current_team = await memory_store.get_current_team(user_id=user_id)

        if not user_current_team:
            raise HTTPException(
                status_code=404,
                detail="No team configured for user. Please select or upload a team configuration.",
            )

        team_id = user_current_team.team_id
        team = await memory_store.get_team_by_id(team_id=team_id)

        if not team:
            raise HTTPException(
                status_code=404,
                detail=f"Team configuration '{team_id}' not found or access denied",
            )

        return team

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving team configuration: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Error retrieving team configuration: {e}",
        ) from e


# Type alias for dependency injection
CurrentTeamConfig = Annotated[TeamConfiguration, Depends(get_current_team_config)]


async def get_optional_team_config(
    user_id: str = Depends(get_current_user_id),
    memory_store: DatabaseBase = Depends(get_memory_store),
) -> Optional[TeamConfiguration]:
    """
    Get the current team configuration if available, None otherwise.

    Similar to get_current_team_config but doesn't raise if no team exists.
    Useful for endpoints that can operate without a team.

    Usage:
        @app_v4.post("/endpoint")
        async def my_endpoint(
            team: Optional[TeamConfiguration] = Depends(get_optional_team_config)
        ):
            if team:
                # Team is available
                ...
            else:
                # No team configured
                ...
    """
    try:
        user_current_team = await memory_store.get_current_team(user_id=user_id)

        if not user_current_team:
            return None

        team_id = user_current_team.team_id
        return await memory_store.get_team_by_id(team_id=team_id)

    except Exception as e:
        logger.warning(f"Could not retrieve team configuration: {e}")
        return None


# Type alias for dependency injection
OptionalTeamConfig = Annotated[Optional[TeamConfiguration], Depends(get_optional_team_config)]


async def get_user_context(
    user_id: str = Depends(get_current_user_id),
    memory_store: DatabaseBase = Depends(get_memory_store),
    team: TeamConfiguration = Depends(get_current_team_config),
) -> Tuple[str, DatabaseBase, TeamConfiguration]:
    """
    Get the complete user context (user_id, memory_store, team) in one call.

    This is a convenience dependency that bundles the most common required
    context for endpoints that need all three.

    Usage:
        @app_v4.post("/endpoint")
        async def my_endpoint(
            context: Tuple[str, DatabaseBase, TeamConfiguration] = Depends(get_user_context)
        ):
            user_id, memory_store, team = context
            ...

    Or with unpacking:
        @app_v4.post("/endpoint")
        async def my_endpoint(
            user_id: str = Depends(get_current_user_id),
            memory_store: DatabaseBase = Depends(get_memory_store),
            team: TeamConfiguration = Depends(get_current_team_config),
        ):
            ...
    """
    return user_id, memory_store, team


# Type alias for the full context tuple
UserContext = Annotated[
    Tuple[str, DatabaseBase, TeamConfiguration],
    Depends(get_user_context)
]
