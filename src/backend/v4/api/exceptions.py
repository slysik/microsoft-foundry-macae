"""
Custom Exceptions for v4 API

This module defines custom exception classes for consistent error handling
across the application. Each exception maps to an appropriate HTTP status code
and provides structured error responses.

Usage:
    from v4.api.exceptions import TeamNotFoundError, RAIValidationError

    raise TeamNotFoundError(team_id="team-123")
    raise RAIValidationError(content_type="user_input")
"""

from typing import Any, Dict, List, Optional


class MACEException(Exception):
    """
    Base exception class for Multi-Agent Custom Automation Engine.

    All custom exceptions should inherit from this class to ensure
    consistent error handling and response formatting.
    """

    status_code: int = 500
    error_type: str = "INTERNAL_ERROR"
    message: str = "An unexpected error occurred"

    def __init__(
        self,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        self.message = message or self.message
        self.details = details or {}
        super().__init__(self.message)

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to a dictionary for API responses."""
        response = {
            "error_type": self.error_type,
            "message": self.message,
        }
        if self.details:
            response["details"] = self.details
        return response


# =============================================================================
# Authentication & Authorization Errors (4xx)
# =============================================================================


class AuthenticationError(MACEException):
    """User authentication failed or credentials missing."""

    status_code = 401
    error_type = "AUTHENTICATION_ERROR"
    message = "Authentication required"


class UserNotFoundError(MACEException):
    """User ID not found or invalid in request."""

    status_code = 401
    error_type = "USER_NOT_FOUND"
    message = "Missing or invalid user information"


class AuthorizationError(MACEException):
    """User lacks permission to perform the requested action."""

    status_code = 403
    error_type = "AUTHORIZATION_ERROR"
    message = "You don't have permission to perform this action"


# =============================================================================
# Resource Not Found Errors (404)
# =============================================================================


class TeamNotFoundError(MACEException):
    """Team configuration not found or user doesn't have access."""

    status_code = 404
    error_type = "TEAM_NOT_FOUND"
    message = "Team configuration not found or access denied"

    def __init__(self, team_id: Optional[str] = None, **kwargs):
        message = kwargs.get("message")
        if not message and team_id:
            message = f"Team configuration '{team_id}' not found or access denied"
        super().__init__(message=message, details={"team_id": team_id})


class PlanNotFoundError(MACEException):
    """Plan not found in the system."""

    status_code = 404
    error_type = "PLAN_NOT_FOUND"
    message = "Plan not found"

    def __init__(self, plan_id: Optional[str] = None, **kwargs):
        message = kwargs.get("message")
        if not message and plan_id:
            message = f"Plan '{plan_id}' not found"
        super().__init__(message=message, details={"plan_id": plan_id})


class AgentNotFoundError(MACEException):
    """Agent not found in the system."""

    status_code = 404
    error_type = "AGENT_NOT_FOUND"
    message = "Agent not found"

    def __init__(self, agent_id: Optional[str] = None, **kwargs):
        message = kwargs.get("message")
        if not message and agent_id:
            message = f"Agent '{agent_id}' not found"
        super().__init__(message=message, details={"agent_id": agent_id})


class OrchestrationNotFoundError(MACEException):
    """Orchestration workflow not found for user."""

    status_code = 404
    error_type = "ORCHESTRATION_NOT_FOUND"
    message = "No active orchestration found for user"

    def __init__(self, user_id: Optional[str] = None, **kwargs):
        message = kwargs.get("message")
        if not message and user_id:
            message = f"No active orchestration found for user '{user_id}'"
        super().__init__(message=message, details={"user_id": user_id})


# =============================================================================
# Validation Errors (400)
# =============================================================================


class ValidationError(MACEException):
    """Generic validation error for invalid input."""

    status_code = 400
    error_type = "VALIDATION_ERROR"
    message = "Invalid input provided"


class RAIValidationError(MACEException):
    """Content failed Responsible AI safety check."""

    status_code = 400
    error_type = "RAI_VALIDATION_FAILED"
    message = "Content Safety Check Failed"

    def __init__(
        self,
        content_type: str = "request",
        suggestions: Optional[List[str]] = None,
        **kwargs,
    ):
        default_suggestions = [
            "Rephrase the input to remove sensitive terms.",
            "Avoid personal information in your queries.",
            "Try a more general question.",
        ]

        details = {
            "content_type": content_type,
            "description": (
                f"Your {content_type} contains content that doesn't meet our safety guidelines. "
                "This includes potentially harmful, biased, or inappropriate content."
            ),
            "suggestions": suggestions or default_suggestions,
            "user_action": "Please revise your request and try again",
        }

        super().__init__(
            message=kwargs.get("message", self.message),
            details=details,
        )


class TeamConfigValidationError(MACEException):
    """Team configuration validation failed."""

    status_code = 400
    error_type = "TEAM_CONFIG_VALIDATION_ERROR"
    message = "Team configuration is invalid"

    def __init__(
        self,
        validation_errors: Optional[List[str]] = None,
        **kwargs,
    ):
        details = {"validation_errors": validation_errors or []}
        super().__init__(
            message=kwargs.get("message", self.message),
            details=details,
        )


class InvalidModelError(MACEException):
    """Specified model deployment is invalid or not available."""

    status_code = 400
    error_type = "INVALID_MODEL"
    message = "Invalid or unavailable model deployment"

    def __init__(
        self,
        model_name: Optional[str] = None,
        available_models: Optional[List[str]] = None,
        **kwargs,
    ):
        details = {
            "model_name": model_name,
            "available_models": available_models or [],
        }
        message = kwargs.get("message")
        if not message and model_name:
            message = f"Model deployment '{model_name}' is invalid or not available"
        super().__init__(message=message, details=details)


class InvalidSearchIndexError(MACEException):
    """Specified search index is invalid or not available."""

    status_code = 400
    error_type = "INVALID_SEARCH_INDEX"
    message = "Invalid or unavailable search index"

    def __init__(
        self,
        index_name: Optional[str] = None,
        available_indexes: Optional[List[str]] = None,
        **kwargs,
    ):
        details = {
            "index_name": index_name,
            "available_indexes": available_indexes or [],
        }
        message = kwargs.get("message")
        if not message and index_name:
            message = f"Search index '{index_name}' is invalid or not available"
        super().__init__(message=message, details=details)


# =============================================================================
# Operation Errors (409, 422)
# =============================================================================


class OrchestrationStateError(MACEException):
    """Orchestration is in an invalid state for the requested operation."""

    status_code = 409
    error_type = "ORCHESTRATION_STATE_ERROR"
    message = "Orchestration is not in a valid state for this operation"

    def __init__(
        self,
        current_state: Optional[str] = None,
        required_state: Optional[str] = None,
        **kwargs,
    ):
        details = {
            "current_state": current_state,
            "required_state": required_state,
        }
        super().__init__(
            message=kwargs.get("message", self.message),
            details=details,
        )


class PlanExecutionError(MACEException):
    """Error during plan execution."""

    status_code = 500
    error_type = "PLAN_EXECUTION_ERROR"
    message = "An error occurred during plan execution"

    def __init__(
        self,
        plan_id: Optional[str] = None,
        step_id: Optional[str] = None,
        **kwargs,
    ):
        details = {"plan_id": plan_id, "step_id": step_id}
        super().__init__(
            message=kwargs.get("message", self.message),
            details=details,
        )


# =============================================================================
# External Service Errors (502, 503)
# =============================================================================


class AzureServiceError(MACEException):
    """Error communicating with Azure services."""

    status_code = 502
    error_type = "AZURE_SERVICE_ERROR"
    message = "Error communicating with Azure services"

    def __init__(
        self,
        service_name: Optional[str] = None,
        **kwargs,
    ):
        details = {"service_name": service_name}
        message = kwargs.get("message")
        if not message and service_name:
            message = f"Error communicating with Azure {service_name}"
        super().__init__(message=message, details=details)


class AgentExecutionError(MACEException):
    """Error during agent execution."""

    status_code = 500
    error_type = "AGENT_EXECUTION_ERROR"
    message = "An error occurred during agent execution"

    def __init__(
        self,
        agent_name: Optional[str] = None,
        **kwargs,
    ):
        details = {"agent_name": agent_name}
        message = kwargs.get("message")
        if not message and agent_name:
            message = f"Error executing agent '{agent_name}'"
        super().__init__(message=message, details=details)


# =============================================================================
# Exception Handler Registration
# =============================================================================


def register_exception_handlers(app):
    """
    Register exception handlers with a FastAPI application.

    Usage:
        from v4.api.exceptions import register_exception_handlers

        app = FastAPI()
        register_exception_handlers(app)
    """
    from fastapi import Request
    from fastapi.responses import JSONResponse

    @app.exception_handler(MACEException)
    async def mace_exception_handler(request: Request, exc: MACEException):
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_dict(),
        )

    return app
