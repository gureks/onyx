"""ASGI middleware isolating Uncode organization ContextVar state per request."""

from starlette.types import ASGIApp, Receive, Scope, Send

from uncode.tenancy.rls import CURRENT_UNCODE_ORG_ID_CONTEXTVAR


class TenantRLSMiddleware:
    """Reset ``CURRENT_UNCODE_ORG_ID_CONTEXTVAR`` before and after every HTTP request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set(None)
        try:
            await self.app(scope, receive, send)
        finally:
            CURRENT_UNCODE_ORG_ID_CONTEXTVAR.set(None)
