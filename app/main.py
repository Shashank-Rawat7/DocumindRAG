from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler
from app.core.rate_limit import limiter
from app.core.security_headers import SecurityHeadersMiddleware
from app.core.error_handlers import unhandled_exception_handler
from app.core.openapi_contract import install_openapi_contract
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

from fastapi.middleware.cors import CORSMiddleware

from fastapi import FastAPI
from app.api import health, documents, auth, indexing, conversations, chat
from app.core.middleware import RequestLoggingMiddleware
from app.models import chat_request, chat_request_attempt, chunk, conversation, document, message, message_citation, user
from app.core.config import settings 

app = FastAPI(title=settings.app_name)
install_openapi_contract(app)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_exception_handler(Exception, unhandled_exception_handler)

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1", tags=["health"])
app.include_router(auth.router, prefix="/api/v1", tags=["auth"])
app.include_router(documents.router, prefix="/api/v1", tags=["documents"])
app.include_router(indexing.router, prefix="/api/v1", tags=["indexing"])
app.include_router(conversations.router, prefix="/api/v1", tags=["conversations"])
app.include_router(chat.router, prefix="/api/v1", tags=["chat"])
