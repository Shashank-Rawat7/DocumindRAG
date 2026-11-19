from fastapi import APIRouter, Depends, HTTPException, Request
from app.api.openapi_responses import AUTH_LOGIN, AUTH_PROTECTED, AUTH_REGISTER
from app.core.rate_limit import limiter
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.models.user import User
from app.core.database import get_db
from app.core.security import verify_password, create_access_token
from app.schemas.user import LoginRequest, UserCreate, UserResponse, Token
from app.crud import user as crud

router = APIRouter(prefix="/auth")


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=201,
    responses=AUTH_REGISTER,
)
@limiter.limit("5/minute")
def register(
    request: Request,
    data: UserCreate,
    db: Session = Depends(get_db)
):
    existing = crud.get_user_by_email(db, data.email)
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")

    user = crud.create_user(db, data)
    if user is None:
        raise HTTPException(status_code=400, detail="Email already registered")
    return user


@router.post("/login", response_model=Token, responses=AUTH_LOGIN)
@limiter.limit("5/minute")
def login(
    request: Request,
    credentials: LoginRequest,
    db: Session = Depends(get_db)
):
    user = crud.get_user_by_email(db, credentials.email)
    if not user or not verify_password(credentials.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Incorrect email or password")

    token = create_access_token(data={"sub": user.email})
    return Token(access_token=token, token_type="bearer")

@router.delete("/me", status_code=204, responses=AUTH_PROTECTED)
def delete_me(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    crud.delete_user(db, current_user)