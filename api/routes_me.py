"""GET /api/me: who the signed-in user is."""

from fastapi import APIRouter, Depends

from api.deps import current_user
from api.schemas import Me
from core.auth import User

router = APIRouter()


@router.get("/api/me", response_model=Me)
def me(user: User = Depends(current_user)) -> Me:
    return Me(username=user.username, role=user.role)
