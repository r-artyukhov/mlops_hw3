import hmac
import json
import os
from dataclasses import dataclass

from fastapi import HTTPException, Request

from nimbus.settings import ROOT


@dataclass
class Identity:
    user_id: str
    tenant_id: str
    role: str
    space: str = "live"


def secret_matches(actual, name):
    expected = os.getenv(name, "")
    return bool(expected) and hmac.compare_digest(actual or "", expected)


def authenticate(request: Request):
    token = request.headers.get("authorization", "").removeprefix("Bearer ")
    state = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
    for user in state["identities"]:
        if secret_matches(token, "TOKEN_" + user["user_id"].upper()):
            space = request.headers.get("x-test-space", "live")
            if space != "live":
                require_admin(request)
                if not space.startswith("test-") or len(space) > 100:
                    raise HTTPException(400, "Invalid test space")
            return Identity(**user, space=space)
    raise HTTPException(401, "Invalid token")


def require_admin(request: Request):
    if not secret_matches(request.headers.get("x-admin-token"), "ADMIN_TOKEN"):
        raise HTTPException(403, "Admin token required")


def require_internal(request: Request):
    if not secret_matches(request.headers.get("x-internal-token"), "INTERNAL_TOKEN"):
        raise HTTPException(403, "Internal service token required")
