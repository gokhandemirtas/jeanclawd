"""API key authentication for the jeanclawd HTTP/WS server.

Validates `Authorization: Bearer <key>` on every request.
WebSocket upgrade fallback: `?token=<key>` query parameter.
Admin operations require the `ADMIN_KEY` environment variable.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import string
from datetime import datetime

from aiohttp import web

_KEY_ALPHABET = string.ascii_letters + string.digits
_KEY_PREFIX = "jc_"
_KEY_BODY_LEN = 40


def _generate_key() -> str:
	body = "".join(secrets.choice(_KEY_ALPHABET) for _ in range(_KEY_BODY_LEN))
	return f"{_KEY_PREFIX}{body}"


def _hash_key(raw: str) -> str:
	return hashlib.sha256(raw.encode()).hexdigest()


def _constant_eq(a: str, b: str) -> bool:
	return hmac.compare_digest(a, b)


def _extract_bearer(request: web.Request) -> str | None:
	"""Return the raw key from Authorization header or ?token= query param."""
	auth = request.headers.get("Authorization", "")
	if auth.lower().startswith("bearer "):
		return auth[7:].strip()
	token = request.rel_url.query.get("token")
	return token or None


async def require_user(request: web.Request) -> str:
	"""Validate user key; return user_id. Raise 401 on failure."""
	from db.schemas import APIKey

	raw = _extract_bearer(request)
	if not raw:
		raise web.HTTPUnauthorized(
			content_type="application/json",
			text='{"error":"unauthorized","detail":"missing API key"}',
		)
	key_hash = _hash_key(raw)
	record = await APIKey.find_one(APIKey.key_hash == key_hash)
	if not record:
		raise web.HTTPUnauthorized(
			content_type="application/json",
			text='{"error":"unauthorized","detail":"invalid API key"}',
		)
	record.last_used_at = datetime.now()
	await record.save()
	return record.user_id


async def require_admin(request: web.Request) -> None:
	"""Validate admin key. Raise 401/403 on failure."""
	admin_key = os.environ.get("ADMIN_KEY", "")
	if not admin_key:
		raise web.HTTPForbidden(
			content_type="application/json",
			text='{"error":"forbidden","detail":"admin key not configured"}',
		)
	raw = _extract_bearer(request)
	if not raw:
		raise web.HTTPUnauthorized(
			content_type="application/json",
			text='{"error":"unauthorized","detail":"missing API key"}',
		)
	if not _constant_eq(raw, admin_key):
		raise web.HTTPForbidden(
			content_type="application/json",
			text='{"error":"forbidden","detail":"admin key required"}',
		)


async def create_user(name: str, email: str) -> dict:
	"""Insert a new User document. Raises ValueError if email already exists."""
	from db.schemas import User

	existing = await User.find_one(User.email == email)
	if existing:
		raise ValueError(f"user with email {email!r} already exists")
	user = User(name=name, email=email)
	await user.insert()
	return {"user_id": str(user.id), "name": user.name, "email": user.email}


async def create_api_key(user_id: str, label: str) -> dict:
	"""Generate a new API key for user_id. Returns the raw key (shown once)."""
	from db.schemas import APIKey, User
	from beanie import PydanticObjectId

	user = await User.get(PydanticObjectId(user_id))
	if not user:
		raise ValueError(f"user {user_id!r} not found")

	raw = _generate_key()
	key_hash = _hash_key(raw)
	key_prefix = raw[:12]  # "jc_" + first 9 chars of body

	record = APIKey(
		user_id=user_id,
		label=label,
		key_hash=key_hash,
		key_prefix=key_prefix,
	)
	await record.insert()
	return {
		"key_id": str(record.id),
		"label": label,
		"key": raw,  # only time the raw value is returned
	}


async def list_keys(user_id: str) -> list[dict]:
	from db.schemas import APIKey

	keys = await APIKey.find(APIKey.user_id == user_id).to_list()
	return [
		{
			"key_id": str(k.id),
			"label": k.label,
			"key_prefix": k.key_prefix,
			"created_at": k.created_at.isoformat(),
			"last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
		}
		for k in keys
	]


async def delete_key(key_id: str) -> bool:
	from db.schemas import APIKey
	from beanie import PydanticObjectId

	record = await APIKey.get(PydanticObjectId(key_id))
	if not record:
		return False
	await record.delete()
	return True
