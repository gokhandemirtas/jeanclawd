"""Generates the OpenAPI 3.0 spec at runtime from the skills registry and API models."""

from api.models import (
	ErrorResponse,
	NoteModel,
	NotesResponse,
	QueryRequest,
	QueryResponse,
	ReminderModel,
	RemindersResponse,
	VoiceResponse,
)


def _error_response(example: str) -> dict:
	return {
		"description": "Bad request",
		"content": {
			"application/json": {
				"schema": {"$ref": "#/components/schemas/ErrorResponse"},
				"example": {"error": example},
			}
		},
	}


def build_spec() -> dict:
	from skills.registry import SKILLS

	intent_enum = [s.id for s in SKILLS if s.routable]
	skills_table = "\n".join(f"- **{s.id}**: {s.description}" for s in SKILLS)

	schemas = {
		"QueryRequest": QueryRequest.model_json_schema(),
		"QueryResponse": QueryResponse.model_json_schema(),
		"VoiceResponse": VoiceResponse.model_json_schema(),
		"NoteModel": NoteModel.model_json_schema(),
		"NotesResponse": NotesResponse.model_json_schema(),
		"ReminderModel": ReminderModel.model_json_schema(),
		"RemindersResponse": RemindersResponse.model_json_schema(),
		"ErrorResponse": ErrorResponse.model_json_schema(),
		"Intent": {
			"type": "string",
			"enum": intent_enum,
			"description": "Classified intent derived from the skills registry at runtime.",
		},
		"PersonaItem": {
			"type": "object",
			"properties": {
				"id": {"type": "string"},
				"name": {"type": "string"},
				"voice_id": {"type": "string"},
			},
			"required": ["id", "name", "voice_id"],
		},
		"SessionItem": {
			"type": "object",
			"properties": {
				"session_id": {"type": "string", "format": "uuid"},
				"title": {"type": "string", "nullable": True},
				"summary": {"type": "string", "nullable": True},
				"created_at": {"type": "string", "format": "date-time"},
				"last_active_at": {"type": "string", "format": "date-time"},
				"status": {"type": "string", "enum": ["active", "closed"]},
			},
			"required": ["session_id", "created_at", "last_active_at", "status"],
		},
		"PlanItem": {
			"type": "object",
			"properties": {
				"id": {"type": "string"},
				"ask": {"type": "string"},
				"plan": {"type": "string"},
				"created_at": {"type": "string", "format": "date-time"},
			},
			"required": ["id", "ask", "plan", "created_at"],
		},
		"ResearchItem": {
			"type": "object",
			"properties": {
				"id": {"type": "string", "nullable": True, "description": "Slug filename; null when pending"},
				"title": {"type": "string"},
				"created_at": {"type": "string", "format": "date-time", "nullable": True},
				"pending": {"type": "boolean", "description": "True when research is still in progress"},
			},
			"required": ["id", "title", "created_at"],
		},
		"UserItem": {
			"type": "object",
			"properties": {
				"user_id": {"type": "string"},
				"name": {"type": "string"},
				"email": {"type": "string", "format": "email"},
			},
			"required": ["user_id", "name", "email"],
		},
		"APIKeyItem": {
			"type": "object",
			"properties": {
				"key_id": {"type": "string"},
				"label": {"type": "string"},
				"key_prefix": {"type": "string", "description": "First 12 chars of the key for identification"},
				"created_at": {"type": "string", "format": "date-time"},
				"last_used_at": {"type": "string", "format": "date-time", "nullable": True},
			},
			"required": ["key_id", "label", "key_prefix", "created_at"],
		},
		"NewKeyResponse": {
			"type": "object",
			"properties": {
				"key_id": {"type": "string"},
				"label": {"type": "string"},
				"key": {"type": "string", "description": "Raw API key — shown once, store immediately"},
			},
			"required": ["key_id", "label", "key"],
		},
	}

	return {
		"openapi": "3.0.0",
		"info": {
			"title": "jeanclawd API",
			"version": "1.0.0",
			"description": (
				"Personal AI assistant API. All intelligence runs server-side.\n\n"
				"## Available Skills\n\n"
				f"{skills_table}\n\n"
				"## Authentication\n\n"
				"All endpoints (except `/health`, `/openapi.json`, `/docs`) require an API key.\n\n"
				"Pass the key in the `Authorization` header:\n\n"
				"```\nAuthorization: Bearer <api_key>\n```\n\n"
				"For WebSocket upgrades that cannot set custom headers, use the `?token=<api_key>` query parameter.\n\n"
				"Keys are prefixed `jc_`. Admin operations use the server's `ADMIN_KEY` environment variable."
			),
		},
		"paths": {
			"/health": {
				"get": {
					"summary": "Health check",
					"responses": {
						"200": {
							"description": "Server is up",
							"content": {
								"application/json": {
									"schema": {"type": "object", "properties": {"status": {"type": "string"}}},
									"example": {"status": "ok"},
								}
							},
						}
					},
				}
			},
			"/query": {
				"post": {
					"summary": "Send a text query",
					"description": (
						"Runs the query through the intent classifier and returns the skill response. "
						f"Valid intents: {', '.join(intent_enum)}"
					),
					"requestBody": {
						"required": True,
						"content": {
							"application/json": {
								"schema": {"$ref": "#/components/schemas/QueryRequest"},
								"example": {"query": "What's the weather like today?"},
							}
						},
					},
					"responses": {
						"200": {
							"description": "Successful response",
							"content": {
								"application/json": {
									"schema": {"$ref": "#/components/schemas/QueryResponse"},
									"example": {"response": "It's 14°C and overcast in London."},
								}
							},
						},
						"400": _error_response("query field is missing or empty"),
						"503": _error_response("agent not ready"),
					},
				}
			},
			"/query/ws": {
				"get": {
					"summary": "Streaming text query (WebSocket)",
					"description": (
						"Upgrade to WebSocket. Send a single JSON frame:\n"
						"`{\"query\": \"...\", \"image\": \"<base64 optional>\", "
						"\"mode\": \"conversation|creative|plan\", "
						"\"reply_length\": \"brief|standard|detailed\", "
						"\"intent\": \"<cta_hint optional>\"}`\n\n"
						"`intent` is an optional CTA hint from the mobile client (e.g. `plan_meal`, "
						"`deep_dive`, `plan_journey`, `summarize`). It biases routing and shapes the "
						"response without hard-mapping to a skill — the LLM interprets it as natural "
						"language guidance.\n\n"
						"Server streams frames:\n"
						"- `{\"stage\": \"status\", \"operation\": \"<INTENT_ENUM>\"}` — routing decision; "
						"enum values: CHAT HOME_CONTROL WEATHER FINANCE_STOCKS TRANSPORTATION REMINDER "
						"NEWSFEED INFORMATION_QUERY NOTES SEARCH SEAR SPOTIFY PLANNER NUTRITION "
						"INTROSPECTION VISION URL_FETCH (emitted when a URL is detected and the page is being fetched) "
						"COMPACTING (emitted when the fetched page exceeds URL_CONTENT_MAX_CHARS and is being "
						"summarised before injection; configurable via env var, default 5000 chars)\n"
						"- `{\"stage\": \"text_chunk\", \"text\": \"...\"}` — partial token\n"
						"- `{\"stage\": \"done\", \"text\": \"...\"}` — final answer; for deep research queries this is an acknowledgement only — the actual report arrives via `research.completed` on `/events/ws`\n"
						"- `{\"stage\": \"error\", \"error\": \"...\"}` — failure"
					),
					"responses": {"101": {"description": "Switching Protocols"}},
				}
			},
			"/voice": {
				"post": {
					"summary": "Submit a voice job (async)",
					"description": (
						"Accepts a recorded audio file. Returns a job ID immediately (202). "
						"Poll `GET /voice/{job_id}` for the result."
					),
					"requestBody": {
						"required": True,
						"content": {
							"multipart/form-data": {
								"schema": {
									"type": "object",
									"required": ["audio"],
									"properties": {
										"audio": {
											"type": "string",
											"format": "binary",
											"description": "Recorded audio file (wav or m4a)",
										}
									},
								}
							}
						},
					},
					"responses": {
						"202": {
							"description": "Job accepted",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"job_id": {"type": "string"},
											"status": {"type": "string", "enum": ["pending"]},
										},
									},
									"example": {"job_id": "abc123", "status": "pending"},
								}
							},
						},
						"400": _error_response("audio field is missing"),
					},
				}
			},
			"/voice/{job_id}": {
				"get": {
					"summary": "Poll voice job result",
					"parameters": [{"name": "job_id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"responses": {
						"200": {
							"description": "Job complete",
							"content": {
								"application/json": {
									"schema": {"$ref": "#/components/schemas/VoiceResponse"},
									"example": {
										"status": "done",
										"transcription": "What is the weather today?",
										"text": "It's 14°C and overcast.",
										"audio": "<base64 WAV>",
									},
								}
							},
						},
						"202": {
							"description": "Still processing",
							"content": {
								"application/json": {
									"example": {"status": "pending"},
								}
							},
						},
						"404": _error_response("job not found"),
						"422": _error_response("pipeline failed"),
					},
				},
				"delete": {
					"summary": "Cancel a pending voice job",
					"parameters": [{"name": "job_id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"responses": {
						"200": {
							"description": "Cancellation requested",
							"content": {
								"application/json": {
									"example": {"job_id": "abc123", "status": "cancelling"},
								}
							},
						},
						"404": _error_response("job not found"),
						"409": _error_response("job already done or cancelled"),
					},
				},
			},
			"/voice/ws": {
				"get": {
					"summary": "Streaming voice round-trip (WebSocket)",
					"description": (
						"Upgrade to WebSocket. Send a single binary audio frame within 10 seconds.\n\n"
						"Server streams frames:\n"
						"- `{\"stage\": \"transcribed\", \"text\": \"...\"}` — STT result\n"
						"- `{\"stage\": \"text_chunk\", \"text\": \"...\"}` — partial LLM token\n"
						"- `{\"stage\": \"done\", \"text\": \"...\", \"audio\": \"<base64 WAV>\"}` — final answer\n"
						"- `{\"stage\": \"error\", \"error\": \"...\"}` — failure"
					),
					"parameters": [
						{
							"name": "voice_id",
							"in": "query",
							"required": False,
							"schema": {"type": "string"},
							"description": "Override the active voice for this request",
						}
					],
					"responses": {"101": {"description": "Switching Protocols"}},
				}
			},
			"/vision": {
				"post": {
					"summary": "Describe an image",
					"description": "Runs the vision model on the uploaded image and injects the description into conversation context.",
					"requestBody": {
						"required": True,
						"content": {
							"multipart/form-data": {
								"schema": {
									"type": "object",
									"required": ["image"],
									"properties": {
										"image": {"type": "string", "format": "binary"},
										"prompt": {"type": "string", "description": "Custom description prompt"},
									},
								}
							}
						},
					},
					"responses": {
						"200": {
							"description": "Image description",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"description": {"type": "string"},
											"context_injected": {"type": "boolean"},
										},
									},
									"example": {"description": "A tabby cat sitting on a windowsill.", "context_injected": True},
								}
							},
						},
						"400": _error_response("image field is required"),
						"503": _error_response("vision model not configured"),
					},
				}
			},
			"/tts/voices": {
				"get": {
					"summary": "List available TTS voices",
					"responses": {
						"200": {
							"description": "Voice list",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"voices": {"type": "array", "items": {"type": "string"}},
											"default": {"type": "string"},
										},
									},
									"example": {
										"voices": ["thomas", "james", "sophia", "emma"],
										"default": "thomas",
									},
								}
							},
						}
					},
				}
			},
			"/personas": {
				"get": {
					"summary": "List available personas",
					"responses": {
						"200": {
							"description": "Persona list",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"personas": {
												"type": "array",
												"items": {"$ref": "#/components/schemas/PersonaItem"},
											}
										},
									},
									"example": {
										"personas": [
											{"id": "jean", "name": "Jean", "voice_id": "thomas"},
											{"id": "kimi", "name": "Kimi", "voice_id": "emma"},
										]
									},
								}
							},
						}
					},
				}
			},
			"/persona": {
				"get": {
					"summary": "Get active persona",
					"responses": {
						"200": {
							"description": "Current persona",
							"content": {
								"application/json": {
									"schema": {"$ref": "#/components/schemas/PersonaItem"},
									"example": {"persona": "jean", "name": "Jean", "voice_id": "thomas"},
								}
							},
						}
					},
				},
				"post": {
					"summary": "Set active persona",
					"requestBody": {
						"required": True,
						"content": {
							"application/json": {
								"schema": {
									"type": "object",
									"required": ["persona"],
									"properties": {"persona": {"type": "string"}},
								},
								"example": {"persona": "jean"},
							}
						},
					},
					"responses": {
						"200": {
							"description": "Persona updated",
							"content": {
								"application/json": {
									"schema": {"$ref": "#/components/schemas/PersonaItem"},
									"example": {"persona": "jean", "name": "Jean", "voice_id": "thomas"},
								}
							},
						},
						"400": _error_response("unknown persona 'xyz'"),
					},
				},
			},
			"/persona/voice": {
				"post": {
					"summary": "Set active voice",
					"requestBody": {
						"required": True,
						"content": {
							"application/json": {
								"schema": {
									"type": "object",
									"required": ["voice_id"],
									"properties": {"voice_id": {"type": "string"}},
								},
								"example": {"voice_id": "sophia"},
							}
						},
					},
					"responses": {
						"200": {
							"description": "Voice updated",
							"content": {
								"application/json": {
									"example": {"voice_id": "sophia"},
								}
							},
						},
						"400": _error_response("unknown voice 'xyz'"),
					},
				}
			},
			"/plans": {
				"get": {
					"summary": "List saved plans",
					"responses": {
						"200": {
							"description": "Plan list",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"plans": {
												"type": "array",
												"items": {"$ref": "#/components/schemas/PlanItem"},
											}
										},
									}
								}
							},
						}
					},
				}
			},
			"/plans/{id}": {
				"delete": {
					"summary": "Delete a plan",
					"parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"responses": {
						"200": {"description": "Deleted", "content": {"application/json": {"example": {"deleted": True}}}},
						"404": _error_response("plan not found"),
					},
				}
			},
			"/notes": {
				"get": {
					"summary": "List all notes",
					"description": "Returns all saved notes, newest first.",
					"responses": {
						"200": {
							"description": "Note list",
							"content": {
								"application/json": {
									"schema": {"$ref": "#/components/schemas/NotesResponse"}
								}
							},
						}
					},
				}
			},
			"/notes/{id}": {
				"delete": {
					"summary": "Delete a note",
					"parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"responses": {
						"200": {"description": "Deleted", "content": {"application/json": {"example": {"deleted": True}}}},
						"404": _error_response("note not found"),
					},
				}
			},
			"/reminders": {
				"get": {
					"summary": "List reminders",
					"description": "Returns reminders sorted by datetime ascending. Excludes completed by default.",
					"parameters": [
						{
							"name": "include_completed",
							"in": "query",
							"required": False,
							"schema": {"type": "boolean", "default": False},
						}
					],
					"responses": {
						"200": {
							"description": "Reminder list",
							"content": {
								"application/json": {
									"schema": {"$ref": "#/components/schemas/RemindersResponse"}
								}
							},
						}
					},
				}
			},
			"/reminders/{id}": {
				"delete": {
					"summary": "Delete a reminder",
					"parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"responses": {
						"200": {"description": "Deleted", "content": {"application/json": {"example": {"deleted": True}}}},
						"404": _error_response("reminder not found"),
					},
				}
			},
			"/sessions": {
				"get": {
					"summary": "List sessions",
					"parameters": [
						{
							"name": "limit",
							"in": "query",
							"required": False,
							"schema": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
						}
					],
					"responses": {
						"200": {
							"description": "Session list",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"sessions": {
												"type": "array",
												"items": {"$ref": "#/components/schemas/SessionItem"},
											}
										},
									}
								}
							},
						}
					},
				},
				"post": {
					"summary": "Create a session",
					"requestBody": {
						"required": False,
						"content": {
							"application/json": {
								"schema": {
									"type": "object",
									"properties": {"title": {"type": "string"}},
								},
								"example": {"title": "Morning briefing"},
							}
						},
					},
					"responses": {
						"201": {
							"description": "Session created",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {"session_id": {"type": "string", "format": "uuid"}},
									},
									"example": {"session_id": "550e8400-e29b-41d4-a716-446655440000"},
								}
							},
						}
					},
				},
			},
			"/sessions/{session_id}/resume": {
				"post": {
					"summary": "Resume a session",
					"parameters": [{"name": "session_id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"responses": {
						"200": {
							"description": "Session resumed",
							"content": {
								"application/json": {
									"example": {"session_id": "550e8400-e29b-41d4-a716-446655440000", "resumed": True},
								}
							},
						},
						"404": _error_response("session not found"),
					},
				}
			},
			"/sessions/{session_id}/close": {
				"post": {
					"summary": "Close a session",
					"parameters": [{"name": "session_id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"responses": {
						"200": {
							"description": "Session closed",
							"content": {
								"application/json": {
									"example": {"closed": True},
								}
							},
						},
						"400": _error_response("invalid session ID"),
					},
				}
			},
			"/sessions/{session_id}": {
				"delete": {
					"summary": "Delete a session",
					"parameters": [{"name": "session_id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"responses": {
						"200": {
							"description": "Session deleted",
							"content": {"application/json": {"example": {"deleted": True}}},
						},
						"404": _error_response("session not found"),
					},
				}
			},
			"/researches": {
				"get": {
					"summary": "List deep-research reports",
					"description": (
						"Returns saved research markdown files sorted newest-first. "
						"If a research is currently running, the first item has `pending: true` and `id: null`."
					),
					"responses": {
						"200": {
							"description": "Research list",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"researches": {
												"type": "array",
												"items": {"$ref": "#/components/schemas/ResearchItem"},
											}
										},
									},
									"example": {
										"researches": [
											{"id": None, "title": "lobsters", "created_at": None, "pending": True},
											{"id": "apple-inc-history", "title": "Deep Research: Apple Inc history", "created_at": "2026-10-13T20:52:38+00:00"},
										]
									},
								}
							},
						}
					},
				}
			},
			"/researches/{id}": {
				"get": {
					"summary": "Get a deep-research report",
					"parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}, "description": "Slug id from the list (e.g. apple-inc-history)"}],
					"responses": {
						"200": {
							"description": "Research report",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"id": {"type": "string"},
											"title": {"type": "string"},
											"created_at": {"type": "string", "format": "date-time", "nullable": True},
											"content": {"type": "string", "description": "Full markdown content"},
										},
									}
								}
							},
						},
						"404": _error_response("research not found"),
					},
				}
			},
			"/researches/active": {
				"delete": {
					"summary": "Cancel in-progress deep research",
					"description": "Cancels the running deep research task. No file is written. Returns cancelled: false if none was running.",
					"responses": {
						"200": {
							"description": "Cancellation result",
							"content": {
								"application/json": {
									"example": {"cancelled": True},
								}
							},
						}
					},
				}
			},
			"/events/ws": {
				"get": {
					"summary": "Event broadcast hub (WebSocket)",
					"description": (
						"Upgrade to WebSocket. No initial frame required — the server pushes events as they occur.\n\n"
						"Event shape: `{\"type\": \"<domain>.<event>\", \"ts\": \"<iso8601>\", ...payload}`\n\n"
						"Research events:\n"
						"- `research.started` — `{topic}`\n"
						"- `research.in_progress` — `{topic, message}` (one per step)\n"
						"- `research.completed` — `{topic, id, title}` — use `id` to fetch the report\n"
						"- `research.cancelled` — `{topic}`\n"
						"- `research.error` — `{topic, message}`"
					),
					"responses": {"101": {"description": "Switching Protocols"}},
				}
			},
			"/users": {
				"post": {
					"summary": "Create a user (admin only)",
					"requestBody": {
						"required": True,
						"content": {
							"application/json": {
								"schema": {
									"type": "object",
									"properties": {
										"name": {"type": "string"},
										"email": {"type": "string", "format": "email"},
									},
									"required": ["name", "email"],
								},
								"example": {"name": "Gokhan", "email": "gokhand@gmail.com"},
							}
						},
					},
					"responses": {
						"201": {
							"description": "User created",
							"content": {
								"application/json": {"schema": {"$ref": "#/components/schemas/UserItem"}}
							},
						},
						"401": _error_response("missing API key"),
						"403": _error_response("admin key required"),
						"409": _error_response("user with email already exists"),
					},
				}
			},
			"/users/{user_id}/keys": {
				"post": {
					"summary": "Issue a new API key for a user (admin only)",
					"parameters": [{"name": "user_id", "in": "path", "required": True, "schema": {"type": "string"}}],
					"requestBody": {
						"required": True,
						"content": {
							"application/json": {
								"schema": {
									"type": "object",
									"properties": {"label": {"type": "string"}},
								},
								"example": {"label": "iPhone 16 Pro"},
							}
						},
					},
					"responses": {
						"201": {
							"description": "Key issued — raw key shown once",
							"content": {
								"application/json": {"schema": {"$ref": "#/components/schemas/NewKeyResponse"}}
							},
						},
						"401": _error_response("missing API key"),
						"403": _error_response("admin key required"),
						"404": _error_response("user not found"),
					},
				}
			},
			"/users/{user_id}/keys/{key_id}": {
				"delete": {
					"summary": "Revoke an API key (admin only)",
					"parameters": [
						{"name": "user_id", "in": "path", "required": True, "schema": {"type": "string"}},
						{"name": "key_id", "in": "path", "required": True, "schema": {"type": "string"}},
					],
					"responses": {
						"200": {
							"description": "Key revoked",
							"content": {"application/json": {"example": {"deleted": "6a2b..."}}},
						},
						"401": _error_response("missing API key"),
						"403": _error_response("admin key required"),
						"404": _error_response("key not found"),
					},
				}
			},
			"/users/me": {
				"get": {
					"summary": "Get the authenticated user's profile",
					"responses": {
						"200": {
							"description": "User profile",
							"content": {
								"application/json": {"schema": {"$ref": "#/components/schemas/UserItem"}}
							},
						},
						"401": _error_response("invalid or missing API key"),
					},
				}
			},
			"/users/me/keys": {
				"get": {
					"summary": "List API keys for the authenticated user",
					"responses": {
						"200": {
							"description": "Key list (raw key values never returned)",
							"content": {
								"application/json": {
									"schema": {
										"type": "object",
										"properties": {
											"keys": {
												"type": "array",
												"items": {"$ref": "#/components/schemas/APIKeyItem"},
											}
										},
									}
								}
							},
						},
						"401": _error_response("invalid or missing API key"),
					},
				}
			},
		},
		"components": {
			"schemas": schemas,
			"securitySchemes": {
				"BearerAuth": {
					"type": "http",
					"scheme": "bearer",
					"bearerFormat": "API key (jc_...)",
				}
			},
		},
		"security": [{"BearerAuth": []}],
	}
