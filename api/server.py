"""jeanclawd HTTP API — serves the mobile app over Tailscale.

Endpoints:
  POST /query              — text query through the intent classifier (synchronous)
  WS   /query/ws           — text query with streaming status + token events
  GET  /tts/voices         — list available TTS voice IDs and the default
  GET  /personas           — list available persona IDs
  GET  /persona            — get the active persona
  POST /persona            — set the active persona (body: {"persona": "<id>"})
  WS   /voice/ws           — WebSocket voice round-trip (audio in → transcribed + done events out)
  POST /voice              — audio file → synthesised response (optional ?voice_id=)
  GET  /voice/{job_id}     — poll for voice job result (pending | done | error)
  DEL  /voice/{job_id}     — cancel an in-flight voice job
  GET  /plans              — list saved planner plans
  GET  /notes              — list all notes from MongoDB
  GET  /reminders          — list reminders from MongoDB
  GET    /researches         — list saved deep-research files; pending item if one is running
  GET    /researches/{id}    — return a single deep-research file by slug id
  DELETE /researches/active  — cancel the in-progress deep research
  WS     /events/ws          — broadcast hub for long-running task events
  GET  /openapi.json       — OpenAPI 3.0 spec (generated from skills registry)
  GET  /docs               — Swagger UI
"""

import asyncio
import base64
import json
import os
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import WSMsgType, web
from dotenv import load_dotenv

from utils import logger

load_dotenv()

# ---------------------------------------------------------------------------
# Voice job queue
# ---------------------------------------------------------------------------

_voice_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice")
_voice_jobs: dict[str, dict] = {}  # job_id → {status, result}


def _process_voice_job(
    job: dict,
    audio_in: str,
    loop: asyncio.AbstractEventLoop,
    voice_id: str,
) -> None:
    """Blocking pipeline: voicebox STT → intent classifier → voicebox TTS."""
    import base64
    import tempfile

    from voicebox.client import transcribe, synthesize

    cancel_event: threading.Event = job["cancel_event"]
    audio_out = None
    try:
        if cancel_event.is_set():
            job.update({"status": "cancelled"})
            return

        transcript = transcribe(audio_in)
        logger.debug(f"[api/voice] transcript='{transcript}'")
        job["transcription"] = transcript

        if cancel_event.is_set():
            job.update({"status": "cancelled"})
            return

        from agents.intent_classifier import run_intent_classifier
        import concurrent.futures

        future = asyncio.run_coroutine_threadsafe(
            run_intent_classifier(transcript, voice_mode=True), loop
        )
        while True:
            try:
                response_text = future.result(timeout=0.5)
                break
            except concurrent.futures.TimeoutError:
                if cancel_event.is_set():
                    future.cancel()
                    job.update({"status": "cancelled"})
                    return
        job["text"] = response_text

        if cancel_event.is_set():
            job.update({"status": "cancelled"})
            return

        wav_bytes = synthesize(response_text, voice_id=voice_id, stream=False)

        if cancel_event.is_set():
            job.update({"status": "cancelled"})
            return

        audio_b64 = base64.b64encode(wav_bytes).decode()
        job.update({"status": "done", "transcription": transcript, "text": response_text, "audio": audio_b64})

    except Exception as exc:
        logger.error(f"[api/voice] pipeline failed: {exc}")
        job.update({"status": "error", "error": "Something went wrong. Please try again."})
    finally:
        if audio_in and os.path.exists(audio_in):
            os.remove(audio_in)


def _process_voice_ws(
    audio_in: str,
    loop: asyncio.AbstractEventLoop,
    voice_id: str,
    cancel_event: threading.Event,
    send_event,
    on_token,
) -> None:
    """Blocking pipeline for the WebSocket path."""
    import base64
    import concurrent.futures

    from voicebox.client import transcribe, synthesize

    try:
        if cancel_event.is_set():
            return

        transcript = transcribe(audio_in)
        logger.debug(f"[api/voice/ws] transcript='{transcript}'")
        send_event({"stage": "transcribed", "text": transcript})

        if cancel_event.is_set():
            return

        from agents.intent_classifier import run_intent_classifier

        future = asyncio.run_coroutine_threadsafe(
            run_intent_classifier(transcript, on_token=on_token, voice_mode=True), loop
        )
        while True:
            try:
                response_text = future.result(timeout=0.5)
                break
            except concurrent.futures.TimeoutError:
                if cancel_event.is_set():
                    future.cancel()
                    return

        if cancel_event.is_set():
            return

        wav_bytes = synthesize(response_text, voice_id=voice_id, stream=False)

        if cancel_event.is_set():
            return

        audio_b64 = base64.b64encode(wav_bytes).decode()
        send_event({"stage": "done", "text": response_text, "audio": audio_b64})

    except Exception as exc:
        logger.error(f"[api/voice/ws] pipeline failed: {exc}")
        send_event({"stage": "error", "error": "Something went wrong. Please try again."})
    finally:
        if audio_in and os.path.exists(audio_in):
            os.remove(audio_in)


async def _resolve_user_context(request: web.Request) -> None:
	"""If a valid API key is present, set the active user in the conversation skill.

	Silently skips unauthenticated requests (TUI, local curl) so they fall back
	to the 'default' user_id without breaking anything.
	"""
	try:
		from utils.api_auth import _extract_bearer, _hash_key
		from db.schemas import APIKey, User
		from beanie import PydanticObjectId

		raw = _extract_bearer(request)
		if not raw:
			return
		record = await APIKey.find_one(APIKey.key_hash == _hash_key(raw))
		if not record:
			return
		user = await User.get(PydanticObjectId(record.user_id))
		if not user:
			return
		from skills.conversation.skill import set_active_user
		set_active_user(user.name, str(user.id))
	except Exception:
		pass


def _decode_image(value: str) -> bytes:
	"""Decode a base64 image or a data URL supplied by an API client."""
	if "," in value and value.startswith("data:"):
		value = value.split(",", 1)[1]
	return base64.b64decode(value, validate=True)


async def handle_query(request: web.Request) -> web.Response:
	await _resolve_user_context(request)
	data = await request.json()
	query = data.get("query", "").strip()
	if not query:
		return web.json_response({"error": "query is required"}, status=400)

	image = data.get("image")
	if image:
		try:
			from skills.vision import handle_vision
			description = await handle_vision(
				_decode_image(image),
				prompt=query.removeprefix("/vision").strip() or None,
				filename=data.get("filename", "image"),
			)
			return web.json_response({"response": description, "intent": "VISION"})
		except (ValueError, TypeError, base64.binascii.Error) as e:
			return web.json_response({"error": f"invalid image: {e}"}, status=400)
		except Exception as e:
			logger.error(f"[api/query] vision call failed: {e}")
			return web.json_response({"error": "VLM inference failed"}, status=503)

	from agents.intent_classifier import run_intent_classifier

	response = await run_intent_classifier(query)
	return web.json_response({"response": response})


async def handle_query_ws(request: web.Request) -> web.WebSocketResponse:
	"""WebSocket text query endpoint.

	Client sends: {"query": "..."}
	Server pushes:
	  {"stage": "status",     "operation": "WEATHER"}           — intent resolved (enum, see IntentLiteral; "VISION" for image queries)
	  {"stage": "text_chunk", "text":    "..."}                 — streaming token
	  {"stage": "done",       "text":    "..."}                 — final answer
	  {"stage": "error",      "error":   "..."}                 — failure
	"""
	await _resolve_user_context(request)
	ws = web.WebSocketResponse()
	await ws.prepare(request)

	try:
		msg = await asyncio.wait_for(ws.receive(), timeout=10.0)
	except asyncio.TimeoutError:
		await ws.close(code=1001, message=b"no query received within 10s")
		return ws

	if msg.type != WSMsgType.TEXT:
		await ws.send_json({"stage": "error", "error": "expected JSON text frame"})
		await ws.close()
		return ws

	try:
		data = json.loads(msg.data)
		query = data.get("query", "").strip()
	except (json.JSONDecodeError, AttributeError):
		await ws.send_json({"stage": "error", "error": "invalid JSON"})
		await ws.close()
		return ws

	if not query:
		await ws.send_json({"stage": "error", "error": "query is required"})
		await ws.close()
		return ws

	image = data.get("image")
	mode = data.get("mode", "conversation")
	reply_length = data.get("reply_length", "standard")
	hint_intent = data.get("intent")

	queue: asyncio.Queue = asyncio.Queue()

	def on_status(operation: str) -> None:
		queue.put_nowait({"stage": "status", "operation": operation})

	def on_token(token: str) -> None:
		queue.put_nowait({"stage": "text_chunk", "text": token})

	async def run_query() -> None:
		try:
			from agents.intent_classifier import run_intent_classifier
			if image:
				from skills.vision import handle_vision
				on_status("VISION")
				description = await handle_vision(
					_decode_image(image),
					prompt=query.removeprefix("/vision").strip() or None,
					filename=data.get("filename", "image"),
				)
				queue.put_nowait({"stage": "done", "text": description})
				return

			response = await run_intent_classifier(
				query, on_token=on_token, on_status=on_status, mode=mode,
				reply_length=reply_length, hint_intent=hint_intent,
			)
			queue.put_nowait({"stage": "done", "text": response})
		except Exception as e:
			logger.error(f"[api/query/ws] pipeline failed: {e}")
			queue.put_nowait({"stage": "error", "error": "Something went wrong. Please try again."})

	async def pump_events() -> None:
		while True:
			event = await queue.get()
			if not ws.closed:
				await ws.send_json(event)
			if event.get("stage") in ("done", "error"):
				return

	async def watch_disconnect() -> None:
		async for ws_msg in ws:
			if ws_msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR, WSMsgType.CLOSED):
				break

	query_task = asyncio.create_task(run_query())
	pump_task = asyncio.create_task(pump_events())
	watch_task = asyncio.create_task(watch_disconnect())

	_, pending = await asyncio.wait(
		[pump_task, watch_task], return_when=asyncio.FIRST_COMPLETED
	)
	for task in pending:
		task.cancel()
		try:
			await task
		except asyncio.CancelledError:
			pass
	query_task.cancel()
	try:
		await query_task
	except asyncio.CancelledError:
		pass

	if not ws.closed:
		await ws.close()

	return ws


async def handle_voice(request: web.Request) -> web.Response:
	from voicebox.client import active_voice_id, voice_ids
	from agents.persona import get_active_voice_id

	voice_id = (
		request.rel_url.query.get("voice_id") or get_active_voice_id() or active_voice_id
	)
	if voice_id not in voice_ids:
		return web.json_response(
			{"error": f"unknown voice_id '{voice_id}'. Available: {voice_ids}"}, status=400
		)

	reader = await request.multipart()
	field = await reader.next()
	if field is None or field.name != "audio":
		logger.warning("[api/voice] missing audio field in multipart request")
		return web.json_response({"error": "audio field is required"}, status=400)

	with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
		audio_in = tmp.name
		while chunk := await field.read_chunk(8192):
			tmp.write(chunk)

	file_size = os.path.getsize(audio_in)
	job_id = str(uuid.uuid4())
	cancel_event = threading.Event()
	logger.info(
		f"[api/voice] job {job_id} queued — file size {file_size} bytes, voice={voice_id}"
	)
	_voice_jobs[job_id] = {"status": "pending", "cancel_event": cancel_event}

	loop = asyncio.get_running_loop()
	loop.run_in_executor(
		_voice_executor, _process_voice_job, _voice_jobs[job_id], audio_in, loop, voice_id
	)

	return web.json_response({"job_id": job_id, "status": "pending"}, status=202)


async def handle_voice_ws(request: web.Request) -> web.WebSocketResponse:
	from voicebox.client import active_voice_id, voice_ids
	from agents.persona import get_active_voice_id

	voice_id = (
		request.rel_url.query.get("voice_id") or get_active_voice_id() or active_voice_id
	)
	ws = web.WebSocketResponse()
	await ws.prepare(request)

	if voice_id not in voice_ids:
		await ws.send_json(
			{
				"stage": "error",
				"error": f"unknown voice_id '{voice_id}'. Available: {voice_ids}",
			}
		)
		await ws.close()
		return ws

	# Expect a single binary audio frame within 10 seconds
	try:
		msg = await asyncio.wait_for(ws.receive(), timeout=10.0)
	except asyncio.TimeoutError:
		await ws.close(code=1001, message=b"no audio received within 10s")
		return ws

	if msg.type != WSMsgType.BINARY:
		await ws.send_json({"stage": "error", "error": "expected binary audio frame"})
		await ws.close()
		return ws

	with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
		audio_in = tmp.name
		tmp.write(msg.data)

	cancel_event = threading.Event()
	loop = asyncio.get_running_loop()
	queue: asyncio.Queue = asyncio.Queue()

	def send_event(event: dict) -> None:
		loop.call_soon_threadsafe(queue.put_nowait, event)

	def on_token(token: str) -> None:
		# Called from within the event loop (inside run_intent_classifier coroutine)
		queue.put_nowait({"stage": "text_chunk", "text": token})

	loop.run_in_executor(
		_voice_executor,
		_process_voice_ws,
		audio_in,
		loop,
		voice_id,
		cancel_event,
		send_event,
		on_token,
	)

	async def pump_events() -> None:
		while True:
			event = await queue.get()
			if not ws.closed:
				try:
					await ws.send_json(event)
				except Exception:
					cancel_event.set()
					return
			if event.get("stage") in ("done", "error"):
				return

	async def watch_disconnect() -> None:
		async for ws_msg in ws:
			if ws_msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR, WSMsgType.CLOSED):
				break
		cancel_event.set()

	pump_task = asyncio.create_task(pump_events())
	watch_task = asyncio.create_task(watch_disconnect())
	_, pending = await asyncio.wait(
		[pump_task, watch_task], return_when=asyncio.FIRST_COMPLETED
	)
	for task in pending:
		task.cancel()
		try:
			await task
		except asyncio.CancelledError:
			pass

	if not ws.closed:
		await ws.close()

	return ws


async def handle_voice_cancel(request: web.Request) -> web.Response:
	job_id = request.match_info["job_id"]
	job = _voice_jobs.get(job_id)
	if job is None:
		return web.json_response({"error": "job not found"}, status=404)
	if job["status"] in ("done", "cancelled", "error"):
		return web.json_response({"error": f"job already {job['status']}"}, status=409)
	job["cancel_event"].set()
	logger.info(f"[api/voice] job {job_id} cancel requested")
	return web.json_response({"job_id": job_id, "status": "cancelling"})


async def handle_voice_result(request: web.Request) -> web.Response:
	job_id = request.match_info["job_id"]
	job = _voice_jobs.get(job_id)
	if job is None:
		logger.warning(f"[api/voice] job {job_id} not found")
		return web.json_response({"error": "job not found"}, status=404)
	status = job["status"]
	if status == "pending":
		logger.debug(f"[api/voice] job {job_id} still pending")
		return web.json_response({"status": "pending"}, status=202)
	if status == "cancelled":
		result = {k: v for k, v in job.items() if k not in ("cancel_event",)}
		_voice_jobs.pop(job_id)
		return web.json_response(result, status=200)
	if status == "error":
		logger.error(f"[api/voice] job {job_id} failed: {job['error']}")
		_voice_jobs.pop(job_id)
		return web.json_response({"error": job["error"]}, status=422)
	# done — strip internal fields before returning
	result = {k: v for k, v in job.items() if k != "cancel_event"}
	logger.info(f"[api/voice] job {job_id} done")
	_voice_jobs.pop(job_id)
	return web.json_response(result)


async def handle_vision(request: web.Request) -> web.Response:
	"""POST /vision — describe an image via MODEL_VISUAL_CLASSIFICATION and inject into conversation context.

	Accepts multipart/form-data with:
	  image  — image file (required)
	  prompt — custom prompt string (optional)
	"""
	from skills.vision import handle_vision

	if not request.content_type.startswith("multipart/"):
		return web.json_response({"error": "multipart/form-data required"}, status=400)

	try:
		reader = await request.multipart()
	except Exception as e:
		return web.json_response({"error": f"Failed to parse multipart: {e}"}, status=400)

	image_bytes: bytes | None = None
	filename: str = "image"
	prompt: str | None = None

	async for part in reader:
		if part.name == "image":
			filename = part.filename or "image"
			image_bytes = await part.read()
		elif part.name == "prompt":
			prompt = (await part.read()).decode()

	if not image_bytes:
		return web.json_response({"error": "image field is required"}, status=400)

	try:
		description = await handle_vision(
			image_bytes, prompt=prompt, filename=filename
		)
	except ValueError as e:
		return web.json_response({"error": str(e)}, status=503)
	except Exception as e:
		logger.error(f"[api/vision] VLM call failed: {e}")
		return web.json_response({"error": "VLM inference failed"}, status=500)

	return web.json_response({"description": description, "context_injected": True})


async def handle_plans(request: web.Request) -> web.Response:
	from db.schemas import Plans

	plans = await Plans.find().sort(-Plans.created_at).to_list()
	return web.json_response(
		{
			"plans": [
				{
					"id": str(p.id),
					"ask": p.ask,
					"plan": p.plan,
					"created_at": p.created_at.isoformat(),
				}
				for p in plans
			]
		}
	)


async def handle_plan_delete(request: web.Request) -> web.Response:
	from beanie import PydanticObjectId
	from db.schemas import Plans

	try:
		plan_id = PydanticObjectId(request.match_info["id"])
	except Exception:
		raise web.HTTPBadRequest(reason="Invalid plan id")
	plan = await Plans.get(plan_id)
	if plan is None:
		raise web.HTTPNotFound()
	await plan.delete()
	return web.json_response({"deleted": True})


async def handle_note_delete(request: web.Request) -> web.Response:
	from beanie import PydanticObjectId
	from db.schemas import Note

	try:
		note_id = PydanticObjectId(request.match_info["id"])
	except Exception:
		raise web.HTTPBadRequest(reason="Invalid note id")
	note = await Note.get(note_id)
	if note is None:
		raise web.HTTPNotFound()
	await note.delete()
	return web.json_response({"deleted": True})


async def handle_reminder_delete(request: web.Request) -> web.Response:
	from beanie import PydanticObjectId
	from db.schemas import Reminders

	try:
		reminder_id = PydanticObjectId(request.match_info["id"])
	except Exception:
		raise web.HTTPBadRequest(reason="Invalid reminder id")
	reminder = await Reminders.get(reminder_id)
	if reminder is None:
		raise web.HTTPNotFound()
	await reminder.delete()
	return web.json_response({"deleted": True})


async def handle_sessions(request: web.Request) -> web.Response:
	from utils.session_service import list_sessions

	limit = max(1, min(int(request.rel_url.query.get("limit", "20")), 100))
	sessions = await list_sessions(limit=limit)
	return web.json_response(
		{
			"sessions": [
				{
					"session_id": str(session.session_id),
					"title": session.title,
					"summary": session.summary,
					"created_at": session.created_at.isoformat(),
					"last_active_at": session.last_active_at.isoformat(),
					"status": session.status,
				}
				for session in sessions
			]
		}
	)


async def handle_session_create(request: web.Request) -> web.Response:
	from utils.session_service import create_session

	try:
		data = await request.json() if request.can_read_body else {}
	except (json.JSONDecodeError, ValueError):
		data = {}
	session_id = await create_session(title=data.get("title"))
	return web.json_response({"session_id": str(session_id)}, status=201)


async def handle_session_resume(request: web.Request) -> web.Response:
	from utils.session_service import resume_session
	from db.schemas import Interaction

	try:
		session_id = await resume_session(request.match_info["session_id"])
	except (ValueError, TypeError):
		return web.json_response({"error": "session not found"}, status=404)

	interactions = (
		await Interaction.find(Interaction.session_id == str(session_id))
		.sort(Interaction.created_at)
		.to_list()
	)
	return web.json_response({
		"session_id": str(session_id),
		"resumed": True,
		"messages": [
			{
				"id": str(i.id),
				"role_user": i.user_message,
				"role_assistant": i.assistant_message,
				"intent": i.intent,
				"created_at": i.created_at.isoformat(),
			}
			for i in interactions
		],
	})


async def handle_session_close(request: web.Request) -> web.Response:
	from utils.session_service import close_session

	try:
		await close_session(request.match_info["session_id"])
	except (ValueError, TypeError):
		return web.json_response({"error": "invalid session ID"}, status=400)
	return web.json_response({"closed": True})


async def handle_session_delete(request: web.Request) -> web.Response:
	from db.schemas import Interaction, Session
	from utils.session_service import get_active_session_id

	try:
		session_id = request.match_info["session_id"]
		from uuid import UUID
		parsed = UUID(session_id)
	except (ValueError, TypeError):
		return web.json_response({"error": "invalid session ID"}, status=400)

	session = await Session.find_one(Session.session_id == parsed)
	if session is None:
		return web.json_response({"error": "session not found"}, status=404)

	await Interaction.find(Interaction.session_id == session_id).delete()
	await session.delete()

	return web.json_response({"deleted": True})


async def handle_notes(request: web.Request) -> web.Response:
	from db.schemas import Note

	notes = await Note.find().sort(-Note.created_at).to_list()
	return web.json_response(
		{
			"notes": [
				{
					"id": str(n.id),
					"title": n.title,
					"content": n.content,
					"category": n.category,
					"created_at": n.created_at.isoformat(),
				}
				for n in notes
			]
		}
	)


async def handle_reminders(request: web.Request) -> web.Response:
	from db.schemas import Reminders

	include_completed = (
		request.rel_url.query.get("include_completed", "false").lower() == "true"
	)

	query = (
		Reminders.find()
		if include_completed
		else Reminders.find(Reminders.is_completed == False)
	)
	reminders = await query.sort(Reminders.reminder_datetime).to_list()

	return web.json_response(
		{
			"reminders": [
				{
					"id": str(r.id),
					"description": r.description,
					"reminder_datetime": r.reminder_datetime.isoformat(),
					"is_completed": r.is_completed,
				}
				for r in reminders
			]
		}
	)


_RESEARCH_DIR = Path(__file__).resolve().parent.parent / "deep-research"


def _parse_research_header(path: Path) -> dict:
	"""Extract id, title, and created_at from a research markdown file header."""
	title = path.stem.replace("-", " ").title()
	created_at = None
	try:
		with path.open(encoding="utf-8") as fh:
			for line in fh:
				line = line.rstrip()
				if line.startswith("# "):
					title = line[2:].strip()
				elif line.startswith("- Generated: "):
					created_at = line.removeprefix("- Generated: ").strip()
				elif line.startswith("## "):
					break
	except OSError:
		pass
	return {"id": path.stem, "title": title, "created_at": created_at}


async def handle_researches(request: web.Request) -> web.Response:
	from agents.search.deep_research import get_active_research
	items = []
	active = get_active_research()
	if active:
		items.append({"id": None, "title": active["topic"], "created_at": None, "pending": True})
	if _RESEARCH_DIR.exists():
		files = sorted(_RESEARCH_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
		items.extend(_parse_research_header(f) for f in files)
	return web.json_response({"researches": items})


async def handle_research_cancel(request: web.Request) -> web.Response:
	from agents.search.deep_research import cancel_active_research
	cancelled = cancel_active_research()
	return web.json_response({"cancelled": cancelled})


async def handle_events_ws(request: web.Request) -> web.WebSocketResponse:
	"""Broadcast hub — pushes server-side events to the client over WebSocket.

	No initial handshake needed; the server pushes events as they occur.
	Event shape: {"type": "<domain>.<event>", "ts": "<iso8601>", ...payload}
	"""
	from utils.event_hub import subscribe, unsubscribe

	ws = web.WebSocketResponse()
	await ws.prepare(request)
	q = subscribe()

	async def pump() -> None:
		while True:
			event = await q.get()
			if ws.closed:
				return
			await ws.send_json(event)

	async def watch_disconnect() -> None:
		async for msg in ws:
			if msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR, WSMsgType.CLOSED):
				break

	pump_task = asyncio.create_task(pump())
	watch_task = asyncio.create_task(watch_disconnect())
	_, pending = await asyncio.wait([pump_task, watch_task], return_when=asyncio.FIRST_COMPLETED)
	for task in pending:
		task.cancel()
		try:
			await task
		except asyncio.CancelledError:
			pass

	unsubscribe(q)
	if not ws.closed:
		await ws.close()
	return ws


async def handle_research_detail(request: web.Request) -> web.Response:
	research_id = request.match_info["id"]
	if not research_id or "/" in research_id or research_id.startswith("."):
		raise web.HTTPBadRequest(reason="Invalid research id")
	path = (_RESEARCH_DIR / f"{research_id}.md").resolve()
	if not path.is_relative_to(_RESEARCH_DIR) or not path.exists():
		raise web.HTTPNotFound()
	content = path.read_text(encoding="utf-8")
	header = _parse_research_header(path)
	return web.json_response({"id": header["id"], "title": header["title"], "created_at": header["created_at"], "content": content})


async def handle_tts_voices(request: web.Request) -> web.Response:
	from voicebox.client import active_voice_id, voice_ids

	return web.json_response({"voices": voice_ids, "default": active_voice_id})


async def handle_personas(request: web.Request) -> web.Response:
	from agents.persona import PERSONAS
	from voicebox.client import active_voice_id

	def _display_name(pid: str, p: dict) -> str:
		name = p["name"]
		return "Ztyntch" if pid == "ztyntchtch" else name

	return web.json_response(
		{
			"personas": [
				{"id": pid, "name": _display_name(pid, p), "voice_id": p["voice_id"] or active_voice_id}
				for pid, p in PERSONAS.items()
			]
		}
	)


async def handle_get_persona(request: web.Request) -> web.Response:
	from agents.persona import PERSONAS, get_active_persona_id
	from voicebox.client import active_voice_id

	persona_id = get_active_persona_id()
	persona = PERSONAS[persona_id]
	return web.json_response(
		{
			"persona": persona_id,
			"name": persona["name"],
			"voice_id": persona["voice_id"] or active_voice_id,
		}
	)


async def handle_set_persona(request: web.Request) -> web.Response:
	from agents.persona import PERSONAS, set_active_persona
	from voicebox.client import active_voice_id, set_active_voice_id
	from db.preferences import update_preferences

	data = await request.json()
	persona_id = data.get("persona", "").strip()
	if not persona_id:
		return web.json_response({"error": "persona is required"}, status=400)
	if persona_id not in PERSONAS:
		return web.json_response(
			{"error": f"unknown persona '{persona_id}'. Available: {list(PERSONAS.keys())}"},
			status=400,
		)
	set_active_persona(persona_id)
	persona = PERSONAS[persona_id]
	resolved_voice = persona["voice_id"] or active_voice_id
	set_active_voice_id(resolved_voice)
	await update_preferences(agent_persona=persona_id, agent_voice_id=resolved_voice)
	logger.info(f"[api/persona] active persona set to '{persona_id}' voice='{resolved_voice}'")
	return web.json_response(
		{
			"persona": persona_id,
			"name": persona["name"],
			"voice_id": resolved_voice,
		}
	)


async def handle_set_voice(request: web.Request) -> web.Response:
	from voicebox.client import voice_ids, set_active_voice_id
	from db.preferences import update_preferences

	data = await request.json()
	voice_id = data.get("voice_id", "").strip()
	if not voice_id:
		return web.json_response({"error": "voice_id is required"}, status=400)
	if voice_id not in voice_ids:
		return web.json_response(
			{"error": f"unknown voice '{voice_id}'. Available: {voice_ids}"},
			status=400,
		)
	set_active_voice_id(voice_id)
	await update_preferences(agent_voice_id=voice_id)
	logger.info(f"[api/voice] active voice set to '{voice_id}'")
	return web.json_response({"voice_id": voice_id})


async def handle_create_user(request: web.Request) -> web.Response:
	from utils.api_auth import create_user, require_admin

	await require_admin(request)
	data = await request.json()
	name = (data.get("name") or "").strip()
	email = (data.get("email") or "").strip()
	if not name or not email:
		return web.json_response({"error": "name and email are required"}, status=400)
	try:
		user = await create_user(name, email)
	except ValueError as e:
		return web.json_response({"error": str(e)}, status=409)
	return web.json_response(user, status=201)


async def handle_create_key(request: web.Request) -> web.Response:
	from utils.api_auth import create_api_key, require_admin

	await require_admin(request)
	user_id = request.match_info["user_id"]
	data = await request.json()
	label = (data.get("label") or "").strip() or "default"
	try:
		key = await create_api_key(user_id, label)
	except ValueError as e:
		return web.json_response({"error": str(e)}, status=404)
	return web.json_response(key, status=201)


async def handle_delete_key(request: web.Request) -> web.Response:
	from utils.api_auth import delete_key, require_admin

	await require_admin(request)
	key_id = request.match_info["key_id"]
	deleted = await delete_key(key_id)
	if not deleted:
		return web.json_response({"error": "key not found"}, status=404)
	return web.json_response({"deleted": key_id})


async def handle_me(request: web.Request) -> web.Response:
	from db.schemas import User
	from beanie import PydanticObjectId
	from utils.api_auth import require_user

	user_id = await require_user(request)
	user = await User.get(PydanticObjectId(user_id))
	if not user:
		return web.json_response({"error": "user not found"}, status=404)
	return web.json_response({"user_id": str(user.id), "name": user.name, "email": user.email})


async def handle_list_keys(request: web.Request) -> web.Response:
	from utils.api_auth import list_keys, require_user

	user_id = await require_user(request)
	keys = await list_keys(user_id)
	return web.json_response({"keys": keys})


async def handle_health(request: web.Request) -> web.Response:
	return web.json_response({"status": "ok"})


async def handle_openapi(request: web.Request) -> web.Response:
	from api.openapi import build_spec

	return web.Response(
		text=json.dumps(build_spec(), indent=2),
		content_type="application/json",
	)


async def handle_docs(request: web.Request) -> web.Response:
	html = """<!DOCTYPE html>
<html>
<head>
  <title>jeanclawd API</title>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css">
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    SwaggerUIBundle({ url: "/openapi.json", dom_id: "#swagger-ui" })
  </script>
</body>
</html>"""
	return web.Response(text=html, content_type="text/html")


_CORS_HEADERS = {
	"Access-Control-Allow-Origin": "*",
	"Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
	"Access-Control-Allow-Headers": "Content-Type, Authorization",
}


@web.middleware
async def log_middleware(request: web.Request, handler):
	logger.info(f"[api] {request.method} {request.path_qs}")
	from utils.observability import request_context
	with request_context("api", f"{request.method} {request.path}"):
		response = await handler(request)
	logger.info(f"[api] {request.method} {request.path} → {response.status}")
	return response


@web.middleware
async def cors_middleware(request: web.Request, handler):
	if request.method == "OPTIONS":
		return web.Response(headers=_CORS_HEADERS)
	response = await handler(request)
	response.headers.update(_CORS_HEADERS)
	return response


def create_app() -> web.Application:
	app = web.Application(middlewares=[log_middleware, cors_middleware])
	app.router.add_get("/health", handle_health)
	app.router.add_post("/query", handle_query)
	app.router.add_get("/query/ws", handle_query_ws)
	app.router.add_get("/tts/voices", handle_tts_voices)
	app.router.add_get("/personas", handle_personas)
	app.router.add_get("/persona", handle_get_persona)
	app.router.add_post("/persona", handle_set_persona)
	app.router.add_post("/persona/voice", handle_set_voice)
	app.router.add_get("/voice/ws", handle_voice_ws)
	app.router.add_post("/voice", handle_voice)
	app.router.add_post("/vision", handle_vision)
	app.router.add_get("/voice/{job_id}", handle_voice_result)
	app.router.add_delete("/voice/{job_id}", handle_voice_cancel)
	app.router.add_get("/plans", handle_plans)
	app.router.add_delete("/plans/{id}", handle_plan_delete)
	app.router.add_get("/notes", handle_notes)
	app.router.add_delete("/notes/{id}", handle_note_delete)
	app.router.add_get("/reminders", handle_reminders)
	app.router.add_delete("/reminders/{id}", handle_reminder_delete)
	app.router.add_get("/researches", handle_researches)
	app.router.add_get("/researches/{id}", handle_research_detail)
	app.router.add_delete("/researches/active", handle_research_cancel)
	app.router.add_get("/events/ws", handle_events_ws)
	app.router.add_get("/sessions", handle_sessions)
	app.router.add_post("/sessions", handle_session_create)
	app.router.add_post("/sessions/{session_id}/resume", handle_session_resume)
	app.router.add_post("/sessions/{session_id}/close", handle_session_close)
	app.router.add_delete("/sessions/{session_id}", handle_session_delete)
	app.router.add_post("/users", handle_create_user)
	app.router.add_post("/users/{user_id}/keys", handle_create_key)
	app.router.add_delete("/users/{user_id}/keys/{key_id}", handle_delete_key)
	app.router.add_get("/users/me", handle_me)
	app.router.add_get("/users/me/keys", handle_list_keys)
	app.router.add_get("/openapi.json", handle_openapi)
	app.router.add_get("/docs", handle_docs)
	return app


async def start_api_server(host: str = "0.0.0.0", port: int = 3000) -> web.AppRunner:
	from utils.session_service import initialize_session

	await initialize_session()
	app = create_app()
	runner = web.AppRunner(app)
	await runner.setup()
	site = web.TCPSite(runner, host, port)
	await site.start()
	logger.info(f"API server running on port {port} (http://{host}:{port})")
	return runner


if __name__ == "__main__":
	import asyncio

	async def _main() -> None:
		from db.init import db_init

		await db_init()
		runner = await start_api_server()
		try:
			await asyncio.Event().wait()
		finally:
			await runner.cleanup()

	asyncio.run(_main())
