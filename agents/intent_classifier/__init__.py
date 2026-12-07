from collections.abc import Callable

from agents.intent_classifier.intent_classifier import (
	_explicit_command_classify,
	classify as classify,
)
from agents.intent_router.intent_router import route
from utils.log import logger


async def run_intent_classifier(
	user_input: str,
	on_token: Callable[[str], None] | None = None,
	on_status: Callable[[str], None] | None = None,
	voice_mode: bool = False,
	mode: str = "conversation",
	reply_length: str = "standard",
	hint_intent: str | None = None,
) -> str:
	from utils.inference_gate import foreground_inference
	from utils.observability import emit

	async with foreground_inference():
		from skills.conversation.skill import consume_pending_intent, get_recent_history, resolve_query
		user_input = await resolve_query(user_input)

		from utils.url_extractor import URL_CONTENT_MAX_CHARS, compact_url_content, extract_urls, fetch_url
		urls = extract_urls(user_input)
		if urls:
			if on_status:
				on_status("URL_FETCH")
			url = urls[0]
			title, content = await fetch_url(url)
			if len(content) > URL_CONTENT_MAX_CHARS:
				if on_status:
					on_status("COMPACTING")
				content = await compact_url_content(content, url, title)
				logger.debug(f"[url] compacted {url!r} → {len(content)} chars")
			else:
				logger.debug(f"[url] fetched {url!r} — {len(content)} chars")
			from skills.conversation.skill import set_active_url_context
			set_active_url_context(url, title, content)
			# Strip the URL from the query so it doesn't pollute classification or
			# get used as a search query. If nothing remains the user just pasted a
			# bare URL — treat it as an implicit summarise request.
			user_input = url_stripped = user_input.replace(url, "").strip()
			if not url_stripped:
				user_input = "summarize this page"

		shortcut = _explicit_command_classify(user_input)
		# _explicit_command_classify only checks startswith, so "can you do a deep
		# research on X" falls through. Catch deep-research triggers anywhere in the
		# query so explicit requests always route to SEARCH even with URL/research
		# context active (which otherwise biases the generalist router toward CHAT).
		if not shortcut:
			from agents.search.agent import _is_deep_research
			if _is_deep_research(user_input):
				shortcut = "SEARCH"
		pending = consume_pending_intent()
		if shortcut:
			if pending:
				logger.debug(f"[router] explicit {shortcut} overrides pending intent lock: {pending}")
			logger.debug(f"[router] {shortcut} (keyword match)")
			intent = shortcut
			confidence = 1.0
			classification_method = "keyword"
		elif pending:
			intent = pending
			confidence = 1.0
			classification_method = "pending"
		elif mode == "plan":
			intent = "PLANNER"
			confidence = 1.0
			classification_method = "mode"
			logger.debug("[router] PLANNER (plan mode)")
		else:
			from agents.generalist.router import generalist_route
			intent, confidence = await generalist_route(
				user_input, get_recent_history(n=3, include_summary=True),
				hint=hint_intent,
			)
			if confidence < 0.75 and intent != "CHAT":
				intent = "CHAT"
			classification_method = "generalist"
		emit("intent_resolved", intent=intent, confidence=confidence, method=classification_method)
		if on_status:
			on_status(intent)
		response = await route(
			intent, user_input, on_token=on_token, voice_mode=voice_mode,
			mode=mode, reply_length=reply_length, hint_intent=hint_intent,
		)

	from utils.langmem_service import record_interaction
	from skills.conversation.skill import get_active_user_id
	await record_interaction(user_input, response, intent=intent, user_id=get_active_user_id())

	return response
