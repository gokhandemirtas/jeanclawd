import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, patch

from skills.conversation import skill
from utils.resource_monitor import count_tokens


class ConversationContextTests(unittest.TestCase):
    def setUp(self) -> None:
        skill._history.clear()
        skill._rolling_summary = None
        skill._last_research_report_path = None
        skill._current_topic = None

    def tearDown(self) -> None:
        skill._history.clear()
        skill._rolling_summary = None
        skill._last_research_report_path = None
        skill._current_topic = None

    def test_history_entries_are_compacted(self) -> None:
        skill.append_to_history("user " + "word " * 300, "assistant " + "answer " * 500)
        self.assertLessEqual(len(skill._history[0].content), skill.HISTORY_USER_MAX_CHARS)
        self.assertLessEqual(len(skill._history[1].content), skill.HISTORY_ASSISTANT_MAX_CHARS)

    def test_summary_is_bounded_when_restored(self) -> None:
        skill.restore_session_context("summary " * 1000, [])
        self.assertLessEqual(len(skill._rolling_summary or ""), skill.SUMMARY_MAX_CHARS)

    def test_router_history_can_include_session_summary(self) -> None:
        skill._rolling_summary = "Deep research completed on thrash metal."
        self.assertEqual(
            skill.get_recent_history(n=3, include_summary=True)[0],
            ("Earlier session summary", "Deep research completed on thrash metal."),
        )

    def test_recent_history_returns_newest_exchanges(self) -> None:
        for index in range(4):
            skill.append_to_history(f"question {index}", f"answer {index}")

        self.assertEqual(
            skill.get_recent_history(n=2),
            [("question 2", "answer 2"), ("question 3", "answer 3")],
        )

    def test_context_stays_within_budget(self) -> None:
        skill._rolling_summary = "older " * 500
        for index in range(10):
            skill.append_to_history(f"question {index} " + "detail " * 100, "answer " + "detail " * 200)
        context = skill._fit_context_to_budget(
            skill._chat_context_sections(), max_tokens=300
        )
        self.assertLessEqual(count_tokens(context), 300)

    def test_research_followup_uses_report_findings(self) -> None:
        with TemporaryDirectory() as directory:
            report = Path(directory) / "research.md"
            report.write_text(
                "# Research\n\n## Final answer\n\nBurzum and Mayhem are relevant names.\n\n"
                "## Research notes\n\nPrivate detail\n",
                encoding="utf-8",
            )
            skill._last_research_report_path = str(report)
            context = skill._research_followup_context(
                "Can you name artists involved in these activities?"
            )
        self.assertIn("Burzum and Mayhem", context)
        self.assertNotIn("Private detail", context)

    def test_resolve_query_maps_character_followup_to_show(self) -> None:
        """When the conversation is about a TV show and the topic anchor drifted
        to a character, 'find similar shows' must resolve to the show, not the character."""
        skill._current_topic = "Alana Hayes"
        skill.append_to_history("tell me about Seal Team", "Seal Team is a military drama...")
        skill.append_to_history("the show killed off Alana Hayes", "Yes, Alana Hayes was written out...")

        rewritten_holder = {}

        async def fake_invoke(messages):
            # Verify history is passed; return the correctly reasoned query.
            user_msg = messages[-1].content
            assert "Seal Team" in user_msg, "History must be included in the prompt"
            response = MagicMock()
            response.content = "find TV shows similar to Seal Team"
            rewritten_holder["result"] = response.content
            return response

        env = {"MODEL_GENERALIST": "stub-model"}
        with patch.dict("os.environ", env):
            mock_llm = MagicMock()
            mock_llm.ainvoke = fake_invoke
            with patch("skills.conversation.skill._get_llm", return_value=mock_llm):
                result = asyncio.get_event_loop().run_until_complete(
                    skill.resolve_query("can you find more shows like this ?")
                )

        self.assertEqual(result, "find TV shows similar to Seal Team")


class TopicAnchoringTests(unittest.TestCase):
    """_safe_extract_topic must not wipe a known topic on vague / conversational exchanges."""

    def setUp(self) -> None:
        skill._current_topic = None

    def tearDown(self) -> None:
        skill._current_topic = None

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def _make_topic_result(self, topic: str):
        result = MagicMock()
        result.topic = topic
        return result

    def _run_with_topic_result(self, topic: str, query: str, answer: str) -> None:
        """Run _safe_extract_topic with a mocked LLM returning *topic*."""
        expected = self._make_topic_result(topic)
        env = {"MODEL_GENERALIST": "stub-model", "MODEL_INTENT_CLASSIFICATION": "stub-model"}

        async def fake_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch.dict("os.environ", env),
            patch("skills.conversation.skill.generate_structured_output", return_value=expected),
            patch("skills.conversation.skill.asyncio.to_thread", side_effect=fake_to_thread),
            patch("skills.conversation.skill.asyncio.ensure_future", side_effect=lambda c: c.close()),
            patch("utils.session_service.update_session_topic", new=AsyncMock()),
        ):
            self._run(skill._safe_extract_topic(query, answer))

    def test_empty_topic_result_preserves_existing_topic(self) -> None:
        """When the LLM returns an empty topic for a conversational exchange the
        previous topic (e.g. 'Seal Team') must survive unchanged."""
        skill._current_topic = "Seal Team"
        self._run_with_topic_result("", "hey", "Hey! What's up?")
        self.assertEqual(skill._current_topic, "Seal Team")

    def test_new_named_topic_replaces_old_topic(self) -> None:
        """A clear named entity in the reply must update the anchor."""
        skill._current_topic = "Seal Team"
        self._run_with_topic_result("The Wire", "Tell me about The Wire", "The Wire is a critically acclaimed drama...")
        self.assertEqual(skill._current_topic, "The Wire")

    def test_topic_set_when_previously_none(self) -> None:
        """With no prior topic a new named entity should be stored normally."""
        skill._current_topic = None
        self._run_with_topic_result("Seal Team", "Tell me about Seal Team", "Seal Team is a military drama...")
        self.assertEqual(skill._current_topic, "Seal Team")

    def test_exception_preserves_existing_topic(self) -> None:
        """A total extraction failure must leave the previous anchor intact."""
        skill._current_topic = "Seal Team"
        env = {"MODEL_GENERALIST": "stub-model", "MODEL_INTENT_CLASSIFICATION": "stub-model"}

        async def fake_to_thread(fn, *args, **kwargs):
            raise RuntimeError("model offline")

        with (
            patch.dict("os.environ", env),
            patch("skills.conversation.skill.asyncio.to_thread", side_effect=fake_to_thread),
        ):
            self._run(skill._safe_extract_topic("hey", "Hey!"))
        self.assertEqual(skill._current_topic, "Seal Team")

    def test_get_current_topic_reflects_anchor(self) -> None:
        """get_current_topic() must expose whatever _current_topic holds."""
        skill._current_topic = "Seal Team"
        self.assertEqual(skill.get_current_topic(), "Seal Team")
        skill._current_topic = None
        self.assertIsNone(skill.get_current_topic())


if __name__ == "__main__":
    unittest.main()
