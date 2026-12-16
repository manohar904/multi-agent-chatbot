"""Instant replies to common greetings, without calling a model."""

import re

from app.agents.registry import AGENTS

_HELLO = "Hello! How can I help you today?"
_THANKS = "You're welcome!"
_BYE = "Goodbye! Come back any time."
_ABILITIES = "Here is what I can help with:\n\n" + "\n".join(
    f"- **{agent.name.capitalize()}:** {agent.description}" for agent in AGENTS.values()
)

_REPLIES = {
    **dict.fromkeys(("hi", "hello", "hey", "hi there", "hello there"), _HELLO),
    **dict.fromkeys(("good morning", "good afternoon", "good evening"), _HELLO),
    **dict.fromkeys(("thanks", "thank you", "thanks a lot", "thank you so much", "great thanks"), _THANKS),
    **dict.fromkeys(("bye", "goodbye", "good night", "see you"), _BYE),
    **dict.fromkeys(("what can you do", "help"), _ABILITIES),
}


def quick_reply(text: str) -> str | None:
    """Return a ready-made reply, or None if the router should decide.

    Only whole messages match, so "hi, fix my code" still goes to the router.
    """
    words = re.findall(r"\w+", text.lower())
    return _REPLIES.get(" ".join(words))
