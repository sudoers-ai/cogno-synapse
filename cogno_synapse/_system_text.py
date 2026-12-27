"""
cogno_synapse._system_text — the system messages of a conversation, for a provider that takes one text.

A list of messages may carry several system messages, anywhere in it: who the assistant is at the top
and, after the user's message, a note about a call that already ran. Anthropic, Bedrock and Gemini take
the system text outside the conversation, so what they are sent is all of them, as one text.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

_BLANK_LINE = "\n\n"


def _texts(content: Any) -> "list[str]":
    """What ``content`` says: itself, or the text of each of its parts. A blank one says nothing."""
    parts = content if isinstance(content, (list, tuple)) else [content]
    texts = [part.get("text") if isinstance(part, Mapping) else part for part in parts]
    return [text for text in texts if isinstance(text, str) and text.strip()]


def system_text_of(messages: "Iterable[Mapping[str, Any]]", *, takes_parts: bool = False) -> Any:
    """Every system message of ``messages``, in order, with a blank line between two of them.

    One alone comes back as it was written, to the last space; with none, the answer is ``""``. One that
    says nothing adds nothing to the others, and a content in parts gives the text of each part.

    ``takes_parts`` is for a provider whose system text may also be a list of parts: one message alone is
    then handed on as that list, with the cache marker its caller may have put in it."""
    contents = [message.get("content") for message in messages if message.get("role") == "system"]
    if len(contents) > 1:                         # a blank one does not make the other share its place
        contents = [content for content in contents if _texts(content)]
    if len(contents) == 1 and (takes_parts or isinstance(contents[0], str)):
        return contents[0] or ""
    return _BLANK_LINE.join(text for content in contents for text in _texts(content))
