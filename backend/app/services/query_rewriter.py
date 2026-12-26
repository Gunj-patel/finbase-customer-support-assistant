
import re


FOLLOW_UP_PATTERNS = [
    r"^what about\b",
    r"^how about\b",
    r"^and\b",
    r"^what if\b",
    r"^how much\b",
    r"^how long\b",
    r"^what is the rate\b",
    r"^does it\b",
    r"^is it\b",
    r"^can i\b",
    r"^what about that\b",
    r"^for how long\b"
]


def rewrite_query(
    question: str,
    history: list
) -> str:
    """
    Convert simple follow-up questions into standalone queries
    using the most recent conversation context.

    This is a lightweight, rule-based rewriter.
    It does not call an LLM.
    """

    question = question.strip()

    if not history:
        return question

    normalized_question = question.lower().strip()

    is_follow_up = any(
        re.search(pattern, normalized_question)
        for pattern in FOLLOW_UP_PATTERNS
    )

    if not is_follow_up:
        return question

    previous_user_questions = [
        message.content
        if hasattr(message, "content")
        else message["content"]
        for message in history
        if (
            message.role == "user"
            if hasattr(message, "role")
            else message.get("role") == "user"
        )
    ]

    if not previous_user_questions:
        return question

    previous_question = previous_user_questions[-1]

    return (
        f"{previous_question} "
        f"Follow-up question: {question}"
    )
