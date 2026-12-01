from ai_ops_copilot.domain.agent import ChatMessage

_FOLLOW_UP_PREFIXES = (
    "e ",
    "e a ",
    "e o ",
    "e as ",
    "e os ",
    "e na ",
    "e no ",
    "e por ",
    "e em ",
    "mas ",
    "agora ",
)


def is_follow_up_question(question: str) -> bool:
    """Identifica perguntas curtas ou elípticas que dependem do turno anterior."""
    normalized = " ".join(question.strip().lower().split())
    if not normalized:
        return False
    words = normalized.split(" ")
    if len(words) <= 5:
        return True
    return normalized.startswith(_FOLLOW_UP_PREFIXES)


def resolve_question_context(
    question: str,
    history: list[ChatMessage] | None,
) -> str:
    """Reescreve perguntas de continuação incorporando a última pergunta do usuário."""
    if not history or not is_follow_up_question(question):
        return question

    last_user_question = next(
        (msg.content for msg in reversed(history) if msg.role == "user"),
        None,
    )
    if not last_user_question:
        return question

    return f"{question} [Continuação da pergunta anterior: '{last_user_question}']"
