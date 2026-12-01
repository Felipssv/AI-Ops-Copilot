from ai_ops_copilot.domain.agent import (
    EvidenceType,
    LLMTurnResponse,
    ToolCallRecord,
)
from ai_ops_copilot.domain.exceptions import DomainError


def validate_final_turn(
    turn: LLMTurnResponse,
    tool_calls: list[ToolCallRecord],
) -> None:
    """Garante rastreabilidade de evidências e impede fatos sem referência de ferramenta."""
    if not turn.answer or not turn.answer.strip():
        raise DomainError(
            code="INVALID_AGENT_RESPONSE",
            message="A resposta final do agente não pode ser vazia.",
        )

    valid_call_ids = {record.call_id for record in tool_calls}

    for item in turn.evidence:
        if item.type == EvidenceType.FACT:
            if not item.result_reference or item.result_reference not in valid_call_ids:
                raise DomainError(
                    code="INVALID_AGENT_EVIDENCE",
                    message="Todo fato citado pelo agente deve referenciar um call_id válido.",
                    details={
                        "statement": item.statement,
                        "result_reference": item.result_reference,
                        "valid_call_ids": sorted(valid_call_ids),
                    },
                )

    if tool_calls:
        has_linked_evidence = any(
            item.result_reference in valid_call_ids for item in turn.evidence
        )
        if not has_linked_evidence:
            raise DomainError(
                code="INVALID_AGENT_EVIDENCE",
                message="Respostas baseadas em ferramentas devem incluir ao menos uma evidência vinculada via result_reference.",
                details={"valid_call_ids": sorted(valid_call_ids)},
            )
