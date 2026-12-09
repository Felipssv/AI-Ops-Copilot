import json
import re
import time
from typing import Any
from uuid import uuid4

from ai_ops_copilot.agent.orchestration.context_resolver import resolve_question_context
from ai_ops_copilot.agent.orchestration.query_funnel import (
    apply_funnel_to_tool_request,
    build_query_funnel,
)
from ai_ops_copilot.agent.orchestration.result_slicer import slice_tool_result_for_llm
from ai_ops_copilot.agent.prompts import build_agent_system_prompt
from ai_ops_copilot.agent.runtime import LLMProvider
from ai_ops_copilot.agent.tools import AgentExecutionContext, ToolRegistry
from ai_ops_copilot.agent.validation import validate_final_turn
from ai_ops_copilot.domain.agent import (
    AgentResponse,
    AllowedToolName,
    ChatMessage,
    EvidenceItem,
    EvidenceType,
    LLMTurnResponse,
    ToolCallRecord,
)
from ai_ops_copilot.domain.exceptions import DomainError

_GROUP_LABEL_ALIASES: dict[str, tuple[str, ...]] = {
    "central": ("central", "centro"),
    "north": ("north", "norte"),
    "south": ("south", "sul"),
    "east": ("east", "leste"),
    "west": ("west", "oeste"),
    "meal": ("meal", "refeição", "refeicao"),
    "snack": ("snack", "lanche"),
    "drinks": ("drinks", "drink", "bebida", "bebidas"),
    "buffet": ("buffet",),
    "motorcycle": ("motorcycle", "moto", "motocicleta"),
    "scooter": ("scooter", "motoneta"),
    "electric_scooter": ("electric_scooter", "scooter elétrica", "scooter eletrica", "patinete"),
    "bicycle": ("bicycle", "bicicleta", "bike"),
    "sunny": ("sunny", "ensolarado", "sol"),
    "cloudy": ("cloudy", "nublado"),
    "windy": ("windy", "ventoso", "vento"),
    "fog": ("fog", "neblina", "nevoeiro"),
    "stormy": ("stormy", "tempestade", "chuvoso", "chuva"),
    "sandstorms": ("sandstorms", "tempestade de areia"),
    "true": ("true", "fim de semana", "finais de semana"),
    "false": ("false", "dias úteis", "dias uteis", "dia útil", "dia util"),
}


def _group_mentioned(text: str, group_value: str) -> bool:
    key = str(group_value).strip().lower()
    aliases = _GROUP_LABEL_ALIASES.get(key, (key,))
    for alias in aliases:
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text):
            return True
    return False


def _detect_answer_target_mismatch(
    answer: str,
    sliced_compare: dict[str, Any],
    full_results: list[dict[str, Any]],
) -> str | None:
    """Detecta troca de rótulo quando a resposta cita outro grupo concorrente no lugar de answer_target."""
    target = sliced_compare.get("answer_target")
    if not isinstance(target, dict) or "group" not in target:
        return None

    expected_group = str(target["group"])
    expected_val = target.get("value")
    lowered_answer = answer.lower()

    if _group_mentioned(lowered_answer, expected_group):
        return None

    for item in full_results:
        other_group = str(item.get("group", ""))
        if other_group and other_group.lower() != expected_group.lower():
            if _group_mentioned(lowered_answer, other_group):
                return (
                    f"Inconsistência factual detectada: segundo o cálculo determinístico em 'answer_target', "
                    f"o grupo exato é '{expected_group}' (valor {expected_val}), e NÃO '{other_group}'. "
                    f"Corrija 'answer' e 'evidence' citando EXATAMENTE o grupo '{expected_group}' "
                    f"e o valor {expected_val}."
                )
    return None


class AgentOrchestrator:
    """Coordena o ciclo pergunta -> ferramentas determinísticas -> validação -> resposta."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        max_tool_calls: int = 3,
        max_history_messages: int = 6,
        max_evidence_retries: int = 1,
        max_fidelity_retries: int = 1,
    ) -> None:
        self.llm_provider = llm_provider
        self.tool_registry = tool_registry
        self.max_tool_calls = max_tool_calls
        self.max_history_messages = max_history_messages
        self.max_evidence_retries = max_evidence_retries
        self.max_fidelity_retries = max_fidelity_retries

    def run(
        self,
        question: str,
        context: AgentExecutionContext,
        run_id: str | None = None,
        history: list[ChatMessage] | None = None,
    ) -> AgentResponse:
        resolved_run_id = run_id or f"run_{uuid4().hex[:12]}"
        start = time.perf_counter()

        system_prompt = build_agent_system_prompt(
            tools_spec=self.tool_registry.describe_tools(),
            dataset_id=context.dataset_id,
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
        ]
        if history:
            for msg in history[-self.max_history_messages :]:
                messages.append({"role": msg.role, "content": msg.content})

        resolved_question = resolve_question_context(question, history)
        funnel = build_query_funnel(resolved_question)
        prompt_question = resolved_question
        if funnel.schema_warning:
            prompt_question = (
                f"{resolved_question} "
                f"[ALERTA DE ESCOPO/SCHEMA: {funnel.schema_warning} "
                "NÃO chame nenhuma ferramenta! Retorne action='final_answer' explicando essa limitação e preencha 'limitations'.]"
            )
        elif funnel.is_prediction_intent:
            prompt_question = (
                f"{resolved_question} "
                "[Intenção detectada: predição de risco de pedido -> chame obrigatoriamente a ferramenta 'predict_delay_risk'!]"
            )
        elif (
            funnel.requested_group_by is not None
            or funnel.time_range.has_filter
            or funnel.dimension_filters
            or len(funnel.requested_metrics) > 1
        ):
            group_hint = (
                f"group_by='{funnel.requested_group_by}' -> use compare_groups, "
                if funnel.requested_group_by is not None
                else ""
            )
            prompt_question = (
                f"{resolved_question} "
                f"[Funil detectado: {group_hint}"
                f"tempo={funnel.time_range.model_dump(exclude_none=True)}, "
                f"filtros={funnel.dimension_filters}, metricas={funnel.requested_metrics}]"
            )
        messages.append(
            {"role": "user", "content": f"Pergunta do analista (dados): {prompt_question}"}
        )

        tool_calls: list[ToolCallRecord] = []
        evidence_retries = 0
        fidelity_retries = 0
        last_compare_check: tuple[dict[str, Any], list[dict[str, Any]]] | None = None

        for _ in range(
            self.max_tool_calls + self.max_evidence_retries + self.max_fidelity_retries + 1
        ):
            turn = self.llm_provider.generate_turn(messages)

            if turn.action == "call_tool":
                if turn.tool_call is None:
                    raise DomainError(
                        code="INVALID_AGENT_RESPONSE",
                        message="O modelo solicitou 'call_tool' sem preencher 'tool_call'.",
                    )

                if len(tool_calls) >= self.max_tool_calls:
                    duration_ms = int((time.perf_counter() - start) * 1000)
                    return AgentResponse(
                        run_id=resolved_run_id,
                        question=question,
                        dataset_id=context.dataset_id,
                        status="failed",
                        answer="Execução interrompida: limite máximo de chamadas de ferramentas atingido.",
                        limitations=["O agente atingiu o limite de 3 chamadas de ferramentas."],
                        tool_calls=tool_calls,
                        model_name=self.llm_provider.model_name,
                        total_duration_ms=duration_ms,
                    )

                call_id = f"call_{len(tool_calls) + 1}"
                funneled_request = apply_funnel_to_tool_request(turn.tool_call, funnel)
                try:
                    record = self.tool_registry.execute(
                        request=funneled_request,
                        context=context,
                        call_id=call_id,
                    )
                except DomainError as exc:
                    if exc.code == "INVALID_TOOL_ARGUMENTS":
                        messages.append(
                            {"role": "assistant", "content": turn.model_dump_json()}
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Erro de validação nos argumentos da ferramenta '{turn.tool_call.tool_name}': "
                                    f"{json.dumps(exc.details, ensure_ascii=False)}. "
                                    "Corrija os argumentos ou, se a coluna/valor não existir no schema, retorne 'final_answer' com 'limitations'."
                                ),
                            }
                        )
                        continue
                    raise
                tool_calls.append(record)

                focused_result = slice_tool_result_for_llm(record, resolved_question)
                if (
                    record.tool_name == AllowedToolName.COMPARE_GROUPS
                    and isinstance(focused_result.get("answer_target"), dict)
                    and isinstance(record.result.get("results"), list)
                ):
                    last_compare_check = (focused_result, record.result["results"])
                messages.append(
                    {"role": "assistant", "content": turn.model_dump_json()}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Dados filtrados da ferramenta '{record.tool_name}' "
                            f"(call_id='{record.call_id}'):\n"
                            f"{json.dumps(focused_result, ensure_ascii=False)}"
                        ),
                    }
                )
                continue

            if tool_calls:
                turn = self._normalize_evidence_references(turn, tool_calls)
            try:
                validate_final_turn(turn, tool_calls)
            except DomainError as exc:
                if (
                    exc.code == "INVALID_AGENT_EVIDENCE"
                    and not tool_calls
                    and evidence_retries < self.max_evidence_retries
                ):
                    evidence_retries += 1
                    messages.append(
                        {"role": "assistant", "content": turn.model_dump_json()}
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Erro de protocolo: você retornou 'final_answer' citando fatos "
                                "com 'result_reference', mas nenhuma ferramenta foi executada ainda. "
                                "Para consultar métricas operacionais, previsões ou avaliação do modelo de ML, "
                                "retorne action='call_tool' com a ferramenta adequada. "
                                "Caso a pergunta esteja fora do escopo ou incompleta, retorne 'final_answer' "
                                "usando apenas evidence do tipo 'limitation' (sem 'fact')."
                            ),
                        }
                    )
                    continue
                raise

            if last_compare_check is not None and fidelity_retries < self.max_fidelity_retries:
                sliced_cmp, full_cmp_results = last_compare_check
                mismatch_msg = _detect_answer_target_mismatch(
                    turn.answer or "",
                    sliced_cmp,
                    full_cmp_results,
                )
                if mismatch_msg is not None:
                    fidelity_retries += 1
                    messages.append(
                        {"role": "assistant", "content": turn.model_dump_json()}
                    )
                    messages.append({"role": "user", "content": mismatch_msg})
                    continue

            duration_ms = int((time.perf_counter() - start) * 1000)
            return AgentResponse(
                run_id=resolved_run_id,
                question=question,
                dataset_id=context.dataset_id,
                status="completed",
                answer=turn.answer or "",
                evidence=turn.evidence,
                limitations=turn.limitations,
                tool_calls=tool_calls,
                model_name=self.llm_provider.model_name,
                total_duration_ms=duration_ms,
            )

        duration_ms = int((time.perf_counter() - start) * 1000)
        return AgentResponse(
            run_id=resolved_run_id,
            question=question,
            dataset_id=context.dataset_id,
            status="failed",
            answer="Execução encerrada sem resposta final válida.",
            limitations=["Número máximo de iterações excedido."],
            tool_calls=tool_calls,
            model_name=self.llm_provider.model_name,
            total_duration_ms=duration_ms,
        )

    @staticmethod
    def _normalize_evidence_references(
        turn: LLMTurnResponse,
        tool_calls: list[ToolCallRecord],
    ) -> LLMTurnResponse:
        """Vincula evidências ao call_id real quando uma ferramenta já foi executada na rodada."""
        valid_ids = {tc.call_id for tc in tool_calls}
        by_tool_name = {tc.tool_name.value: tc.call_id for tc in tool_calls}
        last_call_id = tool_calls[-1].call_id

        if not turn.evidence and turn.answer:
            return turn.model_copy(
                update={
                    "evidence": [
                        EvidenceItem(
                            type=EvidenceType.FACT,
                            statement=turn.answer,
                            result_reference=last_call_id,
                        )
                    ]
                }
            )

        normalized_items: list[EvidenceItem] = []
        has_any_valid_ref = False
        for item in turn.evidence:
            ref = item.result_reference
            if ref in by_tool_name:
                ref = by_tool_name[ref]
            elif item.type == EvidenceType.FACT and (ref is None or ref not in valid_ids):
                ref = last_call_id
            if ref in valid_ids:
                has_any_valid_ref = True
            normalized_items.append(item.model_copy(update={"result_reference": ref}))

        if not has_any_valid_ref and normalized_items:
            normalized_items[0] = normalized_items[0].model_copy(
                update={"result_reference": last_call_id}
            )

        return turn.model_copy(update={"evidence": normalized_items})
