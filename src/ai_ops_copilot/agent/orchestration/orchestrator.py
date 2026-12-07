import json
import time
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
    ChatMessage,
    EvidenceItem,
    EvidenceType,
    LLMTurnResponse,
    ToolCallRecord,
)
from ai_ops_copilot.domain.exceptions import DomainError


class AgentOrchestrator:
    """Coordena o ciclo pergunta -> ferramentas determinísticas -> validação -> resposta."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        max_tool_calls: int = 3,
        max_history_messages: int = 6,
        max_evidence_retries: int = 1,
    ) -> None:
        self.llm_provider = llm_provider
        self.tool_registry = tool_registry
        self.max_tool_calls = max_tool_calls
        self.max_history_messages = max_history_messages
        self.max_evidence_retries = max_evidence_retries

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
        elif funnel.time_range.has_filter or funnel.dimension_filters or len(funnel.requested_metrics) > 1:
            prompt_question = (
                f"{resolved_question} "
                f"[Funil detectado: tempo={funnel.time_range.model_dump(exclude_none=True)}, "
                f"filtros={funnel.dimension_filters}, metricas={funnel.requested_metrics}]"
            )
        messages.append(
            {"role": "user", "content": f"Pergunta do analista (dados): {prompt_question}"}
        )

        tool_calls: list[ToolCallRecord] = []
        evidence_retries = 0

        for _ in range(self.max_tool_calls + self.max_evidence_retries + 1):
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
