import json
import time
from uuid import uuid4

from ai_ops_copilot.agent.orchestration.context_resolver import resolve_question_context
from ai_ops_copilot.agent.orchestration.result_slicer import slice_tool_result_for_llm
from ai_ops_copilot.agent.orchestration.time_resolver import resolve_time_expression
from ai_ops_copilot.agent.prompts import build_agent_system_prompt
from ai_ops_copilot.agent.runtime import LLMProvider
from ai_ops_copilot.agent.tools import AgentExecutionContext, ToolRegistry
from ai_ops_copilot.agent.validation import validate_final_turn
from ai_ops_copilot.domain.agent import AgentResponse, ChatMessage, ToolCallRecord
from ai_ops_copilot.domain.exceptions import DomainError


class AgentOrchestrator:
    """Coordena o ciclo pergunta -> ferramentas determinísticas -> validação -> resposta."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        tool_registry: ToolRegistry,
        max_tool_calls: int = 3,
        max_history_messages: int = 6,
    ) -> None:
        self.llm_provider = llm_provider
        self.tool_registry = tool_registry
        self.max_tool_calls = max_tool_calls
        self.max_history_messages = max_history_messages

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
        time_range = resolve_time_expression(resolved_question)
        if time_range.has_filter:
            resolved_question = (
                f"{resolved_question} "
                f"[Filtro temporal detectado: {time_range.model_dump(exclude_none=True)}]"
            )
        messages.append(
            {"role": "user", "content": f"Pergunta do analista (dados): {resolved_question}"}
        )

        tool_calls: list[ToolCallRecord] = []

        for _ in range(self.max_tool_calls + 1):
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
                record = self.tool_registry.execute(
                    request=turn.tool_call,
                    context=context,
                    call_id=call_id,
                )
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

            validate_final_turn(turn, tool_calls)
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
