# orchestrator_supervised.py
import os
import sys
import asyncio
import uuid
from typing import Literal, Dict, Any, TypedDict, List

from pydantic import BaseModel, ValidationError, constr

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph.prebuilt import create_react_agent
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AnyMessage

from langchain_mcp_adapters.client import MultiServerMCPClient


# ---------- Pydantic-схемы для строгого роутинга и интентов ----------
class RouterOut(BaseModel):
    agent: Literal["math", "file"]

class MathIntent(BaseModel):
    operation: Literal["add", "multiply"]
    a: float
    b: float

class FileIntent(BaseModel):
    operation: Literal["read", "write"]
    path: constr(min_length=1)
    content: str | None = None


# ---------- Общий стейт графа ----------
class GraphState(TypedDict, total=False):
    messages: List[AnyMessage]
    route: Literal["math", "file"]


# ---------- Создание MCP инструментов и агентов ----------
async def build_subagents(llm: ChatOllama):
    """
    Возвращает:
      - два ReAct-агента (math_agent, file_agent),
      - клиентов MCP и списки их инструментов (на случай refresh).
    """
    math_mcp = MultiServerMCPClient({
        "math": {
            "command": sys.executable,
            "args": [str((os.path.dirname(__file__) or ".") + "/server_math.py")],
            "transport": "stdio",
        }
    })
    file_mcp = MultiServerMCPClient({
        "files": {
            "command": sys.executable,
            "args": [str((os.path.dirname(__file__) or ".") + "/server_files.py")],
            "transport": "stdio",
        }
    })

    math_tools = await math_mcp.get_tools()
    file_tools = await file_mcp.get_tools()

    math_agent = create_react_agent(
        model=llm,
        tools=math_tools,
        prompt=(
            "Вы — MathAgent. Решайте арифметические задачи (add/multiply). "
            "Всегда используйте предоставленные инструменты."
        ),
    )
    file_agent = create_react_agent(
        model=llm,
        tools=file_tools,
        prompt=(
            "Вы — FileAgent. Читайте и записывайте файлы ТОЛЬКО через инструменты. "
            "Работайте внутри ./data. Не придумывайте пути."
        ),
    )

    return {
        "math_agent": math_agent,
        "file_agent": file_agent,
        "math_mcp": math_mcp,
        "file_mcp": file_mcp,
        "math_tools": math_tools,
        "file_tools": file_tools,
    }


# ---------- Узлы графа ----------
def make_supervisor_node(base_llm: ChatOllama):
    """
    Супервизор: выбирает маршрут 'math' или 'file' c JSON-выводом, валидируем через Pydantic.
    """
    router_llm = base_llm.with_structured_output(RouterOut, method="json_mode")

    async def supervisor(state: GraphState) -> GraphState:
        last_user_text = ""
        # найдём последний HumanMessage
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                last_user_text = str(msg.content)
                break

        route = router_llm.invoke(
            f"Определи, какой агент решит запрос «{last_user_text}»: "
            f"'math' (арифметика add/multiply) или 'file' (чтение/запись файлов). Верни JSON."
        )
        try:
            validated = RouterOut(agent=route.agent)
            return {"route": validated.agent}
        except ValidationError as e:
            # дефолтно отправим к file (или можно оборвать)
            return {"route": "file"}

    return supervisor


def make_math_node(agent):
    async def run_math(state: GraphState) -> GraphState:
        result = await agent.ainvoke({"messages": state["messages"]})
        # result — словарь с ключом "messages" (агент уже добавил ответ)
        return {"messages": result["messages"]}
    return run_math


def make_file_node(agent):
    async def run_file(state: GraphState) -> GraphState:
        result = await agent.ainvoke({"messages": state["messages"]})
        return {"messages": result["messages"]}
    return run_file


# ---------- Сборка и запуск приложения ----------
async def build_app(llm: ChatOllama, checkpointer: SqliteSaver):
    sub = await build_subagents(llm)

    supervisor = make_supervisor_node(llm)
    math_node = make_math_node(sub["math_agent"])
    file_node = make_file_node(sub["file_agent"])

    graph = StateGraph(GraphState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("math", math_node)
    graph.add_node("file", file_node)

    # начальная точка
    graph.set_entry_point("supervisor")

    # условная маршрутизация
    def route_cond(state: GraphState):
        return state.get("route", "file")

    graph.add_conditional_edges(
        "supervisor",
        route_cond,
        {
            "math": "math",
            "file": "file",
        },
    )
    graph.add_edge("math", END)
    graph.add_edge("file", END)

    app = graph.compile(checkpointer=checkpointer)
    # прикладываем полезные объекты, чтобы можно было refresh-ить инструменты
    app._subagents = sub  # type: ignore[attr-defined]
    return app


# ---------- Утилиты CLI ----------
def print_tools(sub):
    print("\n[Tools/MathAgent]")
    for t in sub["math_tools"]:
        print(f" • {t.name} — {t.description}")
    print("[Tools/FileAgent]")
    for t in sub["file_tools"]:
        print(f" • {t.name} — {t.description}")
    print()

async def refresh_tools(app, llm: ChatOllama):
    sub = app._subagents
    sub["math_tools"] = await sub["math_mcp"].get_tools()
    sub["file_tools"] = await sub["file_mcp"].get_tools()
    sub["math_agent"] = create_react_agent(model=llm, tools=sub["math_tools"])
    sub["file_agent"] = create_react_agent(model=llm, tools=sub["file_tools"])
    print("Инструменты обновлены.")
    print_tools(sub)

def show_history(app, thread_id: str):
    try:
        state = app.get_state({"configurable": {"thread_id": thread_id}})
        msgs = state.values.get("messages", [])
        print(f"\nИстория (thread_id={thread_id}, {len(msgs)} сообщений):")
        for m in msgs:
            role = getattr(m, "type", "msg")
            content = getattr(m, "content", "")
            print(f"- {role}: {content}")
        print()
    except Exception as e:
        print("Не удалось получить историю:", e)


# ---------- Главный CLI-цикл со стримингом и трейсом ----------
async def main():
    print("Мультиагентная консоль: Supervisor + LangGraph ReAct + MCP + Ollama")
    print("Команды: tools | refresh | history | new <thread_id> | exit\n")

    # LLM Ollama
    llm = ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"), temperature=0)

    # Checkpointer для персистентности
    checkpointer = SqliteSaver.from_conn_string("state.sqlite")
    app = await build_app(llm, checkpointer)

    # текущая сессия (thread_id)
    thread_id = os.getenv("THREAD_ID") or str(uuid.uuid4())
    print(f"Текущий thread_id: {thread_id}")

    # служебный хелпер — стартовое состояние
    def base_state(msg_text: str) -> GraphState:
        return {"messages": [HumanMessage(content=msg_text)]}

    # REPL
    while True:
        text = input("Запрос > ").strip()
        if not text:
            continue

        if text.lower() in ("exit", "quit"):
            break

        if text.lower() == "tools":
            print_tools(app._subagents)
            continue

        if text.lower() == "refresh":
            await refresh_tools(app, llm)
            continue

        if text.lower() == "history":
            show_history(app, thread_id)
            continue

        if text.lower().startswith("new "):
            thread_id = text.split(" ", 1)[1].strip() or str(uuid.uuid4())
            print(f"Новый thread_id: {thread_id}")
            continue

        # ---------- запуск графа с потоковыми событиями ----------
        print("\n— stream —")
        async for ev in app.astream_events(
            base_state(text),
            config={"configurable": {"thread_id": thread_id}},
            version="v2",
        ):
            # печатаем ключевые события для «подробного трейса»
            t = ev.get("event", "")
            if t == "on_chat_model_stream":
                # поток токенов модели
                chunk = ev.get("data", {}).get("chunk", {})
                content = getattr(chunk, "content", None) or getattr(chunk, "text", "")
                if content:
                    print(content, end="", flush=True)
            elif t in ("on_tool_start", "on_tool_end"):
                name = ev.get("name", "")
                if t == "on_tool_start":
                    print(f"\n[tool:start] {name}")
                else:
                    print(f"[tool:end]   {name}")
            elif t == "on_chain_start":
                name = ev.get("name", "")
                print(f"\n[chain] {name} — start")
            elif t == "on_chain_end":
                name = ev.get("name", "")
                print(f"\n[chain] {name} — end")
        print("\n— end stream —\n")

        # после выполнения — покажем небольшой state dump
        try:
            state = app.get_state({"configurable": {"thread_id": thread_id}})
            msgs = state.values.get("messages", [])
            if msgs:
                last = msgs[-1]
                print("Последний ответ ассистента:")
                print(getattr(last, "content", last))
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(main())
