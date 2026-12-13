"""Frozen LightGBM + Ollama agent. Run python -m doc_review_agent.agent scan <folder>, ask <question>, or graph."""
import json
import os
import sys
from typing import Annotated, TypedDict

import requests
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from doc_review_agent import tools

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
MAX_STEPS = 5
SYSTEM = (
    "You assist a fraud analyst reviewing identity documents. The frozen LightGBM classifier "
    "extracts 295 team features and a deterministic policy makes each decision. Never override "
    "decisions or invent scores, metrics, tamper types, or edited locations. Scores are uncalibrated; "
    "they are not verified probabilities of real-world fraud. The benchmark contains synthetic IDNet "
    "documents across configured RUS, WV, and GRC categories and simulated edits. Real customer "
    "documents and unseen fraud types are not validated. Use tools for facts and answer briefly. "
    "A separate ResNet50 encoder and trained head predicts document category only. Never treat category as proof of authenticity. "
    "Missing thresholds, missing type weights or uncertain category route to review. "
    "This inference-only app does not train or generate datasets. A separate training workspace "
    "does not replace the frozen primary model."
)


def ollama_status(url=OLLAMA_URL, model=OLLAMA_MODEL):
    try:
        response = requests.get(f"{url}/api/tags", timeout=3)
        response.raise_for_status()
        names = [m["name"] for m in response.json().get("models", [])]
    except Exception:
        return False, False, f"Ollama unavailable at {url}; start Ollama to enable explanations."
    installed = any(n == model or (":" not in model and n.split(":")[0] == model) for n in names)
    return True, installed, (f"Ollama ready: {model}" if installed else f"Install the model with: ollama pull {model}")


def _llm(model, url, with_tools):
    llm = ChatOllama(model=model, base_url=url, temperature=0)
    return llm.bind_tools(tools.TOOL_SCHEMAS) if with_tools else llm


def summarize_offline(results):
    counts = {}
    for r in results:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    lines = [f"{len(results)} document(s): " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))]
    for r in results:
        text = f"error ({r['error']})" if r["decision"] == "error" else f"{r['decision']} (fake-class score {r['fake_probability']:.3f})"
        lines.append(f"- {os.path.basename(r['file'])}: {text}")
    return "\n".join(lines)


class PipelineState(TypedDict, total=False):
    paths: list
    model: str
    url: str
    weights: str
    results: list
    llm_ready: bool
    summary: str
    llm_used: bool


def _classify(state):
    results = [tools.classify_document(p, state["weights"]) for p in state["paths"]]
    tools.log_results(results)
    return {"results": results}


def _check_llm(state):
    running, installed, _ = ollama_status(state["url"], state["model"])
    return {"llm_ready": running and installed}


def _route_llm(state):
    return "summarize_llm" if state["llm_ready"] else "summarize_offline"


def _summarize_llm(state):
    try:
        message = _llm(state["model"], state["url"], False).invoke([
            SystemMessage(SYSTEM), HumanMessage("Summarize these decisions in 2-3 sentences. "
                "Explain actions using the supplied scores and thresholds only; do not infer visual evidence.\n" +
                json.dumps({"thresholds": "Use review_lower/review_upper on each result; absent means no active policy",
                            "results": state["results"]}, default=str))])
        return {"summary": message.content.strip(), "llm_used": True}
    except Exception as e:
        return {"summary": summarize_offline(state["results"]) + f"\n(LLM unavailable: {e})", "llm_used": False}


def _summarize_offline(state):
    return {"summary": summarize_offline(state["results"]), "llm_used": False}


def build_pipeline_graph():
    g = StateGraph(PipelineState)
    for name, node in (("classify", _classify), ("check_llm", _check_llm),
                       ("summarize_llm", _summarize_llm), ("summarize_offline", _summarize_offline)):
        g.add_node(name, node)
    g.add_edge(START, "classify")
    g.add_edge("classify", "check_llm")
    g.add_conditional_edges("check_llm", _route_llm, ["summarize_llm", "summarize_offline"])
    g.add_edge("summarize_llm", END)
    g.add_edge("summarize_offline", END)
    return g.compile()


_pipeline_graph = None


def pipeline(paths, model=OLLAMA_MODEL, url=OLLAMA_URL, weights=tools.DEFAULT_WEIGHTS):
    global _pipeline_graph
    _pipeline_graph = _pipeline_graph or build_pipeline_graph()
    out = _pipeline_graph.invoke({"paths": [str(p) for p in paths], "model": model,
                                  "url": url, "weights": str(weights)})
    return out["results"], out["summary"], out["llm_used"]


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def _tool_node(state):
    messages = []
    for call in state["messages"][-1].tool_calls:
        name, args = call["name"], call.get("args") or {}
        try:
            result = tools.TOOL_FUNCS[name](**args)
        except Exception as e:
            result = {"error": f"{type(e).__name__}: {e}"}
        messages.append(ToolMessage(content=json.dumps(result, default=str), tool_call_id=call["id"], name=name))
    return {"messages": messages}


def _route_agent(state):
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else END


def build_chat_graph(model=OLLAMA_MODEL, url=OLLAMA_URL):
    llm = _llm(model, url, True)
    g = StateGraph(ChatState)
    g.add_node("agent", lambda state: {"messages": [llm.invoke(state["messages"])]})
    g.add_node("tools", _tool_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", _route_agent, ["tools", END])
    g.add_edge("tools", "agent")
    return g.compile()


def chat(question, model=OLLAMA_MODEL, url=OLLAMA_URL):
    try:
        state = build_chat_graph(model, url).invoke(
            {"messages": [SystemMessage(SYSTEM), HumanMessage(question)]},
            {"recursion_limit": 2 * MAX_STEPS + 1})
    except GraphRecursionError:
        return "Stopped after too many tool calls.", []
    trace = [{"tool": c["name"], "args": c.get("args") or {}}
             for m in state["messages"] if isinstance(m, AIMessage) for c in (m.tool_calls or [])]
    return state["messages"][-1].content.strip(), trace


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("scan", "ask", "graph"):
        sys.exit(__doc__)
    if sys.argv[1] == "graph":
        print(build_pipeline_graph().get_graph().draw_mermaid())
        print(build_chat_graph().get_graph().draw_mermaid())
    elif len(sys.argv) < 3:
        sys.exit("Supply a folder after scan, or a question after ask.")
    elif sys.argv[1] == "scan":
        folder = tools.safe_path(sys.argv[2])
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in tools.IMAGE_EXT)
        print(pipeline(paths)[1])
    else:
        answer, trace = chat(" ".join(sys.argv[2:]))
        print(answer)
        print("tools used:", [t["tool"] for t in trace])
