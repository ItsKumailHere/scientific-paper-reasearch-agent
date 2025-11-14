"""
llm_logic.py

A testable, standalone copy of the LLM/agentic logic from main.py.
- Provides pydantic output models used for structured LLM responses.
- Exposes an LLMAgent class that contains the node functions from the workflow
  (decision_making_node, planning_node, tools_node, agent_node, should_continue,
  judge_node, final_answer_router) but accepts injected LLM instances and tools.
- Includes a MockLLM implementation to run local tests without external APIs.

Usage example:
    from llm_logic import build_agent_with_mocks, MockLLM
    agent = build_agent_with_mocks()
    state = {"messages": [AIMessage(content="Please find papers about X")]}
    out = agent.decision_making_node(state)

This file purposely does not change `main.py`.
"""

import json
from typing import List, Optional, Sequence, Dict, Any

from pydantic import BaseModel, Field

# Try to import the same message classes used in main.py; if not available, define
# tiny stand-ins so this module can be imported for tests.
try:
    from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage, AIMessage
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.tools import tool
except Exception:
    # Minimal message-like classes for local testing
    class BaseMessage:
        def __init__(self, content: str):
            self.content = content

    class SystemMessage(BaseMessage):
        pass

    class ToolMessage(BaseMessage):
        def __init__(self, content: str, name: Optional[str] = None, tool_call_id: Optional[str] = None):
            super().__init__(content)
            self.name = name
            self.tool_call_id = tool_call_id

    class AIMessage(BaseMessage):
        def pretty_print(self):
            print(self.content)

# Define the structured models used by the original workflow
class SearchPapersInput(BaseModel):
    query: str = Field(description="The query to search for on the selected archive.")
    max_papers: int = Field(default=1, ge=1, le=10)

class DecisionMakingOutput(BaseModel):
    requires_research: bool = Field(..., description="Whether the user query requires research or not.")
    answer: Optional[str] = Field(default=None, description="Direct answer if no research needed")

class JudgeOutput(BaseModel):
    is_good_answer: bool = Field(..., description="Whether the answer is good or not.")
    feedback: Optional[str] = Field(default=None, description="Feedback if the answer isn't good")

# Small helper to format tools when used in prompts
def format_tools_description(tools: List[Any]) -> str:
    lines = []
    for t in tools:
        name = getattr(t, "name", getattr(t, "__name__", str(t)))
        desc = getattr(t, "description", getattr(t, "__doc__", ""))
        args = getattr(t, "args", None)
        lines.append(f"- {name}: {desc}\n Input arguments: {args}")
    return "\n\n".join(lines)


# Mock LLM implementation to enable local testing without external networks
class MockLLM:
    """A tiny mock LLM that mimics the interface used in main.py.

    - invoke(messages) -> returns either an AIMessage or a structured Pydantic model (if configured)
    - with_structured_output(model) -> returns a MockLLM that will emit that model when invoked
    - bind_tools(tools) -> returns a MockLLM aware of tools (unused by the mock)

    The mock returns simple deterministic outputs (non-empty) so you can unit test
    control flow and node logic independent of the real LLM.
    """

    def __init__(self, name: str = "mock", structured_model: Optional[type] = None, tools: Optional[List[Any]] = None):
        self.name = name
        self.structured_model = structured_model
        self.tools = tools or []

    def invoke(self, messages: Sequence[BaseMessage]):
        # If a structured model is set, construct a simple valid instance
        if self.structured_model is not None:
            # Heuristic behavior depending on the model type
            if self.structured_model is DecisionMakingOutput:
                # If the last message contains the word 'find' or 'download', request research
                content = getattr(messages[-1], "content", "") if messages else ""
                requires = any(w in content.lower() for w in ("find", "download", "papers", "summar"))
                return DecisionMakingOutput(requires_research=requires, answer=(None if requires else "Mock direct answer"))
            if self.structured_model is JudgeOutput:
                # Return good answer by default
                return JudgeOutput(is_good_answer=True, feedback=None)
            # Generic fallback: instantiate with no-args
            try:
                return self.structured_model()
            except Exception:
                # Last-resort: return a dict-like object
                return None

        # Default non-structured return: return an AIMessage with non-empty content
        return AIMessage(content="[mock] LLM response to: " + (getattr(messages[-1], "content", "") if messages else "(no input)"))

    def with_structured_output(self, model: type):
        return MockLLM(name=self.name + "_structured", structured_model=model, tools=self.tools)

    def bind_tools(self, tools: List[Any]):
        return MockLLM(name=self.name + "_bound", structured_model=self.structured_model, tools=tools)


class LLMAgent:
    """Container for the agentic/LLM node functions.

    This class doesn't compile the StateGraph — it provides the node functions and
    LLM bindings so you can unit test each node separately.
    """

    def __init__(self,
                 base_llm,
                 decision_making_llm,
                 agent_llm,
                 judge_llm,
                 tools: Optional[List[Any]] = None,
                 decision_making_prompt: str = "",
                 planning_prompt: str = "",
                 agent_prompt: str = "",
                 judge_prompt: str = ""):
        self.base_llm = base_llm
        self.decision_making_llm = decision_making_llm
        self.agent_llm = agent_llm
        self.judge_llm = judge_llm
        self.tools = tools or []
        self.tools_dict = {getattr(t, "name", getattr(t, "__name__", str(t))): t for t in self.tools}
        self.decision_making_prompt = decision_making_prompt
        self.planning_prompt = planning_prompt
        self.agent_prompt = agent_prompt
        self.judge_prompt = judge_prompt

    # Node functions copied/adapted from main.py
    def decision_making_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        system_prompt = SystemMessage(content=self.decision_making_prompt)
        response = self.decision_making_llm.invoke([system_prompt] + state.get("messages", []))
        # response expected to be DecisionMakingOutput-like
        output: Dict[str, Any] = {"requires_research": getattr(response, "requires_research", False)}
        if getattr(response, "answer", None):
            output["messages"] = [AIMessage(content=response.answer)]
        return output

    def planning_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        system_prompt = SystemMessage(content=self.planning_prompt.format(tools=format_tools_description(self.tools)))
        response = self.base_llm.invoke([system_prompt] + state.get("messages", []))
        return {"messages": [response]}

    def tools_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        outputs = []
        # The plan should be the last message and include tool_calls attribute (list)
        last = state.get("messages", [])[-1]
        tool_calls = getattr(last, "tool_calls", []) or []
        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            args = tool_call.get("args", {})
            tool = self.tools_dict.get(tool_name)
            if not tool:
                outputs.append(ToolMessage(content=json.dumps({"error": f"Tool {tool_name} not found"}), name=tool_name, tool_call_id=tool_call.get("id")))
                continue
            try:
                result = tool.invoke(args)
            except Exception as e:
                result = {"error": str(e)}
            outputs.append(ToolMessage(content=json.dumps(result), name=tool_name, tool_call_id=tool_call.get("id")))
        return {"messages": outputs}

    def agent_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        system_prompt = SystemMessage(content=self.agent_prompt)
        response = self.agent_llm.invoke([system_prompt] + state.get("messages", []))
        return {"messages": [response]}

    def should_continue(self, state: Dict[str, Any]) -> str:
        messages = state.get("messages", [])
        if not messages:
            return "end"
        last_message = messages[-1]
        # Continue if there are tool calls
        return "continue" if getattr(last_message, "tool_calls", None) else "end"

    def judge_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        num_feedback_requests = state.get("num_feedback_requests", 0)
        if num_feedback_requests >= 2:
            return {"is_good_answer": True, "num_feedback_requests": num_feedback_requests}

        system_prompt = SystemMessage(content=self.judge_prompt)
        try:
            response = self.judge_llm.invoke([system_prompt] + state.get("messages", []))
        except Exception as e:
            return {
                "is_good_answer": False,
                "num_feedback_requests": num_feedback_requests + 1,
                "messages": [AIMessage(content="LLM judge failed — please review the answer and provide feedback.")]
            }

        if response is None or not hasattr(response, "is_good_answer"):
            return {
                "is_good_answer": False,
                "num_feedback_requests": num_feedback_requests + 1,
                "messages": [AIMessage(content="Could not automatically judge the answer; please provide human feedback.")]
            }

        output = {
            "is_good_answer": response.is_good_answer,
            "num_feedback_requests": num_feedback_requests + 1
        }
        if getattr(response, "feedback", None):
            output["messages"] = [AIMessage(content=response.feedback)]
        return output

    def final_answer_router(self, state: Dict[str, Any]) -> str:
        return "end" if state.get("is_good_answer") else "planning"


# Factory helper to quickly build an LLMAgent using MockLLM instances for local tests
def build_agent_with_mocks(tools: Optional[List[Any]] = None,
                           decision_making_prompt: str = "",
                           planning_prompt: str = "{tools}",
                           agent_prompt: str = "",
                           judge_prompt: str = "") -> LLMAgent:
    base = MockLLM()
    decision_making_llm = base.with_structured_output(DecisionMakingOutput)
    agent_llm = base.bind_tools(tools or [])
    judge_llm = base.with_structured_output(JudgeOutput)
    return LLMAgent(base, decision_making_llm, agent_llm, judge_llm, tools=tools,
                    decision_making_prompt=decision_making_prompt,
                    planning_prompt=planning_prompt,
                    agent_prompt=agent_prompt,
                    judge_prompt=judge_prompt)


# If run directly, demonstrate the nodes' behavior with simple mocked inputs
if __name__ == "__main__":
    agent = build_agent_with_mocks()
    state = {"messages": [AIMessage(content="Find and summarize papers about transformer protein folding")], "num_feedback_requests": 0}

    print("--- decision_making_node output ---")
    print(agent.decision_making_node(state))

    print("--- planning_node output ---")
    print(agent.planning_node(state))

    print("--- judge_node output ---")
    print(agent.judge_node(state))


def build_agent_from_base_llm(base_llm, tools: Optional[List[Any]] = None,
                             decision_making_prompt: str = "",
                             planning_prompt: str = "{tools}",
                             agent_prompt: str = "",
                             judge_prompt: str = "") -> LLMAgent:
    """Build an LLMAgent from an existing base LLM instance.

    This function mirrors how `main.py` constructs the per-node LLMs from a
    single `base_llm`. It does NOT import or execute `main.py` (which may
    contain top-level execution). Instead, pass in the already-created
    LLM objects or a `base_llm` compatible with `.with_structured_output()` and
    `.bind_tools()`.

    Example:
        from langchain_google_genai import ChatGoogleGenerativeAI
        base = ChatGoogleGenerativeAI(...)
        agent = build_agent_from_base_llm(base, tools=[...])
    """
    if base_llm is None:
        raise ValueError("base_llm must be provided")

    decision_making_llm = base_llm.with_structured_output(DecisionMakingOutput)
    agent_llm = base_llm.bind_tools(tools or [])
    judge_llm = base_llm.with_structured_output(JudgeOutput)

    return LLMAgent(base_llm, decision_making_llm, agent_llm, judge_llm,
                    tools=tools,
                    decision_making_prompt=decision_making_prompt,
                    planning_prompt=planning_prompt,
                    agent_prompt=agent_prompt,
                    judge_prompt=judge_prompt)


def build_agent_from_main_objects(decision_making_llm, agent_llm, judge_llm, tools: Optional[List[Any]] = None,
                                  decision_making_prompt: str = "",
                                  planning_prompt: str = "{tools}",
                                  agent_prompt: str = "",
                                  judge_prompt: str = "") -> LLMAgent:
    """Construct an LLMAgent from the already-prepared per-node LLM objects.

    Use this if you already have `decision_making_llm`, `agent_llm`, and
    `judge_llm` created (for example, by code in `main.py`), but want to run
    the agent logic in isolation. This avoids importing `main.py` which may
    execute heavy top-level code.
    """
    # base_llm is optional here; keep None so calls that rely on base_llm
    # (planning_node) can be disabled or provided separately by tests.
    return LLMAgent(None, decision_making_llm, agent_llm, judge_llm,
                    tools=tools,
                    decision_making_prompt=decision_making_prompt,
                    planning_prompt=planning_prompt,
                    agent_prompt=agent_prompt,
                    judge_prompt=judge_prompt)


def build_agent_from_env(api_key: Optional[str] = None, tools: Optional[List[Any]] = None,
                       decision_making_prompt: str = "",
                       planning_prompt: str = "{tools}",
                       agent_prompt: str = "",
                       judge_prompt: str = "") -> LLMAgent:
    """Convenience: create a live ChatGoogleGenerativeAI from ENV/API key and
    return an LLMAgent configured like `main.py` would.

    This will attempt to import `ChatGoogleGenerativeAI` from
    `langchain_google_genai`. If that package is not available, a
    RuntimeError is raised.
    """
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except Exception as e:
        raise RuntimeError("langchain_google_genai is not available: " + str(e))

    # prefer explicit key, fall back to environment variable if available
    import os
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("API key is required (pass api_key or set GEMINI_API_KEY in env)")

    base = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.0, google_api_key=key)
    return build_agent_from_base_llm(base, tools=tools,
                                     decision_making_prompt=decision_making_prompt,
                                     planning_prompt=planning_prompt,
                                     agent_prompt=agent_prompt,
                                     judge_prompt=judge_prompt)