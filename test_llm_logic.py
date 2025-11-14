import pytest
from llm_logic import build_agent_with_mocks, AIMessage


def test_decision_making_requires_research_true():
    agent = build_agent_with_mocks()
    state = {"messages": [AIMessage(content="Find papers about X")]}
    out = agent.decision_making_node(state)
    assert out["requires_research"] is True


def test_decision_making_requires_research_false():
    agent = build_agent_with_mocks()
    state = {"messages": [AIMessage(content="What's the capital of France?")]}
    out = agent.decision_making_node(state)
    assert out["requires_research"] is False
    assert "messages" in out
    assert out["messages"][0].content == "Mock direct answer"


def test_planning_node_returns_message():
    agent = build_agent_with_mocks()
    state = {"messages": [AIMessage(content="Plan something") ]}
    out = agent.planning_node(state)
    assert "messages" in out
    msg = out["messages"][0]
    assert hasattr(msg, "content") and isinstance(msg.content, str) and len(msg.content) > 0


def test_judge_node_good_answer():
    agent = build_agent_with_mocks()
    state = {"messages": [AIMessage(content="Some answer")], "num_feedback_requests": 0}
    out = agent.judge_node(state)
    assert out["is_good_answer"] is True
