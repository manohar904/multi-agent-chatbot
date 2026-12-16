"""All specialist agents.

To add one, create app/agents/<name>_agent.py and add it to the tuple below.
The router prompt, the routing options and the graph are all built from this registry.
"""

from app.agents.base import Agent
from app.agents.coding_agent import coding_agent
from app.agents.document_agent import document_agent
from app.agents.math_agent import math_agent
from app.agents.research_agent import research_agent
from app.agents.travel_agent import travel_agent
from app.agents.writing_agent import writing_agent

AGENTS: dict[str, Agent] = {
    agent.name: agent
    for agent in (
        coding_agent,
        research_agent,
        math_agent,
        travel_agent,
        writing_agent,
        document_agent,
    )
}

# Used when the router's answer can't be understood.
FALLBACK_AGENT = research_agent.name
