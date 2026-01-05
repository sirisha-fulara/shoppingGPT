# shoppinggpt/agent.py

from typing import List, Dict, Any
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from shoppinggpt.tool.product_search import product_search_tool
from shoppinggpt.tool.policy_search import policy_search_tool


class ShoppingAgent:
    def __init__(self, llm):
        self.llm = llm

        # Register tools
        self.tools: List[BaseTool] = [
            product_search_tool,
            policy_search_tool
        ]

        # Bind tools to LLM (CRITICAL)
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        # Tool lookup
        self.tool_map = {tool.name: tool for tool in self.tools}

    def invoke(self, query: str) -> str:
        # Step 1: Ask LLM
        response = self.llm_with_tools.invoke([
            HumanMessage(content=query)
        ])

        # Step 2: If no tool call → normal response
        if not response.tool_calls:
            return response.content

        # Step 3: Execute tool(s)
        messages = [response]

        for call in response.tool_calls:
            tool = self.tool_map.get(call["name"])
            if not tool:
                continue

            tool_result = tool.invoke(call["args"])

            messages.append(
                ToolMessage(
                    tool_call_id=call["id"],
                    content=str(tool_result)
                )
            )

        # Step 4: Final response from LLM
        final_response = self.llm.invoke(messages)
        return final_response.content
