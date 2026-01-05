# shoppinggpt/chain.py

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda


def create_chitchat_chain(llm):
    prompt = PromptTemplate(
        input_variables=["input"],
        template="""
You are a friendly and helpful AI assistant for an online fashion store.
Keep the conversation casual and engaging.
Whenever possible, gently relate the conversation to fashion.

User: {input}
AI:
"""
    )

    # Runnable pipeline (Prompt → LLM)
    chain = prompt | llm

    # Wrap to return plain text instead of AIMessage
    return chain | RunnableLambda(lambda x: x.content)
