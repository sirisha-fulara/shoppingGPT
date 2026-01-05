import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = ChatGroq(
    model="llama3-8b-8192",
    temperature=0.9
)

PROMPT = PromptTemplate(
    input_variables=["category"],
    template="""
Create a short conversation in Vietnamese.
Category: {category}

Rules:
- 3–4 turns
- Natural dialogue
- Label speaker as Human / AI
"""
)

def generate(category: str):
    return llm.invoke(PROMPT.format(category=category)).content


def main():
    data = []

    for _ in range(50):
        data.append({
            "category": "product",
            "conversation": generate("product")
        })
        data.append({
            "category": "chitchat",
            "conversation": generate("chitchat")
        })

    with open("synthetic_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("✅ Synthetic data generated")


if __name__ == "__main__":
    main()
