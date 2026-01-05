from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from shoppinggpt.router.consine_algo_semantic import SemanticRouter

from shoppinggpt.chain import create_chitchat_chain
from shoppinggpt.agent import ShoppingAgent

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0
)

router = SemanticRouter()
agent = ShoppingAgent(llm)
chitchat_chain = create_chitchat_chain(llm)


def main():
    print("🛍️ ShoppingGPT CLI (type 'exit' to quit)\n")

    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break

        route = router.guide(query)

        if route == "products":
            answer = agent.invoke(query)
        else:
            answer = chitchat_chain.invoke({"input": query})["text"]

        print(f"AI ({route}): {answer}\n")


if __name__ == "__main__":
    main()
