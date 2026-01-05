from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from shoppinggpt.router.consine_algo_semantic import SemanticRouter
from shoppinggpt.chain import create_chitchat_chain
from shoppinggpt.agent import ShoppingAgent

# Load env once
load_dotenv()

# LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0
)

router = SemanticRouter()
agent = ShoppingAgent(llm)
chitchat_chain = create_chitchat_chain(llm)

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/get", methods=["GET"])
def get_bot_response():
    query = request.args.get("msg")
    if not query:
        return jsonify({"response": "Empty message", "type": "error"})

    route = router.guide(query)

    if route == "products":
        response = agent.invoke(query)
    else:
        response = chitchat_chain.invoke({"input": query})["text"]

    return jsonify({
        "response": response,
        "type": route
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
