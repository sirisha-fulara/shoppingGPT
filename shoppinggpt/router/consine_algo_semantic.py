# consine_algo_semantic.py
import numpy as np
from shoppinggpt.config import EMBEDDINGS

PRODUCT_ROUTE = "products"
CHITCHAT_ROUTE = "chitchat"


def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


class SemanticRouter:
    def __init__(self):
        self.product_samples = [
            "price of this dress", "show shoes", "available sizes"
        ]
        self.chat_samples = [
            "how are you", "tell me a joke", "weather today"
        ]

        self.product_vecs = [EMBEDDINGS.embed_query(x) for x in self.product_samples]
        self.chat_vecs = [EMBEDDINGS.embed_query(x) for x in self.chat_samples]

    def guide(self, query: str) -> str:
        q = EMBEDDINGS.embed_query(query)

        prod_score = max(cosine(q, v) for v in self.product_vecs)
        chat_score = max(cosine(q, v) for v in self.chat_vecs)

        return PRODUCT_ROUTE if prod_score > chat_score else CHITCHAT_ROUTE
