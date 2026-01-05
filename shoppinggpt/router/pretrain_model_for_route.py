# pretrain_model_for_route.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

PRODUCT = "products"
CHITCHAT = "chitchat"


class SemanticRouter:
    def __init__(self):
        model_name = "hang1704/opendaisy"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

    def guide(self, query: str) -> str:
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        return PRODUCT if probs[0][1] > 0.5 else CHITCHAT
