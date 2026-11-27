"""Inferência do SentirIA preparada para Hugging Face ZeroGPU."""
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

MODELO = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
ROTULOS = {"positive": "Positivo", "negative": "Negativo", "neutral": "Neutro"}

tokenizer = AutoTokenizer.from_pretrained(MODELO)
modelo = AutoModelForSequenceClassification.from_pretrained(MODELO).to("cuda")
modelo.eval()
classificador = pipeline("text-classification", model=modelo, tokenizer=tokenizer, device="cuda")

def classificar(texto):
    texto = str(texto).strip()
    if not texto:
        raise ValueError("Digite uma mensagem para analisar.")
    predicoes = classificador(texto, truncation=True, max_length=256, top_k=None)
    if predicoes and isinstance(predicoes[0], list):
        predicoes = predicoes[0]
    scores = {ROTULOS.get(p["label"].lower(), p["label"]): float(p["score"]) for p in predicoes}
    return max(scores, key=scores.get), scores
