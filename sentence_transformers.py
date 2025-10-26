from sentence_transformers import SentenceTransformer
import numpy as np
from numpy.linalg import norm

# --- COVID-19 dataset ---
sentences = [
    "COVID-19 was first detected in Wuhan, China in late 2019.",
    "Vaccination remains the most effective way to prevent severe COVID-19 illness.",
    "Many countries imposed lockdowns to slow the spread of the coronavirus.",
    "Social distancing helps reduce transmission of respiratory viruses.",
    "The World Health Organization declared COVID-19 a global pandemic in March 2020.",
    "Researchers developed mRNA vaccines within a year of the outbreak.",
    "Wearing masks in crowded places became a common safety measure.",
    "The pandemic caused massive disruptions in global travel and trade.",
    "Hospitals faced shortages of ventilators and personal protective equipment.",
    "Remote work and online classes became the new normal during lockdowns.",
    "COVID-19 symptoms include fever, cough, and difficulty breathing.",
    "Elderly people and those with chronic diseases are at higher risk.",
    "Scientists are studying long COVID to understand persistent symptoms.",
    "Testing and contact tracing helped control infection spread in several countries.",
    "Many healthcare workers faced burnout due to overwhelming workloads.",
    "Economic stimulus packages were introduced to support struggling businesses.",
    "Vaccine hesitancy slowed down immunization campaigns in some regions.",
    "The Omicron variant spread rapidly but caused milder illness in most cases.",
    "Travel restrictions were gradually lifted as vaccination rates increased.",
    "COVID-19 led to significant advances in telemedicine and remote healthcare.",
    "Public health agencies emphasized handwashing and surface disinfection early in the pandemic.",
    "Global collaboration among scientists accelerated vaccine development.",
    "Pandemic misinformation spread quickly through social media platforms.",
    "Booster shots were recommended to maintain immunity against new variants.",
    "The pandemic had long-term effects on mental health and social behavior."
]

# --- Load model and encode sentences ---
model = SentenceTransformer('all-MiniLM-L6-v2')
sentence_embeddings = model.encode(sentences)

# --- Semantic search function ---
def semantic_search(query, sentences, sentence_embeddings, top_k=3):
    query_embedding = model.encode([query])[0]
    similarities = np.dot(sentence_embeddings, query_embedding) / (
        norm(sentence_embeddings, axis=1) * norm(query_embedding)
    )
    top_indices = similarities.argsort()[-top_k:][::-1]
    results = [(sentences[i], float(similarities[i])) for i in top_indices]
    return results

# --- Example usage ---
query = "effects of covid 19 on mental health"
results = semantic_search(query, sentences, sentence_embeddings)

print(f"\n🔎 Query: {query}\n")
for sent, score in results:
    print(f"• {sent}  (similarity: {score:.4f})")

