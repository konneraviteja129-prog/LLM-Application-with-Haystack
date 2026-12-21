import os
import sys

import pandas as pd
from haystack import Document
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

df = pd.read_csv("data/sample_dataset.csv")
print("Shape:", df.shape)
print(df.dtypes)
print(df.head())

store = InMemoryDocumentStore()
store.write_documents([Document(content=f"{r.question} {r.answer}") for r in df.itertuples()])

query = " ".join(sys.argv[1:]) or "When is the library open?"
docs = InMemoryBM25Retriever(store, top_k=3).run(query=query)["documents"]
print("Question:", query)
print("Top result:", docs[0].content)

answer = "Not generated (OPENAI_API_KEY not set)"
if os.getenv("OPENAI_API_KEY"):
    context = "\n".join(d.content for d in docs)
    prompt = (f"Answer using only this context. If it is not there, say you don't know.\n"
              f"{context}\n\nQuestion: {query}")
    answer = OpenAIChatGenerator().run(prompt)["replies"][0].text
print("Answer:", answer)

os.makedirs("results", exist_ok=True)
pd.DataFrame([{"query": query, "top_document": docs[0].content, "answer": answer}]).to_csv(
    "results/week1_results.csv", index=False)
