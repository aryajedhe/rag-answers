"""Answer questions using only the text files in docs/."""
import math
import sys
from pathlib import Path

from google import genai
from google.genai import types

NOT_FOUND = "Not in the documents."


def chunk(text, size=80, overlap=20):
    """Split text into overlapping pieces of about `size` words."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size])
            for i in range(0, max(len(words) - overlap, 1), step) if words]


def load_chunks(folder="docs"):
    return [(f"{path.name}, chunk {n}", piece)
            for path in sorted(Path(folder).glob("*.txt"))
            for n, piece in enumerate(chunk(path.read_text(encoding="utf-8")), 1)]


def embed(client, texts, task):
    result = client.models.embed_content(
        model="gemini-embedding-001", contents=texts,
        config=types.EmbedContentConfig(task_type=task))
    return [e.values for e in result.embeddings]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def retrieve(query_vector, chunks, vectors, top=3):
    scored = [(cosine(query_vector, v), source, text)
              for (source, text), v in zip(chunks, vectors)]
    return sorted(scored, reverse=True)[:top]


def answer(client, question, passages):
    context = "\n".join(f"[{source}] {text}" for _, source, text in passages)
    prompt = (
        "Answer the question using ONLY the passages below. Cite the source in "
        "square brackets. If the passages do not contain the answer, reply exactly: "
        f"{NOT_FOUND}\n\nPassages:\n{context}\n\nQuestion: {question}")
    reply = client.models.generate_content(model="gemini-3.8-flash", contents=prompt)
    return (reply.text or "").strip() or NOT_FOUND


def main():
    chunks = load_chunks()
    if not chunks:
        sys.exit("Add at least one .txt file to the docs folder.")
    client = genai.Client()  # reads GEMINI_API_KEY
    vectors = embed(client, [text for _, text in chunks], "RETRIEVAL_DOCUMENT")

    while question := input("\nQuestion (Enter to quit): ").strip():
        query = embed(client, [question], "RETRIEVAL_QUERY")[0]
        passages = retrieve(query, chunks, vectors)
        print("\nAnswer:", answer(client, question, passages))
        print("\nRetrieved passages:")
        for score, source, text in passages:
            print(f"- [{source}] (score {score:.2f}) {text}")


if __name__ == "__main__":
    main()
