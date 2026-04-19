"""
RAG pipeline: given a user question, retrieve relevant chunks from Azure AI Search
and generate a grounded answer with Azure OpenAI.

Flow:
  question → embed → vector search → top-k chunks → prompt → GPT-4o → answer
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential
from openai import AzureOpenAI

load_dotenv()

SEARCH_ENDPOINT = os.environ["AZURE_SEARCH_ENDPOINT"]
SEARCH_KEY = os.environ["AZURE_SEARCH_API_KEY"]
INDEX_NAME = os.environ["AZURE_SEARCH_INDEX_NAME"]
EMBEDDING_DEPLOYMENT = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]
CHAT_DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]


@dataclass
class RAGResponse:
    answer: str
    sources: list[str]   # filenames that contributed to the answer


class RAGPipeline:
    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        credential = AzureKeyCredential(SEARCH_KEY)
        self.search_client = SearchClient(SEARCH_ENDPOINT, INDEX_NAME, credential)
        self.openai_client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version="2024-12-01-preview",
        )

    def _embed(self, text: str) -> list[float]:
        return (
            self.openai_client.embeddings.create(input=text, model=EMBEDDING_DEPLOYMENT)
            .data[0]
            .embedding
        )

    def _retrieve(self, question: str) -> list[dict]:
        """
        Hybrid search = keyword BM25 + vector cosine similarity.
        Better than pure vector search for short queries with exact terms like error codes.
        """
        vector_query = VectorizedQuery(
            vector=self._embed(question),
            k_nearest_neighbors=self.top_k,
            fields="content_vector",
        )
        results = self.search_client.search(
            search_text=question,          # BM25 keyword component
            vector_queries=[vector_query], # vector component
            select=["id", "source", "content"],
            top=self.top_k,
        )
        return [{"id": r["id"], "source": r["source"], "content": r["content"]} for r in results]

    def _build_prompt(self, question: str, chunks: list[dict]) -> list[dict]:
        context = "\n\n---\n\n".join(
            f"[Source: {c['source']}]\n{c['content']}" for c in chunks
        )
        return [
            {
                "role": "system",
                "content": (
                    "You are an expert engineer for cmpy CVD semiconductor equipment. "
                    "Answer questions using ONLY the provided documentation excerpts. "
                    "If the answer is not in the context, say so clearly. "
                    "Be precise and technical. Cite the source document."
                ),
            },
            {
                "role": "user",
                "content": f"Documentation excerpts:\n\n{context}\n\nQuestion: {question}",
            },
        ]

    def ask(self, question: str) -> RAGResponse:
        chunks = self._retrieve(question)
        if not chunks:
            return RAGResponse(answer="No relevant documentation found.", sources=[])

        messages = self._build_prompt(question, chunks)
        response = self.openai_client.chat.completions.create(
            model=CHAT_DEPLOYMENT,
            messages=messages,
            temperature=0.1,  # low temp = more factual, less hallucination
            max_tokens=800,
        )
        sources = list({c["source"] for c in chunks})
        return RAGResponse(
            answer=response.choices[0].message.content,
            sources=sources,
        )


if __name__ == "__main__":
    pipeline = RAGPipeline()
    result = pipeline.ask("What are the steps to resolve error code E003?")
    print("Answer:", result.answer)
    print("Sources:", result.sources)
