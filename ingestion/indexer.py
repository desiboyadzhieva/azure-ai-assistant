"""
Create an Azure AI Search index and upload embedded chunks.

Azure AI Search stores both the raw text and the vector embedding.
At query time it can do keyword search, vector search, or hybrid — we use hybrid.

Usage:
    python -m ingestion.indexer
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
    SearchIndexerDataSourceConnection,
)
from azure.core.credentials import AzureKeyCredential
from openai import AzureOpenAI

from ingestion.chunker import load_and_chunk, Chunk

load_dotenv()

SEARCH_ENDPOINT = os.environ["AZURE_SEARCH_ENDPOINT"]
SEARCH_KEY = os.environ["AZURE_SEARCH_API_KEY"]
INDEX_NAME = os.environ["AZURE_SEARCH_INDEX_NAME"]
EMBEDDING_DEPLOYMENT = os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"]
EMBEDDING_DIMENSIONS = 3072  # text-embedding-3-large

openai_client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-12-01-preview",
)


def get_embedding(text: str) -> list[float]:
    response = openai_client.embeddings.create(
        input=text,
        model=EMBEDDING_DEPLOYMENT,
    )
    return response.data[0].embedding


def create_index(index_client: SearchIndexClient) -> None:
    """
    Define the schema: text fields + a vector field for semantic search.
    HNSW = Hierarchical Navigable Small World, the standard ANN algorithm.
    """
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="source", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="hnsw-profile",
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
        profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw")],
    )

    index = SearchIndex(name=INDEX_NAME, fields=fields, vector_search=vector_search)
    index_client.create_or_update_index(index)
    print(f"Index '{INDEX_NAME}' ready.")


def upload_chunks(chunks: list[Chunk]) -> None:
    credential = AzureKeyCredential(SEARCH_KEY)
    index_client = SearchIndexClient(SEARCH_ENDPOINT, credential)
    search_client = SearchClient(SEARCH_ENDPOINT, INDEX_NAME, credential)

    create_index(index_client)

    documents = []
    for i, chunk in enumerate(chunks):
        print(f"  Embedding chunk {i+1}/{len(chunks)}: {chunk.id}")
        documents.append(
            {
                "id": chunk.id,
                "source": chunk.source,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "content_vector": get_embedding(chunk.content),
            }
        )
        # Upload in batches of 50 to stay within API limits
        if len(documents) == 50:
            search_client.upload_documents(documents)
            documents = []

    if documents:
        search_client.upload_documents(documents)

    print(f"Uploaded {len(chunks)} chunks to index '{INDEX_NAME}'.")


def main():
    folder = Path("data/manuals")
    print("Loading and chunking manuals...")
    chunks = load_and_chunk(folder)
    print(f"Total chunks: {len(chunks)}")
    upload_chunks(chunks)


if __name__ == "__main__":
    main()
