from qdrant_client import QdrantClient, models


def create_collection(client: QdrantClient, name: str, dimension: int) -> None:
    """Each point is one sentence with three vectors: e5 (bare sentence), e5_title (with title), bm25 (sparse)."""
    dense_config = {
        "e5": models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        "e5_title": models.VectorParams(size=dimension, distance=models.Distance.COSINE),
    }
    # BM25 IDF is computed by Qdrant over the whole collection.
    sparse_config = {"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)}
    client.create_collection(collection_name=name, vectors_config=dense_config, sparse_vectors_config=sparse_config)

    # Index on question_id to filter each question's pool quickly.
    index_schema = models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)
    client.create_payload_index(collection_name=name, field_name="question_id", field_schema=index_schema)


def point(sentence, dense, dense_title, sparse) -> models.PointStruct:
    vectors = {
        "e5": dense.tolist(),
        "e5_title": dense_title.tolist(),
        "bm25": models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
    }
    # The payload only holds what is in the context text; there is no label field.
    payload = {
        "question_id": sentence.question_id,
        "title": sentence.title,
        "paragraph_index": sentence.paragraph_index,
        "sentence_index": sentence.sentence_index,
        "text": sentence.text,
    }
    return models.PointStruct(id=sentence.sentence_id, vector=vectors, payload=payload)


def pool_filter(question_id: str) -> models.Filter:
    """Only the sentences in the pool of one question."""
    condition = models.FieldCondition(key="question_id", match=models.MatchValue(value=question_id))
    return models.Filter(must=[condition])


def question_ids_filter(question_ids: list[str]) -> models.Filter:
    condition = models.FieldCondition(key="question_id", match=models.MatchAny(any=question_ids))
    return models.Filter(must=[condition])
