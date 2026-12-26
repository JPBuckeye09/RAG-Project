import pydantic

# Using pydantic to create classes that represent types that will be used

# Represents the result after we chunk and get the source for a pdf document
class RAGChunkAndSrc(pydantic.BaseModel):
    chunks: list[str]
    source_id: str = None


# Result after we upsert a document
class RAGUpsertResult(pydantic.BaseModel):
    ingested: int # How many things were ingested


# Result from searching for text
class RAGSearchResult(pydantic.BaseModel):
    contexts: list[str]
    sources: list[str]

# Results from the query the user sends
class RAGQueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int