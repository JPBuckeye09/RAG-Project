import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
import uuid
import os
import datetime
from inngest.experimental import ai
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGQueryResult, RAGSearchResult, RAGUpsertResult, RAGChunkAndSrc

load_dotenv() # Load environment variables

# Creating client
inngest_client = inngest.Inngest(
    app_id = "rag_app", # id
    logger = logging.getLogger("uvicorn"), # Running with uvicorn
    is_production=False, # Development mode, disable production
    serializer=inngest.PydanticSerializer() # Inngest supports pydantic typing
)

# Making inngest function to ingest a pdf
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF", # Human readable id
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"), # The function trigger, will run this ingest function whenever this event is triggered
    throttle=inngest.Throttle(limit=2, period=datetime.timedelta(minutes=1)), # Optional throttling addition
    rate_limit=inngest.RateLimit(limit=1, period=datetime.timedelta(hours=4), key="event.data.source_id") # Optional rate limit addition
)

# Define the ingest pdf function itself, takes context. Goes with the inngest function above
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc: # Function to load document
        pdf_path = ctx.event.data["pdf_path"] # Get the path of the pdf file
        source_id = ctx.event.data.get("source_id", pdf_path) # Get the source id
        chunks = load_and_chunk_pdf(pdf_path) # Acquire the chunks
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id) # Return the chunks and the source id

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult: # Function to add to the vector database
        chunks = chunks_and_src.chunks # Storing the chunks
        source_id = chunks_and_src.source_id # Storing the source id
        vecs = embed_texts(chunks) # Taking chunks and turning into vectors
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))] # Getting ids
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))] # Getting the payload (source and text) for every vector
        QdrantStorage().upsert(ids, vecs, payloads) # Store in our qdrant storage
        return RAGUpsertResult(ingested=len(chunks)) # Return the result of the upsert

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc) # Wrapping in a step, getting the chunks and source
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult) # Wrapping in a step, pass the chunks and source from previous line, update vector database

    return ingested.model_dump() # Takes pydantic model, converts into json or python dictionary, and returns

# Inngest function for querying our pdfs
@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai") # Trigger event for this function
)

# Actual function to query our pdfs
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        query_vec = embed_texts([question])[0] # Storing the query vector, pass a list with our question and pull index 0
        store = QdrantStorage() # Storage
        found = store.search(query_vec, top_k) # Search based on our query vector
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"]) # Return the search result with contexts and sources

    question = ctx.event.data["question"] # Get the question
    top_k = int(ctx.event.data.get("top_k", 5)) # Get the top k
    found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult) # Wrapping in a step, calling search function, output is search result

    context_block = "\n\n".join(f"- {c}" for c in found.contexts) # Take all context in the list and convert to string
    user_content = ( # Setting up the prompt, including the provided context and the question
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )

    # Adapter to call the model
    adapter = ai.openai.Adapter(
        auth_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        model="nvidia/nemotron-3.5-lightning:free" # Using a free model from openrouter
    )

    # AI inference as special syntax in inngest
    res = await ctx.step.ai.infer(
        "llm-answer",
        adapter=adapter, # Pass the adapter
        body={ # Set model parameters
            "max_tokens": 2048,
            "reasoning": {"effort": "none"},
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You answer questions using only the provided context."},
                {"role": "user", "content": user_content}
            ]
        }
    )

    answer = res["choices"][0]["message"]["content"].strip() # Get the answer from the model, remove leading and trailing whitespaces
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)} # Return the answer, sources, and number of contexts

# Using FastAPI
app = FastAPI()

# Serve the inngest endpoint
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])