from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

# Using a qdrant database
class QdrantStorage: 
    def __init__(self, url="http://localhost:6333", collection="docs", dim=384): # Initialize with itself, a url, collection, and dimensions
        self.client = QdrantClient(url=url, timeout=30) # Define the client, with a timeout for not connecting
        self.collection = collection # Creating a collection
        if not self.client.collection_exists(self.collection): # If no collection exists
            self.client.create_collection( # Create a collection with vector configurations
                collection_name=self.collection, # Creating the collection
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE) # Cosine for calculating distance between different points in the vector database
            )

    # Function to insert and update
    def upsert(self, ids, vectors, payloads): # Gets all ids, vectors, and payloads, and creates a point structure in order to insert into the vector database
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points=points) # Insert into the vector database


    # Searching for vectors
    def search(self, query_vector, top_k: int = 5):
        results = self.client.query_points( # Searching and gathering results
            collection_name = self.collection,
            query = query_vector,
            with_payload=True,
            limit=top_k # How many results we are looking for from the database
        ).points
        contexts = [] # Store all contexts
        sources = set() # Store all sources

        for r in results: # For all results that were found in the search
            payload = getattr(r, "payload", None) or {} # Get the payload
            text = payload.get("text", "") # Get the text from the payload
            source = payload.get("source", "") # Get the source for the payload
            if text: # If we have actual text
                contexts.append(text) # Add context to list of contexts
                sources.add(source) # Add source to set of sources

        return {"contexts": contexts, "sources": list(sources)} # Return all contexts and sources