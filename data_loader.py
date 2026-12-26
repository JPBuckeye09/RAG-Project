from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv() # Environment variables

# Will be loading a pdf, might be very large. Want to read document and split into chunks

# Define model and dimensions, fit for a local device
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

embedder = SentenceTransformer(EMBED_MODEL) # Defining our embedder
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200) # Defining our sentence splitter. Overlap is the overlap between chunks

# Function to load and chunk a pdf
def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path) # Look for the pdf and load it
    texts = [d.text for d in docs if getattr(d, "text", None)] # Gathering text, not looking for images. Get all text content within the document
    chunks = [] # Store all chunks
    for t in texts: # Add chunks to the list using our splitter to split the text
        chunks.extend(splitter.split_text(t))
    return chunks

# Function to embed our text
def embed_texts(texts: list[str]) -> list[list[float]]:
    embeddings = embedder.encode(texts, convert_to_tensor=False) # Covert text to vectors to store in the vector database
    return embeddings.tolist() # Return the full list of embeddings
