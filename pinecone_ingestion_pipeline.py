import os
import uuid
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore


load_dotenv()

# ----------------------------
# Pinecone Setup
# ----------------------------
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")  # e.g., "us-east-1-aws"
INDEX_NAME = "rag-index"

# Create Pinecone client
pc = Pinecone(api_key=PINECONE_API_KEY)

# Check if index exists, create if it doesn't
if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,  # embedding dimension for text-embedding-3-small
        metric='cosine',
        spec=ServerlessSpec(
            cloud='aws',  # or gcp
            region=PINECONE_ENVIRONMENT  # your region from dashboard
        )
    )
# Connect to the index
index = pc.Index(INDEX_NAME)


# ----------------------------
# Document Loading
# ----------------------------
def load_documents(docs_path="docs"):
    """Load all text files from the docs directory."""
    print(f'Loading documents from {docs_path}')

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your company files.")
    
    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader
    )
    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your company documents.")

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")
    
    return documents


# ----------------------------
# Chunking
# ----------------------------
def split_documents(documents, chunk_size=800, chunk_overlap=0):
    print("Splitting documents into chunks...")
    
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)

    for i, chunk in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i+1} ---")
        print(f"Source: {chunk.metadata['source']}")
        print(f"Length: {len(chunk.page_content)} characters")
        print(f"Content:")
        print(chunk.page_content)
        print("-" * 50)

    if len(chunks) > 5:
        print(f"\n... and {len(chunks) - 5} more chunks")

    return chunks

# ----------------------------
# Pinecone Vector Store Creation
# ----------------------------
def create_vector_store(chunks, namespace=None):
    """Embed chunks and push to Pinecone index"""
    print("Creating embeddings and storing in Pinecone...")
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = PineconeVectorStore(
        index=index,
        embedding=embedding_model
    )

    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    ids = [str(uuid.uuid4()) for _ in chunks]

    # Push all chunks into Pinecone
    vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids, namespace=namespace)
    print(f"✅ Pushed {len(chunks)} chunks to Pinecone index '{INDEX_NAME}'")
    return vectorstore

# ----------------------------
# Main pipeline
# ----------------------------
def main():
    print("Main Function")

    # Load documents
    documents = load_documents(docs_path="docs")

    # Chunk the files
    chunks = split_documents(documents)

    # Embed and push to Pinecone
    vectorstore = create_vector_store(chunks)

if __name__ == "__main__":
    main()