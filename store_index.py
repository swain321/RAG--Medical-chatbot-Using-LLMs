from dotenv import load_dotenv
import os
from src.helper import (
    load_pdf_file,
    filter_to_minimal_docs,
    text_split,
    download_hugging_face_embeddings
)
from pinecone import Pinecone
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore

print("Loading environment variables...")
load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

print("Checking API Keys...")

if not PINECONE_API_KEY:
    raise ValueError(" PINECONE_API_KEY not found in .env")

if not OPENAI_API_KEY:
    raise ValueError(" OPENAI_API_KEY not found in .env")

print("✅ API Keys Loaded Successfully")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# ----------------------------------------------------

print("Loading PDF files...")
extracted_data = load_pdf_file(data="data/")
print(f"✅ Loaded {len(extracted_data)} pages")

print("Filtering metadata...")
filter_data = filter_to_minimal_docs(extracted_data)

print("Splitting text into chunks...")
text_chunks = text_split(filter_data)
print(f"✅ Created {len(text_chunks)} chunks")

print("Loading HuggingFace Embedding Model...")
embeddings = download_hugging_face_embeddings()
print("✅ Embedding Model Loaded")

# ----------------------------------------------------

print("Connecting to Pinecone...")
pc = Pinecone(api_key=PINECONE_API_KEY)
print("✅ Connected to Pinecone")

index_name = "medical-chatbot"

print("Checking if index exists...")

if not pc.has_index(index_name):
    print("Index not found. Creating index...")

    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        ),
    )

    print("✅ Index Created Successfully")

else:
    print("✅ Index already exists")

index = pc.Index(index_name)

print("Uploading documents to Pinecone...")

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings,
)

print(" All documents uploaded successfully!")
print(" store_index.py executed successfully.")