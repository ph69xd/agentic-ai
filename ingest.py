from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"

if os.path.exists(CHROMA_DIR):
    shutil.rmtree(CHROMA_DIR)

loader = DirectoryLoader(DATA_DIR, glob="**/*", loader_cls=TextLoader)
docs = loader.load()
print(f"Loaded {len(docs)} document(s) from '{DATA_DIR}/'")

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_DIR,
)
print(f"Stored {vectorstore._collection.count()} chunks in ChromaDB at '{CHROMA_DIR}/'")
