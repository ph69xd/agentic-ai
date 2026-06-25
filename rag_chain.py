from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

CHROMA_DIR = "chroma_db"

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer is not found in the context, respond with exactly:
"I don't have information about that."
Do not use any prior knowledge or make up information.

Context:
{context}

Question: {question}

Answer:""")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

questions = [
    # In-domain: answerable from the lyrics
    ("Q1 (in-domain)", "According to the lyrics of TheQ song by Vnas, what was accused to be fake?"),
    ("Q2 (in-domain)", "What game does the narrator play in the Taxi song?"),
    ("Q3 (in-domain)", "What is the author of Gyalaji song suggest about what he cooks?"),
    # Out-of-domain: not in the data
    ("Q4 (out-of-domain)", "When was the Eiffel Tower built?"),
]

print("=" * 60)
for label, question in questions:
    print(f"\n[{label}]")
    print(f"Question: {question}")
    answer = chain.invoke(question)
    print(f"Answer:   {answer}")
    print("-" * 60)
