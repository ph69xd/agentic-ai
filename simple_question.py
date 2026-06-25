import os

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv())  # read local .env file

# Make sure your .env file contains: GOOGLE_API_KEY=<your-key>
# or set it directly:
# os.environ["GOOGLE_API_KEY"] = "your-google-api-key-here"

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

prompt = ChatPromptTemplate.from_template(
    "What is the best name to describe \
    a company that makes {product}?"
)

chain = prompt | llm | StrOutputParser()

product = input("Enter a product: ")
response = chain.invoke({"product": product})
print(response)