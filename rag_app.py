import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv() 

#print("Loading PDF Document")
loader = PyPDFLoader("Research_Proposal.pdf")
document = loader.load()

print(document[0].page_content)

text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
chunks = text_splitter.split_documents(document)
#print(document[1].page_content)

embedding = GoogleGenerativeAIEmbeddings(model ="models/embedding-001")
vector_db = Chroma.from_documents(documents=chunks,embedding=embeddings,persist_directory="./chroma_db")