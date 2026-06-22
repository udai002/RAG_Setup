from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings , ChatOpenAI
from langchain_core.messages import SystemMessage , HumanMessage
from dotenv import load_dotenv

load_dotenv()

persistent_directory= "db/chroma.db"

#load embedded model which must be same as ingestion pipeline
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistent_directory , 
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space":"cosine"}
)

query = "which island does spaceX lease for it launches in the pacific"

retriver = db.as_retriever(search_kwargs={
    "k":3 , 
    # "score_threshold":0.3 #only return chunks with cosine similarity >= 0.3
    })


retriver_docs = retriver.invoke(query)

print(f"User query:{query}")

print("__context___")

for i , docs in enumerate(retriver_docs):
    print(f"Document {i}:\n{docs.page_content}\n")


combined_input  = f"""
Based on the following documents, please provide answer this questions:{query}

Documents:
{chr(10).join([f"-{doc.page_content}" for doc in retriver_docs])}

Please provide a clear and helpfull answer using the infomation from these documents. if you can't just tell me no suffient information
"""

model= ChatOpenAI(model="gpt-4o")

message = [
    SystemMessage("you are a helpfull assitant."),
    HumanMessage(combined_input)
]

response = model.invoke(message)

print("Generated message")
print(response.content)
