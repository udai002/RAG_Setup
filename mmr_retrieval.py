from langchain_openai import OpenAIEmbeddings , ChatOpenAI
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-small")

def retreivel_mmr(query , persistent_directory = "db/chroma.db"):
    db = Chroma(
        persist_directory=persistent_directory , 
        embedding_function=embedding , 
        collection_metadata={"hnsw:space":"cosine"}
    )

    retriever = db.as_retriever(
        search_type="mmr" , 
        search_kwargs={
            "k":3 , 
            "fetch_k":10 , 
            "lambda_mult":0.5
        }
    )

    print(f"you asked the question \n {query}")

    docs = retriever.invoke(query)

    print(f"received {len(docs)} as chunks")

    for i , doc in enumerate(docs):
        print(f"processing {i+1} docs")
        print(f"{doc.page_content}")

    print("="*60)
    print("done retreving the docs")

user_query = "how much cost did microsoft pay to acquire Github?"

retreivel_mmr(user_query)



    
