from langchain_openai import OpenAIEmbeddings , ChatOpenAI
from langchain_chroma import Chroma
from  dotenv import load_dotenv
from pydantic import BaseModel
from typing import List 

load_dotenv()


persistant_directory = 'db/chroma.db'
embedding = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o", temperature=0)

class VariantQueries(BaseModel):
    queries:List[str]

db = Chroma(
    persist_directory=persistant_directory , 
    embedding_function=embedding ,
    collection_metadata={"hnsw:space":"cosine"}
)

retriever = db.as_retriever(search_kwargs= {"k":3})

def multi_query_retreival(query):

    llm_with_tool = llm.with_structured_output(VariantQueries)

    prompt = f"""
        Generate three variants of query that would be helpfull to retrieve relevant documents:

        original query:{query}

        return 3 different queries that rephrase approach the same question from different angles
    """

    response= llm_with_tool.invoke(prompt)
    query_variation= response.queries

    chunks_list = []

    for i , q in enumerate(query_variation):
        chunks = retriever.invoke(q)
        chunks_list.append(chunks)
        for i, doc in enumerate(chunks):
            print(f"Chunk {i+1}:")
            print(doc.page_content[:100])
            print("-" * 50)
            print("="*60)

    return chunks_list

multi_query_retreival("how does tesla makes money ?")
    

