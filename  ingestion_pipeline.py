#this is where we are going to write all the code that we load document and data fromm the source

import os 
from langchain_community.document_loaders import TextLoader , DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter , CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path='docs'):
    print(f"loading... documents from {docs_path}")

    #checking the file exists are not 
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} doesn't exists. Please create directory and add files")
    
    #loading the file from doc path
    loader = DirectoryLoader(
        path=docs_path , 
        glob="*.txt" ,
        loader_cls=TextLoader
    )

    documents = loader.load()

    if len(documents)==0:
        raise FileNotFoundError(f"No .txt file found in the directory please add your txt documents")
    
    for i , doc in enumerate(documents[:2]):
        print(f"Document {i+1}")
        print(f" source {doc.metadata["source"]}")
        print(f"content length: {len(doc.page_content)}")
        print(f"content preview:{doc.page_content[:100]}...")
        print(f"metadata: {doc.metadata}")

    return documents

def split_documents(documents , chunk_size=1000 , chunk_overlap=0):
    print(f"splitting documents into chunks...")

    text_spliter = CharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )

    chunks = text_spliter.split_documents(documents)

    if chunks:
        for i , chunk in enumerate(chunks):
            print(f"\n___Chunk {i+1}____")
            print(f"Source {chunk.metadata["source"]}")
            print(f"length:{len(chunk.page_content)} characters")
            print(f"content")
            print(f"{chunk.page_content}")
            print("_"*50)

    return chunks

def create_vector_store(chunks , persist_directory='db/chroma.db'):
    print(f"creating embeddings and storing them in vector chroma db")

    embedding_model = OpenAIEmbeddings(model='text-embedding-3-small')

    print("__creating store__")
    vector_store = Chroma.from_documents(
        documents=chunks , 
        embedding=embedding_model , 
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space":"cosine"}
    )

    print("__finished creating vector db__")

    print(F"vector db created and stored to {persist_directory}")

    return vector_store


def main():
    print("main function")


    #1.Load the files 
    documents = load_documents(docs_path='docs')

    #2.Chunk the files 
    chunks = split_documents(documents)

    #3.Embedding and storing in Vector DB
    vector_store = create_vector_store(chunks=chunks)


if __name__ == "__main__":
    main()