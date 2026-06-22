from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings , ChatOpenAI
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage
from dotenv import load_dotenv

load_dotenv()


perstant_directory = "db/chroma.db"
embeddings = OpenAIEmbeddings(model='text-embedding-3-small')
db = Chroma(persist_directory=perstant_directory , embedding_function=embeddings)

model = ChatOpenAI(model="gpt-4o")

chat_history = []

def ask_question(user_question):
    print(f"___you asked:{user_question}")

    if chat_history:

        message = [
            SystemMessage(content="Given the history , rewrite the question which is standalone and searchable. just return the rewrite qustion")
        ]+chat_history+[
            HumanMessage(content=f"New question:{user_question}")
        ]

        result = model.invoke(message)
        search_question = result.content.strip()
        print(f"Searching for {search_question}")
    else:
        search_question = user_question
    
    retriver = db.as_retriever(kwargs={"k":3})
    docs = retriver.invoke(search_question)

    combined_input  = f"""
    Based on the following documents, please provide answer this questions:{search_question}

    Documents:
    {chr(10).join([f"-{doc.page_content}" for doc in docs])}

    Please provide a clear and helpfull answer using the infomation from these documents. if you can't just tell me no suffient information
    """

    response = model.invoke(combined_input)
    answer = response.content

    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(answer))
    print(f"Answer:{answer}")
    return answer


def start_conversation():
    print("Ask any question or type quit to exit the chat")

    while True:
        question = input("Your question: ")

        if question.lower()=='quit':
            print("Goodbye!")
            break

        ask_question(question)

if __name__== "__main__":
    start_conversation()