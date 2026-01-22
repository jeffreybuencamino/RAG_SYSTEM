from langchain_chroma import Chroma
from langchain_pinecone import PineconeVectorStore
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pinecone import Pinecone
import os

class RagEngine:
    def __init__(self, index_name, namespace=None):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        pc = Pinecone(
            api_key=os.getenv("PINECONE_API_KEY")
        )

        index = pc.Index(index_name)

        self.db = PineconeVectorStore(
            index=index,
            embedding=self.embeddings,
            namespace=namespace  # optional
        )
        # self.db = Chroma(
        #     persist_directory=persist_dir,
        #     embedding_function=self.embeddings
        # )

        self.model = ChatOpenAI(model="gpt-4o-mini")

    def ask(self, user_question:str, chat_history: list):

        # 1️⃣ Rewrite question if history exists
        if chat_history:
            messages = [
                SystemMessage(
                    content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."
                ),
                *chat_history,
                HumanMessage(content=f"New Question: {user_question}")
            ]

            result = self.model.invoke(messages)
            search_question = result.content.strip()
        else:
            search_question = user_question
        
        # 2️⃣ Retrieve documents from vector DB
        retriever = self.db.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(search_question)

        docs_text = "\n".join(
            f"- {doc.page_content}" for doc in docs
        )

        # 3️⃣ Final prompt
        prompt = f"""Based on the following documents, answer the question:

Question: {search_question}

Documents:
{docs_text}

Only use the provided documents. If the answer is not found, say:
"I don't have enough information to answer that question based on the provided documents."
"""

        messages = [
            SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
            *chat_history,
            HumanMessage(content=prompt)
        ]

        response = self.model.invoke(messages)
        answer = response.content

        # 4️⃣ Update history
        chat_history.extend(
            [
                HumanMessage(content=search_question),
                AIMessage(content=answer)
            ]
        )

        return answer, chat_history