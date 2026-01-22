from application import app
from flask import Flask, render_template, request, session, jsonify
from rag_engine import RagEngine
import os, requests
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
load_dotenv()


# Initialize RAG engine ONCE
rag = RagEngine(
    index_name="rag-index",
    namespace=None  # or "tesla", "microsoft", etc.
)

# def get_chat_history():
#     if "chat_history" not in session:
#         session["chat_history"] = []
#     return session["chat_history"]

def get_chat_history():
    return session.get("chat_history", [])

# Deserialize → LangChain before RAG
def deserialize_history(serialized):
    messages = []
    for m in serialized:
        if m["role"] == "human":
            messages.append(HumanMessage(content=m["content"]))
        else:
            messages.append(AIMessage(content=m["content"]))
    return messages

def serialize_history(messages):
    return [
        {
            "role": "human" if isinstance(m, HumanMessage) else "ai",
            "content": m.content
        }
        for m in messages
    ]

@app.route("/", methods=["GET"])
def index():
    """
    Render chat UI
    """
    return render_template("chat.html")


@app.route("/ask", methods=["POST"])
def ask():
    """
    Handle user question
    """
    data = request.get_json()
    user_question = data.get("question", "").strip()
    chat_history = get_chat_history()

    # Load session-safe history
    serialized = get_chat_history()

    # Convert → LangChain objects
    chat_history = deserialize_history(serialized)

    answer, updated_history = rag.ask(
        user_question= user_question,
        chat_history=chat_history
    )

    # Save safely
    session["chat_history"] = serialize_history(updated_history)

    return jsonify({"answer": answer})


@app.route("/reset", methods=["POST"])
def reset():
    """
    Reset conversation history
    """
    session.pop("chat_history", None)
    return jsonify({"status": "ok"})

# ================================================================================
# CHATBOX ROUTE
# ================================================================================
@app.route("/chatbox")
def chatbox():
    return render_template("chatbox.html")

@app.route("/get_response", methods=["POST"])
def get_response():
    user_message = request.json['message']

    # Load session-safe history
    serialized = get_chat_history()
    print(serialized)
    # Convert → LangChain objects
    chat_history = deserialize_history(serialized)

    answer, updated_history = rag.ask(
        user_question= user_message,
        chat_history=chat_history
    )

    # Save safely
    session["chat_history"] = serialize_history(updated_history)

    return jsonify({"response": answer})


    # headers = {"Authorization": f'Bearer {API_KEY}', "Content-Type": "application/json"}
    # response = requests.post(
    #     'https://api.openai.com/v1/chat/completions',
    #     headers=headers,
    #     json=dict(
    #         model='gpt-4o-mini',
    #         messages=[{"role": "user", "content": user_message}],
    #         max_tokens=500
    #     )
    # )

    # chatbot_reply = response.json()["choices"][0]['message']['content']

    # return jsonify({"response": chatbot_reply})