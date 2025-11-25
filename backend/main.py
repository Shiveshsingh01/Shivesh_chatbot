# rag_agent_app/backend/main.py

import os
import time
from typing import List, Dict, Any
import tempfile

from fastapi import FastAPI, HTTPException, status, UploadFile, File
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langchain_community.document_loaders import PyPDFLoader

from agent import rag_agent
from vectorstore import add_document_to_vectorstore


app = FastAPI(
    title="LangGraph RAG + Weather Agent API",
    description="RAG agent with document retrieval & Weather API.",
    version="1.0.0",
)

memory = MemorySaver()

# ---------- MODELS ----------
class TraceEvent(BaseModel):
    step: int
    node_name: str
    description: str
    details: Dict[str, Any] = Field(default_factory=dict)
    event_type: str

class QueryRequest(BaseModel):
    session_id: str
    query: str

class AgentResponse(BaseModel):
    response: str
    trace_events: List[TraceEvent] = Field(default_factory=list)

class DocumentUploadResponse(BaseModel):
    message: str
    filename: str
    processed_chunks: int


# ---------- DOCUMENT UPLOAD ----------
@app.post("/upload-document/", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported."
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        file_content = await file.read()
        tmp_file.write(file_content)
        temp_file_path = tmp_file.name

    try:
        loader = PyPDFLoader(temp_file_path)
        documents = loader.load()

        total_chunks_added = 0
        if documents:
            full_text_content = "\n\n".join([doc.page_content for doc in documents])
            add_document_to_vectorstore(full_text_content)
            total_chunks_added = len(documents)

        return DocumentUploadResponse(
            message=f"PDF '{file.filename}' successfully uploaded and indexed.",
            filename=file.filename,
            processed_chunks=total_chunks_added
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process PDF: {e}"
        )
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


# ---------- CHAT ENDPOINT ----------
@app.post("/chat/", response_model=AgentResponse)
async def chat_with_agent(request: QueryRequest):
    trace_events_for_frontend: List[TraceEvent] = []

    try:
        config = {
            "configurable": {
                "thread_id": request.session_id,
            }
        }
        inputs = {"messages": [HumanMessage(content=request.query)]}

        final_message = ""

        print(f"--- Starting Agent Stream for session {request.session_id} ---")

        for i, s in enumerate(rag_agent.stream(inputs, config=config)):
            current_node_name = None
            node_output_state = None

            if "__end__" in s:
                current_node_name = "__end__"
                node_output_state = s["__end__"]
            else:
                current_node_name = list(s.keys())[0]
                node_output_state = s[current_node_name]

            event_description = f"Executing node: {current_node_name}"
            event_details = {}
            event_type = "node"

            if current_node_name == "router":
                route = node_output_state.get("route")
                event_description = f"Router selected route: '{route}'"
                event_details = {"route": route}
                event_type = "router"

            elif current_node_name == "rag_lookup":
                rag_summary = node_output_state.get("rag", "")[:200] + "..."
                event_description = "RAG lookup completed."
                event_details = {"rag_summary": rag_summary}
                event_type = "rag_action"

            elif current_node_name == "weather":
                weather_data = node_output_state.get("weather", "")[:200] + "..."
                event_description = "Weather lookup completed."
                event_details = {"weather_data": weather_data}
                event_type = "weather_action"

            elif current_node_name == "answer":
                event_description = "Final answer being generated."
                event_type = "answer_generation"

            elif current_node_name == "__end__":
                event_description = "Agent completed."
                event_type = "end"

            trace_events_for_frontend.append(
                TraceEvent(
                    step=i + 1,
                    node_name=current_node_name,
                    description=event_description,
                    details=event_details,
                    event_type=event_type,
                )
            )

            print(f"Step {i+1} - Node: {current_node_name} - {event_description}")

        # Extract final AIMessage
        if s:
            final_state = s.get("__end__", None) or s[list(s.keys())[0]]
            if final_state and "messages" in final_state:
                for msg in reversed(final_state["messages"]):
                    if isinstance(msg, AIMessage):
                        final_message = msg.content
                        break

        if not final_message:
            raise HTTPException(
                status_code=500,
                detail="Agent did not produce a final response.",
            )

        print("--- Agent Completed ---")
        return AgentResponse(response=final_message, trace_events=trace_events_for_frontend)

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Internal Server Error: {e}"
        )


@app.get("/health")
async def health_check():
    return {"status": "ok"}
