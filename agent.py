# import dependencies
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing import Annotated, TypedDict, Optional
import requests
import os
from dotenv import load_dotenv
load_dotenv()

# 2. Initialize Gemini LLM
api_key = os.environ.get("GOOGLE_API_KEY")
if not api_key:
    raise RuntimeError("GOOGLE_API_KEY is not set. Add it to your .env file.")
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    api_key=api_key
)

# 3. Define State
# Uses the standard LangGraph "messages" schema (list of BaseMessage, merged via
# add_messages) so this graph works with LangGraph Studio's Chat tab, multi-turn
# threads, and other tooling that expects that shape out of the box.
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    needs_tool: bool
    amount: Optional[float]
    from_cur: Optional[str]
    to_cur: Optional[str]
    tool_result: Optional[str]

# 4. Define Nodes

# --- Node 1: Agent ---
def agent_node(state: ChatState) -> dict:
    """
    Agent checks if it's a currency conversion query.
    If yes, extracts amount/from_cur/to_cur as plain text.
    If no, answers directly using the LLM's own knowledge.
    """
    question = state["messages"][-1].content

    prompt = ChatPromptTemplate.from_template("""
    The user said: "{question}".

    - If it's a currency conversion, extract:
      - amount (number)
      - from currency (3-letter code)
      - to currency (3-letter code)

    Reply in this format ONLY:
    amount=<number>, from=<FROM>, to=<TO>

    - If it's NOT a conversion, reply:
    no_tool=<your natural response>
    """)
    chain = prompt | llm | StrOutputParser()
    output = chain.invoke({"question": question}).strip()

    if output.startswith("amount="):
        try:
            parts = dict(item.split("=", 1) for item in output.split(", "))
            return {
                "needs_tool": True,
                "amount": float(parts["amount"]),
                "from_cur": parts["from"].upper(),
                "to_cur": parts["to"].upper(),
            }
        except (ValueError, KeyError):
            # Model didn't follow the format exactly; fall through to a direct answer
            # instead of crashing the graph.
            pass

    answer = output.removeprefix("no_tool=").strip() or output
    return {"needs_tool": False, "messages": [AIMessage(content=answer)]}

# --- Node 2: ConvertCurrency tool ---
def convert_currency(state: ChatState) -> dict:
    """Dynamic currency conversion using Frankfurter API."""
    amount = state.get("amount", 1.0)
    from_cur = state.get("from_cur")
    to_cur = state.get("to_cur")

    url = f"https://api.frankfurter.app/latest?amount={amount}&from={from_cur}&to={to_cur}"
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        rate = list(data["rates"].values())[0]
        tool_result = f"{amount} {from_cur} = {rate:.2f} {to_cur}"
    else:
        tool_result = "Error fetching conversion rate."

    return {"tool_result": tool_result}


def response_agent_node(state: ChatState) -> dict:
    """Refines the response from convert_currency into human-readable text."""
    prompt_text = f"""
    Here is a currency conversion result: '{state['tool_result']}'.
    Please convert it into a clear, human-readable sentence.
    """
    chain = llm | StrOutputParser()
    refined_response = chain.invoke(prompt_text).strip()
    return {"messages": [AIMessage(content=refined_response)]}

# 5. Build Graph
# --- Build the Graph ---
workflow = StateGraph(ChatState)

# Add nodes
workflow.add_node("agent", agent_node)
workflow.add_node("convert_currency_tool", convert_currency)
workflow.add_node("response_agent", response_agent_node)


# Conditional routing function
def route_condition(state: ChatState) -> str:
    if state.get("needs_tool"):
        return "convert_currency_tool"
    else:
        return END

# Conditional edges (agent can go either to currency_tool or END)
workflow.add_conditional_edges(
    "agent",
    route_condition,
    {
        "convert_currency_tool": "convert_currency_tool",
        END: END,
    }
)


# Normal edges
workflow.add_edge("convert_currency_tool", "response_agent")
workflow.add_edge("response_agent", END)

# Set entry point
workflow.set_entry_point("agent")

# Compile
app = workflow.compile()
