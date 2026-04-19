"""
Tools that the LangGraph agent can call.

Each tool is a plain Python function decorated with @tool.
LangGraph decides when to call them based on the user's message.
"""

from langchain_core.tools import tool
from rag.pipeline import RAGPipeline
from analytics.predict import predict_failure

_rag = RAGPipeline()


@tool
def search_documentation(question: str) -> str:
    """
    Search the equipment maintenance documentation to answer technical questions
    about the CVD system, error codes, maintenance procedures, or safety rules.
    """
    result = _rag.ask(question)
    sources_str = ", ".join(result.sources) if result.sources else "none"
    return f"{result.answer}\n\n[Sources: {sources_str}]"


@tool
def predict_equipment_failure(
    temperature_celsius: float,
    pressure_mtorr: float,
    gas_flow_sccm: float,
    hours_since_maintenance: int,
) -> str:
    """
    Predict whether a CVD reactor is at risk of failure based on current sensor readings.
    Returns risk level (LOW / MEDIUM / HIGH) and recommended action.

    Args:
        temperature_celsius: Reactor chamber temperature
        pressure_mtorr: Chamber pressure in mTorr
        gas_flow_sccm: Process gas flow rate in sccm
        hours_since_maintenance: Hours elapsed since last preventive maintenance
    """
    result = predict_failure(
        temperature_celsius=temperature_celsius,
        pressure_mtorr=pressure_mtorr,
        gas_flow_sccm=gas_flow_sccm,
        hours_since_maintenance=hours_since_maintenance,
    )
    return (
        f"Risk level: {result['risk']}\n"
        f"Failure probability: {result['probability']:.1%}\n"
        f"Recommended action: {result['action']}"
    )


@tool
def list_error_codes() -> str:
    """Return the list of known CVD system error codes and brief descriptions."""
    result = _rag.ask("List all error codes with brief descriptions")
    return result.answer
