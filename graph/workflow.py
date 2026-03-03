from langgraph.graph import StateGraph, START, END
from graph.state import PipelineState


def _stub_data_prep(state: PipelineState) -> dict:
    """Stub data_prep node — returns placeholder paths for scaffold smoke testing.

    Replace this with the real run_data_prep() from agents/data_prep_agent.py
    when wiring the full Phase 1 pipeline.
    """
    return {
        "corpus_path": "stub",
        "contrastive_pairs_path": "stub",
        "true_labels_path": "stub",
        "hf_dataset_pushed": False,
    }


def build_graph(data_prep_fn=None):
    """Build and compile the LangGraph StateGraph.

    Args:
        data_prep_fn: Callable that accepts PipelineState and returns a dict of
                      state updates. Defaults to _stub_data_prep for testing.

    Returns:
        Compiled CompiledStateGraph ready for graph.invoke().
    """
    node_fn = data_prep_fn if data_prep_fn is not None else _stub_data_prep

    builder = StateGraph(PipelineState)
    builder.add_node("data_prep", node_fn)
    builder.add_edge(START, "data_prep")
    builder.add_edge("data_prep", END)
    return builder.compile()
