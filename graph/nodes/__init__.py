# graph/nodes package — LangGraph node functions for each pipeline stage.
#
# Each node function has signature:
#   node_fn(state: PipelineState) -> dict
#
# The returned dict contains only the state keys this node updates.
# LangGraph merges the returned dict into the running PipelineState.
