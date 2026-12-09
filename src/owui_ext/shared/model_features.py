"""Model-metadata feature helpers shared across owui_ext tool plugins."""

from typing import Optional


def bound_knowledge_types(builtin_tools: dict) -> set[str]:
    """The types of the knowledge Core bound to its query_knowledge_files as ``__model_knowledge__``."""
    query = builtin_tools.get("query_knowledge_files", {}).get("callable")
    bound = (getattr(query, "__extra_params__", None) or {}).get("__model_knowledge__")
    return {
        item["type"]
        for item in (bound if isinstance(bound, list) else ())
        if isinstance(item, dict) and isinstance(item.get("type"), str) and item.get("id")
    }


def model_knowledge_tools_enabled(model: Optional[dict]) -> bool:
    """Return True if model-level builtin knowledge tools are enabled."""
    if not isinstance(model, dict):
        return True
    builtin_tools = model.get("info", {}).get("meta", {}).get("builtinTools", {})
    if not isinstance(builtin_tools, dict):
        return True
    return bool(builtin_tools.get("knowledge", True))
