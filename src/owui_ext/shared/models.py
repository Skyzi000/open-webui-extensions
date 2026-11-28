"""Model listing helpers shared by ``llm_review`` and ``multi_model_council``.

Both plugins need to enumerate the models available to the current
user (filtering out filter pipelines and applying Open WebUI's own
``get_filtered_models`` access rules) and extract their IDs into a
deduplicated list. The two implementations were byte-identical except
for ``list`` vs ``typing.List`` annotations.

Lives in its own shared dep so non-using plugins (sub_agent / magi /
parallel_tools) don't include this code in their bundle; the inliner
has no tree-shaking. It follows the same shared-dep "no mixing external
+ cross-shared imports" rule that already shaped
``shared.tool_execution`` / ``shared.mcp_tools`` / ``shared.skills``:
the tiny ``maybe_await`` helper is inlined privately rather than
imported from ``shared.async_utils``.

Note: ``parse_model_ids`` is **not** here. The two plugins'
``parse_model_ids`` copies look almost identical but diverge on a
behaviorally important detail: ``llm_review`` preserves duplicates intentionally
(same model + different personas → multiple agent slots), while
``multi_model_council`` deduplicates (no point in two votes from the
same model). Each plugin keeps its own version.
"""

import re
from typing import Any

from fastapi import Request


async def _models_maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


async def check_resolved_model_access(request: Request, requested_id: str, model: dict, user: Any) -> None:
    """Apply Core's access checks to a member's resolved route."""
    from open_webui.env import BYPASS_MODEL_ACCESS_CONTROL, VERSION

    if user.role != "user" or BYPASS_MODEL_ACCESS_CONTROL:
        return
    if getattr(request.state, "direct", False) and model is getattr(request.state, "model", None):
        return
    requested = request.app.state.MODELS.get(requested_id) or {}

    from open_webui.utils.models import check_model_access

    if requested.get("owned_by") == "arena":
        await _models_maybe_await(check_model_access(user, requested))
        if model.get("id") == requested_id:
            return
        release = re.match(r"v?(\d+)\.(\d+)\.(\d+)", VERSION)
        if release is None:
            raise ValueError(f"Cannot determine Arena access rules for Core version {VERSION!r}")
        if tuple(map(int, release.groups())) < (0, 8, 11):
            return

    await _models_maybe_await(check_model_access(user, model))


async def _visible_shared_models(request: Request, user: Any) -> tuple[list[dict], set[str]]:
    from open_webui.utils.models import get_all_models, get_filtered_models

    all_models = await get_all_models(request, refresh=False, user=user)

    filtered = []
    for model in all_models:
        if "pipeline" in model and model["pipeline"].get("type") == "filter":
            continue
        filtered.append(model)

    models = await _models_maybe_await(get_filtered_models(filtered, user))
    return models, {model["id"] for model in all_models}


async def _include_tether_models(models: list[dict], shared: set[str], user: Any) -> list[dict]:
    try:
        from open_webui.routers.openai import get_tether_models
    except ImportError:
        return models
    # A shared model wins its id even where this user may not open it, as Core resolves that id to the shared model.
    return [*models, *(model for model in (await get_tether_models(user)).values() if model["id"] not in shared)]


async def get_available_models(request: Request, user: Any) -> list[dict]:
    """Return the models visible to *user* without its filter pipelines, the user's Tether models last."""
    models, shared = await _visible_shared_models(request, user)
    return await _include_tether_models(models, shared, user)


async def validate_model_ids(request: Request, user: Any, model_ids: list[str]) -> tuple[list[str], set[str]]:
    """Resolve requested model IDs, listing all alternatives only if an ID is unavailable."""
    models, shared = await _visible_shared_models(request, user)
    available_ids = set(extract_model_ids(models))
    unknown_ids = [model_id for model_id in model_ids if model_id not in available_ids]
    if not unknown_ids:
        return unknown_ids, available_ids

    try:
        from open_webui.routers.openai import get_tether_model
    except ImportError:
        return unknown_ids, available_ids
    for model_id in dict.fromkeys(unknown_ids):
        if model_id not in shared and await get_tether_model(request, user, model_id):
            available_ids.add(model_id)
    unknown_ids = [model_id for model_id in unknown_ids if model_id not in available_ids]
    if unknown_ids:
        available_ids = set(extract_model_ids(await _include_tether_models(models, shared, user)))
    return unknown_ids, available_ids


def extract_model_ids(models: list[dict]) -> list[str]:
    """Extract unique non-empty string IDs from *models* in source order."""
    ids: list[str] = []
    seen: set[str] = set()
    for model in models:
        model_id = model.get("id")
        if not isinstance(model_id, str):
            continue
        model_id = model_id.strip()
        if model_id and model_id not in seen:
            seen.add(model_id)
            ids.append(model_id)
    return ids
