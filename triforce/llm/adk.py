"""Turns a registry model into what ADK's ``Agent(model=...)`` takes."""

from __future__ import annotations

import importlib.util
import logging
import os
from typing import Any

from triforce.llm.types import Model, RouteRequest

logger = logging.getLogger(__name__)


def adk_model(model: Model) -> Any:
    """The model name for Gemini, a ``LiteLlm`` for LM Studio.

    Raises ``ImportError`` when the ``lmstudio`` extra is not installed.
    """
    if model.provider != "lmstudio":
        return model.base_id

    # Without this, importing litellm downloads a price list from GitHub.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm  # noqa: F401 — ADK imports it lazily, so check it here
    from google.adk.models.lite_llm import LiteLlm

    from triforce.llm.adk_lmstudio import ContextCheckedClient
    from triforce.llm.providers.lmstudio import DEFAULT_LMSTUDIO_BASE_URL, LMStudioProvider

    return LiteLlm(
        model=f"openai/{model.base_id}",
        api_base=os.getenv("LMSTUDIO_BASE_URL") or DEFAULT_LMSTUDIO_BASE_URL,
        api_key=os.getenv("LMSTUDIO_API_KEY") or "lm-studio",
        llm_client=ContextCheckedClient(LMStudioProvider(), model.base_id),
    )


INSTALL_LITELLM = ("install the extra with `uv sync --extra lmstudio`, naming the other extras "
                   "you use too")


def have_litellm() -> bool:
    return importlib.util.find_spec("litellm") is not None


#: Agents whose fallback was already announced: the Executor asks before each message.
_told: dict[str, object] = {}


def agent_model(agent: str) -> tuple[Model, Any]:
    """The registry model the router picks for ``agent``, and its ADK form."""
    from triforce.llm.router import get_router

    router = get_router()
    chosen, _ = router.options(agent)[0]
    # Before asking LM Studio: without litellm its answer makes no difference.
    if chosen.provider == "lmstudio" and not have_litellm():
        return _without_litellm(router, agent, chosen)
    model = router.route(RouteRequest(agent=agent)).model
    try:
        return model, adk_model(model)
    except ImportError as exc:
        return _without_litellm(router, agent, model, exc)


def _without_litellm(router: Any, agent: str, chosen: Model,
                     cause: ImportError | None = None) -> tuple[Model, Any]:
    fallback = next(((m, why) for m, why in router.options(agent) if m.provider != "lmstudio"), None)
    if fallback is None:
        raise RuntimeError(f"agent {agent!r} runs on {chosen.id}, which needs litellm; "
                           f"{INSTALL_LITELLM}") from cause
    model, why = fallback
    mine = object()
    if _told.setdefault(agent, mine) is mine:  # one step, so two threads cannot both tell
        logger.warning("litellm is missing, so agent %s uses its fallback %s; %s",
                       agent, model.id, INSTALL_LITELLM)
    router.record(agent, model, why)
    return model, adk_model(model)
