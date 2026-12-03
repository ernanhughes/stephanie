from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from stephanie.tools import mission_books
from stephanie.tools.protocol import registered_tools

router = APIRouter(prefix="/api/mission-tools", tags=["mission-tools"])
_READ_TOOLS = {
    "mission_list_registered_books": mission_books.mission_list_registered_books,
    "mission_resolve_registered_book": mission_books.mission_resolve_registered_book,
    "mission_list_book_chapters": mission_books.mission_list_book_chapters,
    "mission_read_current_chapter": mission_books.mission_read_current_chapter,
    "mission_search_current_chapter": mission_books.mission_search_current_chapter,
    "mission_get_current_writer_findings": mission_books.mission_get_current_writer_findings,
    "mission_get_review_studio_proposal": mission_books.mission_get_review_studio_proposal,
}


class ToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    params: dict[str, Any]


@router.get("")
def mission_tool_manifest(request: Request) -> dict[str, Any]:
    mission_cfg = request.app.state.cfg.get("mission_context", {}) or {}
    if not mission_cfg.get("enabled", False):
        raise HTTPException(status_code=503, detail="Mission read tools are disabled")
    specs = {spec.name: spec for spec in registered_tools() if spec.name in _READ_TOOLS}
    return {"read_only": True, "tools": [
        {"name": name, "version": specs[name].version, "summary": specs[name].summary,
         "input_schema": specs[name].input_schema}
        for name in _READ_TOOLS if name in specs
    ]}


@router.post("/{tool_name}")
async def invoke_mission_tool(tool_name: str, payload: ToolRequest, request: Request) -> dict[str, Any]:
    mission_cfg = request.app.state.cfg.get("mission_context", {}) or {}
    if not mission_cfg.get("enabled", False):
        raise HTTPException(status_code=503, detail="Mission read tools are disabled")
    if tool_name not in _READ_TOOLS:
        raise HTTPException(status_code=404, detail="Unknown read-only Mission tool")
    try:
        registry = getattr(request.app.state, "tool_registry", None)
        if registry is None:
            raise HTTPException(status_code=503, detail="Mission tool registry is unavailable")
        result = await registry.call(tool_name, payload.params)
        if "error" in result:
            raise HTTPException(status_code=422 if result.get("path") else 503, detail=result["error"])
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Mission tool unavailable ({type(exc).__name__})") from exc
