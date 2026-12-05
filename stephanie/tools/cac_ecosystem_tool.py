"""Read-only Cultivation Application Contract (CAC) ecosystem tool for Stephanie.

Wraps the deterministic Mission Control CAC query/catalogue APIs so Stephanie
can answer questions about the application ecosystem using authoritative
evidence rather than conversational memory.

This tool is strictly read-only. It never executes application commands,
starts or stops services, modifies manifests or repositories, or creates
operational authority.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any

MISSION_BASE = "http://127.0.0.1:8790"


def _get(path: str) -> dict[str, Any]:
    url = f"{MISSION_BASE}{path}"
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


class CacEcosystemTool:
    """Read-only access to the Mission Control CAC application ecosystem."""

    def list_applications(self) -> dict[str, Any]:
        return _get("/api/cac/catalogue")

    def summary(self) -> dict[str, Any]:
        return _get("/api/cac/summary")

    def application_detail(self, app_id: str) -> dict[str, Any]:
        return _get(f"/api/cac/applications/{app_id}")

    def capabilities(self, q: str = "", app_id: str = "") -> dict[str, Any]:
        params = []
        if q:
            params.append(f"q={urllib.request.quote(q)}")
        if app_id:
            params.append(f"app_id={urllib.request.quote(app_id)}")
        suffix = ("?" + "&".join(params)) if params else ""
        return _get(f"/api/cac/capabilities{suffix}")

    def dependencies(self) -> dict[str, Any]:
        return _get("/api/cac/dependencies")

    def observations(self) -> dict[str, Any]:
        return _get("/api/cac/observations")

    def query(self, kind: str, q: str = "") -> dict[str, Any]:
        params = f"kind={urllib.request.quote(kind)}"
        if q:
            params += f"&q={urllib.request.quote(q)}"
        return _get(f"/api/cac/query?{params}")

    def ask(self, question: str) -> str:
        """Best-effort deterministic answer to a natural-language question.

        Maps common question patterns to the appropriate CAC query kind.
        Returns a human-readable summary grounded in Mission CAC evidence.
        """
        q = question.lower()
        if "available" in q or "running" in q or "healthy" in q:
            data = self.query("available")
            return data.get("answer", "No availability information.")
        if "problem" in q or "blocker" in q or "issue" in q:
            data = self.query("blockers")
            results = data.get("results") or []
            if not results:
                return "No blockers reported."
            lines = [f"- {r.get('app_id', r.get('application', '?'))}: {r.get('summary', r.get('problem', ''))}" for r in results]
            return "Reported blockers:\n" + "\n".join(lines)
        if "qualified" in q:
            data = self.query("qualified")
            return data.get("answer", "No qualification information.")
        if "governed" in q or "approval" in q:
            data = self.query("governed")
            return data.get("answer", "No governed capability information.")
        if "capabilit" in q or "help" in q or "improve" in q or "book" in q:
            data = self.capabilities(q="book" if "book" in q else question)
            caps = data.get("items") or []
            if not caps:
                return "No matching capabilities found."
            lines = [f"- {c.get('qualified_id', c.get('id'))}: {c.get('description', '')}" for c in caps[:20]]
            return "Matching capabilities:\n" + "\n".join(lines)
        # Default: application inventory
        data = self.summary()
        return (
            f"Ecosystem: {data.get('cac_participants', '?')} CAC participants "
            f"out of {data.get('inventoried', '?')} inventoried projects "
            f"({data.get('coverage_pct', '?')}% coverage)."
        )