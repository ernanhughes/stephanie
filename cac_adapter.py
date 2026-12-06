"""CAC read-only adapter for Stephanie.

Generated deterministically from `cultivation-app.json` by
`scripts/emit_adapters.py`. Do not edit the block between the generated markers;
application-specific extensions belong after the extension point and must carry
a `# CAC-EXTENSION: <reason>` marker.

Generator: cac-adapter-template 1.0.0
Contract: 0.2.0
SDK: >=0.3.0,<0.4.0
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

try:
    from cultivation import CultivationAdapter, STANDARD_OPERATIONS, load_manifest
except ImportError:  # optional explicit SDK checkout for local adoption checks
    _sdk = os.environ.get("CULTIVATION_SDK")
    if not _sdk:
        raise
    sys.path.insert(0, _sdk)
    from cultivation import CultivationAdapter, STANDARD_OPERATIONS, load_manifest

# CAC-GENERATOR-VERSION: 1.0.0
# CAC-CONTRACT-VERSION: 0.2.0
# CAC-SDK: >=0.3.0,<0.4.0
# CAC-GENERATED-BLOCK-START
MANIFEST = load_manifest(HERE / "cultivation-app.json")


def _health() -> dict[str, Any]:
    return dict(MANIFEST["health"])


def _activity() -> dict[str, Any]:
    return dict(MANIFEST.get("activity") or {"active_operations": [], "queued_work": 0})


def _metrics() -> dict[str, Any]:
    return dict(MANIFEST.get("quality") or {"measures": []})


def _problems() -> dict[str, Any]:
    return {
        "problems": list((MANIFEST.get("health") or {}).get("problems") or []),
        "needs": dict(MANIFEST.get("needs") or {}),
        "dependencies": list((MANIFEST.get("health") or {}).get("dependencies") or []),
    }


class StephanieAdapter(CultivationAdapter):
    def __init__(self) -> None:
        app = MANIFEST["application"]
        super().__init__(
            app_id=app["id"],
            name=app["name"],
            version=app["version"],
            kind=app["kind"],
            category=app["category"],
            purpose=app["purpose"],
            purpose_authority=app["purpose_authority"],
            owner=app["owner"],
            repository=app.get("repository"),
            participation_level=app["participation_level"],
            participation_basis=app.get("participation_basis", "declared"),
            providers={
                "health": _health,
                "activity": _activity,
                "metrics": _metrics,
                "problems": _problems,
            },
        )
        source = MANIFEST.get("source") or {}
        self.set_source(
            revision=str(source.get("revision") or "unknown"),
            branch=str(source.get("branch") or "unknown"),
            dirty=bool(source.get("dirty")),
        )

    def capabilities(self) -> dict[str, Any]:
        return {"capabilities": MANIFEST["capabilities"], "standard_operations": list(STANDARD_OPERATIONS)}

    def contract(self) -> dict[str, Any]:
        return {
            "cac_version": MANIFEST["cac_version"],
            "standard_operations": list(STANDARD_OPERATIONS),
            "health_dimensions": list((MANIFEST.get("health") or {}).get("dimensions", {}).keys()),
            "manifest": MANIFEST,
        }


if __name__ == "__main__":
    raise SystemExit(StephanieAdapter().run_cac_cli(sys.argv[1:]))

# CAC-EXTENSION-POINT: add application-specific providers or operation overrides below.
# Prefix each block with `CAC-EXTENSION: <reason>` so drift checks can
# distinguish a deliberate extension from accidental generated-block drift.
# CAC-GENERATED-BLOCK-END
