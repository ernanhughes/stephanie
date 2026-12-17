# stephanie/services/llm_service.py
from __future__ import annotations

import re
import os
import time
import hashlib
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import litellm

from stephanie.constants import (API_BASE, API_KEY, NAME, PROMPT_PATH,
                                 SAVE_PROMPT, STRATEGY)
from stephanie.services.service_protocol import Service
from stephanie.utils.llm_utils import remove_think_blocks
from stephanie.utils.secret_utils import redact_secrets


class FreeFirstRouteError(RuntimeError):
    def __init__(self, evidence: Dict[str, Any]):
        self.evidence = evidence
        super().__init__(f"free-first routing stopped: {evidence.get('state', 'unknown')}")


class LLMService(Service):
    """
    Centralized LLM access for agents.
    - Applies symbolic rules (agent/prompt) before each call (if RulesService present)
    - Optional cache via memory.prompts.find_similar_prompt
    - Optional persistence via memory.prompts.save (prompt + response)
    - Uniform error logging

    Public API:
      complete(prompt, *, context, agent_cfg, agent_name, remove_think=True, llm_cfg_override=None)
      chat(messages,  *, context, agent_cfg, agent_name, remove_think=True, llm_cfg_override=None)
    """

    def __init__(self, cfg: Dict, memory, container, logger):
        self.cfg = cfg or {}
        self.memory = memory
        self.container = container
        self.logger = logger
        self._initialized = False
        # Optional Worker-backed model routing. When enabled, Worker owns
        # provider selection, free-first routing, the preferred model and
        # spending authority; Stephanie sends only a policy name and a data
        # policy. Disabled by default; see `model_defaults` in the config and
        # docs/worker-free-models.md.
        self._model_defaults: Dict[str, Any] = dict(self.cfg.get("model_defaults") or {})
        self._worker_bridge = None
        from stephanie.services.free_first_chat import FreeFirstChatRouter
        routing_cfg = dict((self.cfg.get("chat_runtime") or {}).get("routing") or {})
        self._free_first_chat = FreeFirstChatRouter(
            routing_cfg, api_key=routing_cfg.get("api_key") or os.environ.get("OPENCODE_API_KEY")
        )

        # Optional rules service
        try:
            self.rules = container.get("rules")
        except Exception:
            self.rules = None

    @property
    def name(self) -> str:
        return "llm"

    def initialize(self, **kwargs) -> None:
        self._initialized = True
        self.logger.log("LLMServiceInitialized", {"enabled": True})

    def health_check(self) -> Dict[str, Any]:
        ok = True
        try:
            _ = litellm  # import succeeded
        except Exception:
            ok = False
        return {
            "status": "healthy" if (self._initialized and ok) else "uninitialized",
            "has_rules": bool(self.rules),
            "has_prompts_store": hasattr(self.memory, "prompts"),
        }

    def shutdown(self) -> None:
        self._initialized = False

    # --------------------- Optional Worker-backed routing ---------------------

    def _bridge(self):
        if self._worker_bridge is None:
            from stephanie.services.worker_model_bridge import WorkerModelBridge

            self._worker_bridge = WorkerModelBridge(
                base_url=str(self._model_defaults.get("worker_base_url") or "http://127.0.0.1:7317")
            )
        return self._worker_bridge

    def _worker_data_policy(self, context: Dict[str, Any]) -> str:
        """Worker data policy for this call: caller, then config, then private."""
        return str(
            (context or {}).get("worker_data_policy")
            or self._model_defaults.get("data_policy")
            or "private"
        )

    def _try_worker_model_defaults(
        self, prompt: str, *, context: Dict[str, Any] | None = None
    ) -> Optional[str]:
        """Submit the prompt to Worker's governed model path.

        Stephanie sends no physical model id and does no local route selection:
        Worker owns free-first routing, the preferred model and spending
        authority. A Worker BLOCKED/failure raises ``WorkerGovernedError`` (a
        ``ProviderInvocationError``) carrying Worker's failure code; it is not
        swallowed, so this call can never silently continue on a different
        model. The observed identity/cost/usage is retained for the caller.
        """
        bridge = self._bridge()
        context = context or {}
        policy = str(self._model_defaults.get("policy") or "default")
        result = bridge.submit_governed(
            prompt,
            policy=policy,
            data_policy=self._worker_data_policy(context),
        )
        self._model_defaults["_last_route"] = (
            result.observed_id or result.observed_model or result.requested_route
        )
        self._model_defaults["_last_worker_result"] = result.as_metadata()
        self.logger.log(
            "LLMWorkerRoute",
            {
                "policy": result.policy,
                "requested_route": result.requested_route,
                "observed": result.observed_id or result.observed_model,
                "provider": result.observed_provider,
                "tier": result.economic_tier,
                "cost_status": result.cost_status,
            },
        )
        return result.text

    # --------------------- Public API ---------------------

    def complete(
        self,
        prompt: str,
        *,
        context: Dict[str, Any],
        agent_cfg: Dict[str, Any],
        agent_name: str,
        remove_think: bool = True,
        llm_cfg_override: Optional[Dict[str, Any]] = None,
        add_to_history: bool = True,
        preferences: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Single turn completion (string prompt). Returns dict:
        {
          "text": str,
          "model_name": str | None,
          "cached": bool
        }
        """
        resolved_cfg = self._resolve_cfg(agent_cfg, context)
        props = llm_cfg_override or self._llm_props(resolved_cfg)

        # Cache fast-path (optional)
        cached_text = self._maybe_fetch_cached_response(
            agent_name=agent_name,
            prompt=prompt,
            agent_cfg=resolved_cfg,
        )
        if cached_text is not None:
            out = remove_think_blocks(cached_text) if remove_think else cached_text
            if add_to_history:
                self._append_prompt_history(context, agent_name, prompt, {"response": out}, preferences)
            return {"text": out, "model_name": props.get(NAME), "cached": True}

        # Optional Worker-backed routing. Worker owns the model decision, so a
        # BLOCKED/failure propagates with Worker's failure code instead of
        # falling through to a different model for the same call. The normal
        # provider below remains the path when Worker routing is not enabled.
        if self._model_defaults.get("enabled", False):
            worker_text = self._try_worker_model_defaults(prompt, context=context)
            if add_to_history:
                self._append_prompt_history(context, agent_name, prompt, {"response": worker_text}, preferences)
            return {
                "text": worker_text,
                "model_name": self._model_defaults.get("_last_route") or "worker",
                "cached": False,
                "worker": self._model_defaults.get("_last_worker_result"),
            }

        # Call LLM
        try:
            messages = [{"role": "user", "content": prompt}]
            call_params = {
                "model": props[NAME],
                "messages": messages,
                "api_base": props[API_BASE],
            }
            if props.get(API_KEY):
                call_params["api_key"] = props[API_KEY]
            resp = litellm.completion(**call_params)
            output = resp["choices"][0]["message"]["content"]
            text = remove_think_blocks(output) if remove_think else output

            # Persist prompt/response if enabled
            self._maybe_persist_prompt(
                text=text,
                prompt=prompt,
                agent_name=agent_name,
                agent_cfg=resolved_cfg,
                context=context,
            )

            if add_to_history:
                self._append_prompt_history(context, agent_name, prompt, {"response": text}, preferences)

            return {"text": text, "model_name": props.get(NAME), "cached": False}

        except Exception as e:
            self.logger.log("LLMCallError", {"error_type": type(e).__name__})
            raise

    def chat(
        self,
        messages: list[dict],
        *,
        context: Dict[str, Any],
        agent_cfg: Dict[str, Any],
        agent_name: str,
        remove_think: bool = True,
        llm_cfg_override: Optional[Dict[str, Any]] = None,
        add_to_history: bool = False,
        preferences: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Multi-turn chat (messages). No caching by default.
        Returns same shape as `complete`.
        """
        resolved_cfg = self._resolve_cfg(agent_cfg, context)
        props = llm_cfg_override or self._llm_props(resolved_cfg)
        self._enforce_sis_local_route(props, context)

        started = time.perf_counter()
        try:
            resp = litellm.completion(**self._chat_call_params(props, messages))
            result = self._chat_result(resp, props, remove_think, started)
            if add_to_history:
                # Store only the last user prompt + output pair
                last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
                self._append_prompt_history(context, agent_name, last_user, {"response": result["text"]}, preferences)

            # No automatic DB persistence for chat; callers can do it if needed
            return result

        except Exception as e:
            self.logger.log("LLMChatError", {"error_type": type(e).__name__})
            raise

    async def achat(
        self,
        messages: list[dict],
        *,
        context: Dict[str, Any],
        agent_cfg: Dict[str, Any],
        agent_name: str,
        remove_think: bool = True,
        llm_cfg_override: Optional[Dict[str, Any]] = None,
        add_to_history: bool = False,
        preferences: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Async counterpart to ``chat`` so request cancellation reaches LiteLLM."""
        resolved_cfg = self._resolve_cfg(agent_cfg, context)
        props = llm_cfg_override or self._llm_props(resolved_cfg)
        selected_route = str(context.get("selected_model") or "automatic")
        explicit_local = selected_route.startswith("local/")
        if explicit_local:
            local_model = selected_route.removeprefix("local/")
            if not local_model.startswith("ollama/"):
                raise ValueError("Unsupported local chat model route")
            local_model_id = local_model.removeprefix("ollama/").lower()
            local_model_tokens = set(re.split(r"[/_:-]+", local_model_id))
            if "cloud" in local_model_tokens:
                raise ValueError("Cloud-tagged Ollama models are not eligible for local conversational inference")
            if ("embed" in local_model_id or "embedding" in local_model_id
                    or local_model_id.startswith(("all-minilm", "bge-m3"))):
                raise ValueError("Embedding-only Ollama models are not eligible for conversational inference")
            props = {**props, NAME: local_model}
        started = time.perf_counter()
        try:
            routing_cfg = dict((self.cfg.get("chat_runtime") or {}).get("routing") or {})
            data_class = str(context.get("data_class", "unknown"))
            pinned = bool(llm_cfg_override or
                          (resolved_cfg.get("model") or {}).get("pinned", False))
            requested_external = selected_route if selected_route not in {"", "automatic"} and not explicit_local else None
            if explicit_local:
                routed_response, routing = None, {"state": "explicit_local", "route": selected_route}
            else:
                routed_response, routing = await self._free_first_chat.complete(
                messages,
                call=litellm.acompletion,
                data_class=data_class,
                required_capabilities=set(routing_cfg.get("required_capabilities", ["conversation"])),
                pinned=pinned,
                pinned_route=str(routing_cfg.get("pinned_route") or "") or None,
                requested_route=requested_external,
                subscription_allowed=bool(context.get("subscription_allowed", True)),
                session_id=(
                    "ses_" + hashlib.sha256(
                        f"stephanie-chat:{context.get('conversation_id')}".encode("utf-8")
                    ).hexdigest()[:24]
                    if context.get("conversation_id") is not None else None
                ),
                timeout=min(int(props.get("timeout") or 90), 45),
                max_tokens=min(int(props.get("max_tokens") or 768), 512),
                )
            if routed_response is not None:
                route = str(routing["route"])
                provider_id, model_id = route.split("/", 1)
                route_cfg = next(
                    item for item in routing_cfg.get("routes", [])
                    if item.get("provider") == provider_id and item.get("model") == model_id
                )
                routed_props = {
                    **props,
                    NAME: "openai/" + model_id,
                    API_BASE: route_cfg["endpoint"],
                    API_KEY: self._free_first_chat.api_key,
                }
                result = self._chat_result(routed_response, routed_props, remove_think, started)
                result["model_name"] = route
                result["provider"] = provider_id
                result["provider_transport"] = "openai-compatible"
                result["routing"] = routing
                if add_to_history:
                    last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
                    self._append_prompt_history(context, agent_name, last_user, {"response": result["text"]}, preferences)
                return result
            if requested_external and routing.get("state") != "selected":
                evidence = {"state": routing.get("state", "unknown"), "requested_route": requested_external,
                            "fallback_allowed": False, "failures": routing.get("failures", [])}
                raise FreeFirstRouteError(evidence)
            if (not explicit_local and routing.get("state") not in {"disabled", "explicitly_pinned", "no_privacy_eligible_free_route"}
                    and not routing.get("fallback_allowed", False)):
                evidence = {
                    "state": routing.get("state", "unknown"),
                    "failures": [
                        {
                            key: failure.get(key)
                            for key in ("route", "state", "detail", "retry_after_seconds")
                            if failure.get(key) is not None
                        }
                        for failure in routing.get("failures", [])
                        if isinstance(failure, dict)
                    ],
                }
                self.logger.log("SISChatRouteStopped", evidence)
                raise FreeFirstRouteError(evidence)
            self._enforce_sis_local_route(props, context)
            response = await litellm.acompletion(
                **self._chat_call_params(props, messages)
            )
            result = self._chat_result(response, props, remove_think, started)
            if routing.get("state") not in {"disabled", "explicitly_pinned", "explicit_local"}:
                result["routing"] = {
                    "state": "local_fallback", "reason": routing,
                    "route": result.get("model_name"),
                }
            if add_to_history:
                last_user = next(
                    (m["content"] for m in reversed(messages) if m.get("role") == "user"),
                    "",
                )
                self._append_prompt_history(
                    context,
                    agent_name,
                    last_user,
                    {"response": result["text"]},
                    preferences,
                )
            return result
        except Exception as e:
            self.logger.log("LLMChatError", {"error_type": type(e).__name__})
            raise

    @staticmethod
    def _enforce_sis_local_route(props: Dict[str, Any], context: Dict[str, Any]) -> None:
        """Keep SIS conversational calls from bypassing the per-turn route policy."""
        if not context.get("sis_data_policy_enforced"):
            return
        model = str(props.get(NAME) or "").lower()
        api_base = str(props.get(API_BASE) or "").lower()
        endpoint_host = urlparse(api_base).hostname
        local = model.startswith("ollama/") and endpoint_host in {"localhost", "127.0.0.1", "::1"}
        if not local:
            raise ValueError("SIS data policy permits only a loopback Ollama fallback outside the approved route router")
        model_id = model.removeprefix("ollama/")
        model_tokens = set(re.split(r"[/_:-]+", model_id))
        if "cloud" in model_tokens:
            raise ValueError("Cloud-tagged Ollama models are not eligible as a local fallback")
        if "embed" in model_id or "embedding" in model_id or model_id.startswith(("all-minilm", "bge-m3")):
            raise ValueError("Embedding-only Ollama models are not eligible as a conversational fallback")

    @staticmethod
    def _chat_call_params(props: Dict[str, Any], messages: list[dict]) -> dict:
        call_params = {
            key: props[key]
            for key in ("timeout", "max_tokens", "temperature", "top_p")
            if props.get(key) is not None
        }
        call_params.update(
            {"model": props[NAME], "messages": messages, "api_base": props[API_BASE]}
        )
        if props.get(API_KEY):
            call_params["api_key"] = props[API_KEY]
        return call_params

    @classmethod
    def _chat_result(cls, response, props, remove_think: bool, started: float) -> dict:
        output = response["choices"][0]["message"]["content"]
        text = remove_think_blocks(output) if remove_think else output
        response_model = cls._response_value(response, "model") or props.get(NAME)
        usage = cls._response_value(response, "usage")
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        elif hasattr(usage, "dict"):
            usage = usage.dict()
        if not isinstance(usage, dict):
            usage = None
        response_id = cls._response_value(response, "id")
        choice = response["choices"][0]
        finish_reason = (
            choice.get("finish_reason")
            if isinstance(choice, dict)
            else getattr(choice, "finish_reason", None)
        )
        configured_model = str(props.get(NAME) or "")
        provider = cls._response_value(response, "provider") or (
            configured_model.split("/", 1)[0] if "/" in configured_model else None
        )
        return {
            "text": text,
            "model_name": response_model,
            "provider": provider,
            "response_id": response_id,
            "usage": usage,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "finish_reason": finish_reason,
            "cached": False,
        }

    @staticmethod
    def _response_value(response, key: str):
        try:
            if isinstance(response, dict):
                return response.get(key)
            return getattr(response, key, None)
        except Exception:
            return None

    # --------------------- Internals ---------------------

    def _resolve_cfg(self, agent_cfg: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply symbolic rules to the agent cfg (agent + prompt layers), return resolved cfg.
        """
        cfg = dict(agent_cfg or {})
        try:
            if self.rules:
                cfg = self.rules.apply_to_agent(cfg, context)  # agent-level overrides (model, adapters, etc.)
                # We let prompt rules be applied by the prompt loader normally; keeping this here for symmetry:
                cfg = self.rules.apply_to_prompt(cfg, context)
        except Exception as e:
            self.logger.log("LLMResolveCfgWarn", {"error": redact_secrets(str(e))})
        return cfg

    def _llm_props(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        model_cfg = (cfg or {}).get("model", {}) or {}
        if not model_cfg:
            # Reasonable defaults if omitted
            return {
                NAME: "ollama/qwen3",
                API_BASE: "http://localhost:11434",
                API_KEY: None,
                "timeout": 60,
            }
        return {
            NAME: model_cfg.get(NAME, "ollama/qwen3"),
            API_BASE: model_cfg.get(API_BASE, "http://localhost:11434"),
            API_KEY: model_cfg.get(API_KEY),
            "timeout": model_cfg.get("timeout", 60),
            "max_tokens": model_cfg.get("max_tokens"),
            "temperature": model_cfg.get("temperature"),
            "top_p": model_cfg.get("top_p"),
        }

    def _maybe_fetch_cached_response(self, *, agent_name: str, prompt: str, agent_cfg: Dict[str, Any]) -> Optional[str]:
        try:
            use_cache = bool(agent_cfg.get("use_memory_for_fast_prompts", False))
            if not (use_cache and hasattr(self.memory, "prompts")):
                return None
            prior = self.memory.prompts.find_similar_prompt(
                agent_name=agent_name,
                prompt_text=prompt,
                strategy=agent_cfg.get(STRATEGY, ""),
                similarity_threshold=0.8,
            )
            if prior:
                chosen = prior[0]
                self.logger.log(
                    "LLMCacheHit",
                    {
                        "agent": agent_name,
                        "strategy": agent_cfg.get(STRATEGY, ""),
                        "prompt_key": agent_cfg.get(PROMPT_PATH, ""),
                        "count": len(prior),
                        "emoji": "📦🔁💬",
                    },
                )
                return chosen.get("response_text")
        except Exception as e:
            self.logger.log("LLMCacheWarn", {"error": str(e)})
        return None

    def _maybe_persist_prompt(
        self,
        *,
        text: str,
        prompt: str,
        agent_name: str,
        agent_cfg: Dict[str, Any],
        context: Dict[str, Any],
    ) -> None:
        try:
            if not (agent_cfg.get(SAVE_PROMPT, False) and hasattr(self.memory, "prompts")):
                return
            self.memory.prompts.save(
                context.get("goal"),
                agent_name=agent_name,
                prompt_key=agent_cfg.get(PROMPT_PATH, ""),
                prompt_text=prompt,
                response=text,
                strategy=agent_cfg.get(STRATEGY, ""),
                pipeline_run_id=context.get("pipeline_run_id"),
                version=agent_cfg.get("version", 1),
            )
        except Exception as e:
            self.logger.log("LLMPersistWarn", {"error": str(e)})

    def _append_prompt_history(
        self,
        context: Dict[str, Any],
        agent: str,
        prompt: str,
        metadata: Dict[str, Any] | None,
        preferences: Dict[str, Any] | None,
    ) -> None:
        try:
            if "prompt_history" not in context:
                context["prompt_history"] = {}
            if agent not in context["prompt_history"]:
                context["prompt_history"][agent] = []
            entry = {
                "prompt": prompt,
                "agent": agent,
                "preferences": preferences or {},
            }
            if metadata:
                entry.update(metadata)
            context["prompt_history"][agent].append(entry)
        except Exception:
            # history is non-critical; never fail the run
            pass
