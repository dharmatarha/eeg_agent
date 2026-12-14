import logging
import os
from typing import Any, Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from src import config

logger = logging.getLogger("eeg_agent.llm_factory")

_PROVIDER_ALIASES = {
    "qwen": "dashscope",
}

OPENAI_COMPAT_PROVIDERS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "base_url_key": "openrouter_api_base",
        "base_url_env": "OPENROUTER_API_BASE",
        "default_base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "model_key": "openrouter_model",
        "model_env": "OPENROUTER_MODEL",
        "require_api_key": True,
        "default_headers": {"X-Title": "EEG-ADK"},
    },
    "dashscope": {
        "base_url_key": "dashscope_api_base",
        "base_url_env": "DASHSCOPE_API_BASE",
        "default_base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "model_key": "dashscope_model",
        "model_env": "DASHSCOPE_MODEL",
        "require_api_key": True,
    },
    "minimax": {
        "base_url_key": "minimax_api_base",
        "base_url_env": "MINIMAX_API_BASE",
        "default_base_url": "https://api.minimax.io/v1",
        "api_key_env": "MINIMAX_API_KEY",
        "model_key": "minimax_model",
        "model_env": "MINIMAX_MODEL",
        "require_api_key": True,
    },
    "openai_compatible": {
        "base_url_key": "openai_compatible_api_base",
        "base_url_env": "OPENAI_COMPAT_API_BASE",
        "default_base_url": "http://localhost:8000/v1",
        "api_key_env": "OPENAI_COMPAT_API_KEY",
        "model_key": "openai_compatible_model",
        "model_env": "OPENAI_COMPAT_MODEL",
        "require_api_key": False,
    },
    "vllm": {
        "base_url_key": "vllm_api_base",
        "base_url_env": "VLLM_API_BASE",
        "default_base_url": "http://localhost:8000/v1",
        "api_key_key": "vllm_api_key",
        "api_key_env": "VLLM_API_KEY",
        "model_key": "vllm_model",
        "model_env": "VLLM_MODEL",
        "multimodal_model_key": "vlm_model",
        "multimodal_model_env": "VLM_MODEL",
        "require_api_key": False,
    },
}


def _resolve_role_settings(role: Optional[str]) -> dict[str, Any]:
    """Resolve optional per-role overrides from env vars and config `agents.<role>`."""
    if not role:
        return {}
    role_key = role.strip().lower()
    role_prefix = role_key.upper()
    role_cfg = config.get_val(f"agents.{role_key}")
    if not isinstance(role_cfg, dict):
        role_cfg = {}

    env_provider = os.environ.get(f"{role_prefix}_LLM_PROVIDER", "").strip()
    env_model = os.environ.get(f"{role_prefix}_LLM_MODEL", "").strip()
    env_temp = os.environ.get(f"{role_prefix}_TEMPERATURE", "").strip()

    resolved: dict[str, Any] = {
        "provider": env_provider or (str(role_cfg.get("provider") or "").strip() or None),
        "model": env_model or (str(role_cfg.get("model") or "").strip() or None),
        "omit_temperature": bool(role_cfg.get("omit_temperature", False)),
        "extra_body": role_cfg.get("extra_body") if isinstance(role_cfg.get("extra_body"), dict) else None,
        "api_base": str(role_cfg.get("api_base") or "").strip() or None,
        "api_key_env": str(role_cfg.get("api_key_env") or "").strip() or None,
    }
    if env_temp:
        resolved["temperature"] = float(env_temp)
    elif role_cfg.get("temperature") is not None:
        resolved["temperature"] = float(role_cfg["temperature"])
    return resolved


def get_llm(
    agent_type: str = "text",
    temperature: Optional[float] = None,
    role: Optional[str] = None,
):
    """
    Factory function to instantiate the configured LLM for an agent role.

    Supports `'gemini'`, `'openrouter'`, `'dashscope'` (alias `'qwen'`),
    `'minimax'`, `'openai_compatible'`, and `'vllm'` (default in test mode),
    with optional per-role overrides via `agents.<role>` or `<ROLE>_LLM_*` env vars.
    """
    role_settings = _resolve_role_settings(role)
    raw_provider = (
        role_settings.get("provider")
        or config.get_val("llm_provider", "LLM_PROVIDER")
        or "vllm"
    )
    provider = _PROVIDER_ALIASES.get(str(raw_provider).strip().lower(), str(raw_provider).strip().lower())

    if "temperature" in role_settings:
        temperature = role_settings["temperature"]
    elif temperature is None:
        default_temp = config.get_val("planner.temperature")
        temperature = float(default_temp) if default_temp is not None else 0.0

    if provider == "gemini":
        api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "Missing required API key environment variable 'GOOGLE_API_KEY' for LLM provider 'gemini'."
            )
        model = role_settings.get("model") or config.get_val("gemini_model", "GEMINI_MODEL")
        kwargs: dict[str, Any] = {
            "model": model,
            "google_api_key": api_key,
        }
        if not role_settings.get("omit_temperature") and temperature is not None:
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)

    if provider not in OPENAI_COMPAT_PROVIDERS:
        supported = ", ".join(["gemini", *OPENAI_COMPAT_PROVIDERS.keys()])
        raise ValueError(f"Unsupported llm_provider '{provider}'. Supported providers: {supported}.")

    spec = OPENAI_COMPAT_PROVIDERS[provider]
    base_url = (
        role_settings.get("api_base")
        or config.get_val(spec["base_url_key"], spec["base_url_env"])
        or spec["default_base_url"]
    )

    api_key_env = role_settings.get("api_key_env") or spec["api_key_env"]
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key and spec.get("api_key_key"):
        api_key = str(config.get_val(spec["api_key_key"]) or "").strip()

    if spec.get("require_api_key") and not api_key:
        raise ValueError(
            f"Missing required API key environment variable '{api_key_env}' for LLM provider '{provider}'."
        )
    if not api_key:
        api_key = "EMPTY"

    model = role_settings.get("model")
    if not model:
        if agent_type == "multimodal" and spec.get("multimodal_model_key"):
            model = config.get_val(spec["multimodal_model_key"], spec["multimodal_model_env"])
        else:
            model = config.get_val(spec["model_key"], spec["model_env"])

    if not model:
        raise ValueError(f"No model configured for LLM provider '{provider}' (role={role or 'default'}).")

    client_kwargs: dict[str, Any] = {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
    }
    if not role_settings.get("omit_temperature") and temperature is not None:
        client_kwargs["temperature"] = temperature
    if spec.get("default_headers"):
        client_kwargs["default_headers"] = spec["default_headers"]
    if role_settings.get("extra_body"):
        client_kwargs["extra_body"] = role_settings["extra_body"]

    return ChatOpenAI(**client_kwargs)


def get_embeddings():
    """Return the embedding model, strictly decoupled from chat `llm_provider`."""
    embedding_provider = str(
        config.get_val("embedding_provider", "EMBEDDING_PROVIDER") or "vllm"
    ).strip().lower()
    model_name = config.get_val("embedding_model", "EMBEDDING_MODEL")

    if embedding_provider != "gemini" and not config.is_testing:
        chroma_sqlite = os.path.join(config.PROJECT_ROOT, "chroma_data", "chroma.sqlite3")
        if os.path.exists(chroma_sqlite):
            logger.warning(
                "embedding_provider is '%s' (%s), but an existing chroma_data store was found. "
                "The pre-built knowledge base requires embedding_provider='gemini' "
                "(models/gemini-embedding-001) unless re-ingested with --force.",
                embedding_provider,
                model_name,
            )

    if embedding_provider == "gemini":
        api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "Missing required API key environment variable 'GOOGLE_API_KEY' for embedding provider 'gemini'."
            )
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=api_key,
        )
    elif embedding_provider == "local":
        import torch
        from langchain_huggingface import HuggingFaceEmbeddings

        # Determine optimal device and precision options
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_kwargs = {"device": device, "trust_remote_code": True}

        if device == "cuda":
            # Force half-precision (bfloat16 or float16) to conserve GPU memory
            if torch.cuda.is_bf16_supported():
                model_kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
            else:
                model_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

        # Keep batch_size low to prevent CUDA OutOfMemory on large texts/books
        encode_kwargs = {"batch_size": 4}

        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )
    elif embedding_provider == "vllm":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            base_url=config.get_val("vllm_api_base", "VLLM_API_BASE"),
            api_key=config.get_val("vllm_api_key", "VLLM_API_KEY"),
            model=model_name,
        )
    else:
        raise ValueError(
            f"Unsupported embedding_provider '{embedding_provider}'. "
            "Supported providers: gemini, local, vllm."
        )
