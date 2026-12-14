import os
import pytest
from unittest.mock import patch
from src.agents.llm_factory import get_llm, get_embeddings
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

def test_get_llm_vllm_default(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    llm = get_llm()
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "mistralai/Mixtral-8x7B-Instruct-v0.1"

def test_get_llm_vllm_multimodal(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    llm = get_llm(agent_type="multimodal")
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "llava-hf/llava-1.5-7b-hf"

def test_get_llm_gemini(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake_key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-1.5-pro")
    llm = get_llm()
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model == "gemini-1.5-pro"

def test_get_embeddings_vllm_default(monkeypatch):
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    embeddings = get_embeddings()
    assert isinstance(embeddings, OpenAIEmbeddings)

def test_get_embeddings_local(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    with patch("langchain_huggingface.HuggingFaceEmbeddings.__init__", return_value=None):
        embeddings = get_embeddings()
        assert isinstance(embeddings, HuggingFaceEmbeddings)

def test_get_embeddings_gemini(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake_key")
    monkeypatch.setenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
    embeddings = get_embeddings()
    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)


def test_get_embeddings_unsupported_provider_raises(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bogus_provider")
    with pytest.raises(ValueError, match="Unsupported embedding_provider"):
        get_embeddings()


def test_get_embeddings_gemini_missing_key_raises(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        get_embeddings()


def test_get_llm_planner_uses_config_temperature_when_none(monkeypatch):
    from src import config

    monkeypatch.setenv("LLM_PROVIDER", "vllm")
    monkeypatch.setitem(config.config["planner"], "temperature", 0.0)
    llm = get_llm(role="planner", temperature=None)
    assert llm.temperature == 0.0


def test_get_llm_openrouter_qwen4_and_minimax(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or_key_123")
    monkeypatch.setenv("OPENROUTER_MODEL", "qwen/qwen4-max")

    llm_qwen = get_llm()
    assert isinstance(llm_qwen, ChatOpenAI)
    assert llm_qwen.model_name == "qwen/qwen4-max"

    monkeypatch.setenv("OPENROUTER_MODEL", "minimax/minimax-m4")
    llm_mm = get_llm(agent_type="multimodal")
    assert isinstance(llm_mm, ChatOpenAI)
    assert llm_mm.model_name == "minimax/minimax-m4"


def test_get_llm_dashscope_alias_and_minimax_direct(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "qwen")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "ds_key_123")
    llm_ds = get_llm()
    assert isinstance(llm_ds, ChatOpenAI)
    assert llm_ds.model_name == "qwen4-max"

    monkeypatch.setenv("LLM_PROVIDER", "minimax")
    monkeypatch.setenv("MINIMAX_API_KEY", "mm_key_123")
    llm_mm = get_llm()
    assert isinstance(llm_mm, ChatOpenAI)
    assert llm_mm.model_name == "MiniMax-M4"


def test_get_llm_per_role_overrides_env_and_config(monkeypatch):
    from src import config

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "gem_key")
    monkeypatch.setenv("CRITIC_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("CRITIC_LLM_MODEL", "qwen/qwen4-max")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or_key")

    planner_llm = get_llm(role="planner")
    critic_llm = get_llm(agent_type="multimodal", role="critic")
    assert isinstance(planner_llm, ChatGoogleGenerativeAI)
    assert isinstance(critic_llm, ChatOpenAI)
    assert critic_llm.model_name == "qwen/qwen4-max"

    # Config-driven role override with extra_body and omit_temperature
    monkeypatch.delenv("CRITIC_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("CRITIC_LLM_MODEL", raising=False)
    monkeypatch.setitem(
        config.config,
        "agents",
        {
            "executor": {
                "provider": "openrouter",
                "model": "minimax/minimax-m4",
                "omit_temperature": True,
                "extra_body": {"reasoning": {"effort": "high"}},
            }
        },
    )
    exec_llm = get_llm(role="executor", temperature=0.2)
    assert isinstance(exec_llm, ChatOpenAI)
    assert exec_llm.model_name == "minimax/minimax-m4"
    assert exec_llm.extra_body == {"reasoning": {"effort": "high"}}


def test_get_llm_missing_cloud_api_key_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_llm()


def test_importing_llm_factory_does_not_eagerly_import_torch():
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import src.agents.llm_factory; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"torch imported eagerly: {proc.stderr}"
