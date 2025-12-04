"""
LLM调用封装模块，支持多种LLM提供商。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests


@dataclass
class LLMResponse:
    """LLM响应"""
    content: str
    model: str
    usage: Optional[Dict[str, Any]] = None  # tokens等使用信息


class BaseLLMProvider(ABC):
    """LLM提供商基类"""

    @abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """生成回答"""
        pass


class MockLLMProvider(BaseLLMProvider):
    """
    模拟LLM提供商（用于测试或当没有配置真实LLM时）。
    """

    def __init__(self, model: str = "mock-llm") -> None:
        self.model = model

    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """返回模拟回答"""
        return LLMResponse(
            content=(
                "这是一个模拟的LLM回答。\n\n"
                "要使用真实的LLM，请配置 DeepSeek API Key。\n\n"
                f"提示词长度: {len(prompt)} 字符"
            ),
            model=self.model,
        )


class DeepSeekProvider(BaseLLMProvider):
    """DeepSeek API提供商（直接使用 HTTP 请求，不依赖 openai 库）"""

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-chat",
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> None:
        """
        初始化DeepSeek提供商。
        
        Args:
            api_key: DeepSeek API Key
            model: 模型名称（如 deepseek-chat, deepseek-coder）
            temperature: 温度参数
            max_tokens: 最大token数
        """
        self.api_key = api_key
        self.api_url = "https://api.deepseek.com/v1/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """调用DeepSeek API生成回答"""
        model = kwargs.get("model", self.model)
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "你是一个专业的AI助手，能够基于提供的上下文信息回答问题。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
            
            data = response.json()
            
            # 解析响应
            if "choices" not in data or not data["choices"]:
                raise RuntimeError("DeepSeek API returned no choices")
            
            choice = data["choices"][0]
            message = choice.get("message", {})
            content = message.get("content", "")
            
            # 解析使用统计
            usage = None
            if "usage" in data:
                usage_data = data["usage"]
                usage = {
                    "prompt_tokens": usage_data.get("prompt_tokens", 0),
                    "completion_tokens": usage_data.get("completion_tokens", 0),
                    "total_tokens": usage_data.get("total_tokens", 0),
                }
            
            return LLMResponse(
                content=content,
                model=model,
                usage=usage,
            )
        except requests.exceptions.RequestException as e:
            error_msg = str(e)
            if hasattr(e, "response") and e.response is not None:
                try:
                    error_data = e.response.json()
                    if "error" in error_data and "message" in error_data["error"]:
                        error_msg = error_data["error"]["message"]
                    elif e.response.text:
                        error_msg = e.response.text
                except Exception:
                    if e.response.text:
                        error_msg = e.response.text
            raise RuntimeError(f"DeepSeek API error: {error_msg}") from e
        except Exception as e:
            raise RuntimeError(f"DeepSeek API error: {str(e)}") from e


def build_llm_provider(
    provider_type: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    **kwargs: Any,
) -> BaseLLMProvider:
    """
    构建LLM提供商实例。
    
    Args:
        provider_type: 提供商类型（"deepseek", "mock"）
        api_key: API密钥
        model: 模型名称
        **kwargs: 其他参数
    
    Returns:
        LLM提供商实例
    """
    if provider_type == "deepseek":
        if not api_key:
            raise ValueError("DeepSeek API Key is required")
        return DeepSeekProvider(
            api_key=api_key,
            model=model or "deepseek-chat",
            **kwargs,
        )
    elif provider_type == "mock":
        return MockLLMProvider(model=model or "mock-llm")
    else:
        raise ValueError(f"Unsupported LLM provider: {provider_type}. Supported: deepseek, mock")

