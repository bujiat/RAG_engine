"""
LLM调用封装模块，支持多种LLM提供商。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional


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
    """DeepSeek API提供商（兼容 OpenAI API 格式）"""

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
        try:
            import openai
            # DeepSeek 使用 OpenAI 兼容的 API，但需要设置 base_url
            self.client = openai.OpenAI(
                api_key=api_key,
                base_url="https://api.deepseek.com/v1",
            )
        except ImportError:
            raise ImportError(
                "openai package not installed. "
                "Install it with: pip install openai"
            )
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """调用DeepSeek API生成回答"""
        model = kwargs.get("model", self.model)
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "你是一个专业的AI助手，能够基于提供的上下文信息回答问题。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            
            # 获取响应内容
            if not response.choices or len(response.choices) == 0:
                raise RuntimeError("DeepSeek API returned no choices")
            
            message = response.choices[0].message
            content = message.content if message.content else ""
            
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=model,
                usage=usage,
            )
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

