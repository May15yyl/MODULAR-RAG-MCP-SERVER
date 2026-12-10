"""按配置创建向量模型实例，并管理可扩展的后端注册表。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.providers.embedding.base_embedding import BaseEmbedding

if TYPE_CHECKING:
    from src.settings import Settings


class EmbeddingFactory:
    """按配置创建向量模型实例，并管理可扩展的后端注册表。"""

    # 已注册的后端实现。
    _PROVIDERS: dict[str, type[BaseEmbedding]] = {}

    @classmethod
    def register_provider(cls, name: str, provider_class: type[BaseEmbedding]) -> None:
        """接收后端名称 name 和实现类 provider_class，校验继承关系后写入注册表；类型不符抛出 ValueError。"""
        if not issubclass(provider_class, BaseEmbedding):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseEmbedding"
            )
        cls._PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseEmbedding:
        """根据 settings 选择已注册的后端，并传入 override_kwargs 创建实例。
        返回后端对象；未知后端或缺少配置时抛出异常。"""
        # 从配置读取后端名称。
        try:
            provider_name = settings.embedding.provider.lower()
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.embedding.provider. "
                "Please ensure 'embedding.provider' is specified in settings.yaml"
            ) from e

        # 在注册表查找对应实现类。
        provider_class = cls._PROVIDERS.get(provider_name)

        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS.keys())) if cls._PROVIDERS else "none"
            raise ValueError(
                f"Unsupported Embedding provider: '{provider_name}'. "
                f"Available providers: {available}"
            )

        # 创建后端实例。
        # 实现类须接收 settings 和可选关键字参数。
        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate Embedding provider '{provider_name}': {e}"
            ) from e

    @classmethod
    def list_providers(cls) -> list[str]:
        """返回已注册后端名称的排序列表，不创建实例。"""
        return sorted(cls._PROVIDERS.keys())


# 模块导入时自动注册后端。
def _register_builtin_providers() -> None:
    """向工厂注册内置向量模型后端，供 create 按配置选择。"""
    from src.providers.embedding.dashscope_embedding import DashScopeEmbedding
    EmbeddingFactory.register_provider("dashscope", DashScopeEmbedding)

    try:
        from src.providers.embedding.openai_embedding import OpenAIEmbedding
        EmbeddingFactory.register_provider("openai", OpenAIEmbedding)
    except ImportError:
        pass  # OpenAI 后端不可用。

    try:
        from src.providers.embedding.azure_embedding import AzureEmbedding
        EmbeddingFactory.register_provider("azure", AzureEmbedding)
    except ImportError:
        pass  # Azure 后端不可用。

    try:
        from src.providers.embedding.ollama_embedding import OllamaEmbedding
        EmbeddingFactory.register_provider("ollama", OllamaEmbedding)
    except ImportError:
        pass  # Ollama 后端不可用。


# 模块导入时注册后端。
_register_builtin_providers()
