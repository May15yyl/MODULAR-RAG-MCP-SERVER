"""按配置创建文本或视觉模型实例，分别管理两类后端注册表。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.providers.llm.base_llm import BaseLLM
from src.providers.llm.base_vision_llm import BaseVisionLLM

if TYPE_CHECKING:
    from src.settings import Settings


# 模块加载时导入并注册视觉模型后端。
def _register_vision_providers() -> None:
    """导入并向 LLMFactory 注册可用的视觉模型后端。"""
    try:
        from src.providers.llm.azure_vision_llm import AzureVisionLLM
        from src.providers.llm.llm_factory import LLMFactory
        LLMFactory.register_vision_provider("azure", AzureVisionLLM)
    except ImportError:
        # 后端尚未实现，跳过注册。
        pass

    try:
        from src.providers.llm.openai_vision_llm import OpenAIVisionLLM
        from src.providers.llm.llm_factory import LLMFactory
        LLMFactory.register_vision_provider("openai", OpenAIVisionLLM)
    except ImportError:
        pass


class LLMFactory:
    """按配置创建文本或视觉模型实例，分别管理两类后端注册表。"""

    # 纯文本模型后端注册表。
    _PROVIDERS: dict[str, type[BaseLLM]] = {}

    # 视觉模型后端注册表。
    _VISION_PROVIDERS: dict[str, type[BaseVisionLLM]] = {}

    @classmethod
    def register_provider(cls, name: str, provider_class: type[BaseLLM]) -> None:
        """接收后端名称 name 和实现类 provider_class，校验继承关系后写入注册表；类型不符抛出 ValueError。"""
        if not issubclass(provider_class, BaseLLM):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseLLM"
            )
        cls._PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseLLM:
        """根据 settings 选择已注册的后端，并传入 override_kwargs 创建实例。
        返回后端对象；未知后端或缺少配置时抛出异常。"""
        # 从配置读取后端名称。
        try:
            provider_name = settings.llm.provider.lower()
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.llm.provider. "
                "Please ensure 'llm.provider' is specified in settings.yaml"
            ) from e

        # 在注册表查找对应实现类。
        provider_class = cls._PROVIDERS.get(provider_name)

        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS.keys())) if cls._PROVIDERS else "none"
            raise ValueError(
                f"Unsupported LLM provider: '{provider_name}'. "
                f"Available providers: {available}. "
                f"Provider implementations will be added in tasks B7.1-B7.2."
            )

        # 创建后端实例。
        # 实现类须接收 settings 和可选关键字参数。
        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate LLM provider '{provider_name}': {e}"
            ) from e

    @classmethod
    def list_providers(cls) -> list[str]:
        """返回已注册后端名称的排序列表，不创建实例。"""
        return sorted(cls._PROVIDERS.keys())

    @classmethod
    def register_vision_provider(
        cls,
        name: str,
        provider_class: type[BaseVisionLLM]
    ) -> None:
        """接收名称和 BaseVisionLLM 子类，将视觉模型实现写入注册表；类型不符抛出 ValueError。"""
        if not issubclass(provider_class, BaseVisionLLM):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseVisionLLM"
            )
        cls._VISION_PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create_vision_llm(
        cls,
        settings: Settings,
        **override_kwargs: Any
    ) -> BaseVisionLLM:
        """根据视觉模型配置和覆盖参数查找注册类，返回 BaseVisionLLM 实例；未知后端时抛出 ValueError。"""
        # 从配置读取后端名称。
        # 视觉模型配置可能位于 settings.vision_llm 或 settings.llm。
        try:
            # 优先读取 vision_llm 配置。
            if hasattr(settings, 'vision_llm') and hasattr(settings.vision_llm, 'provider'):
                provider_name = settings.vision_llm.provider.lower()
            # 回退到 llm.provider，部分后端同时支持文本和视觉。
            elif hasattr(settings, 'llm') and hasattr(settings.llm, 'provider'):
                provider_name = settings.llm.provider.lower()
            else:
                raise AttributeError("No vision_llm or llm provider configuration found")
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.vision_llm.provider or settings.llm.provider. "
                "Please ensure 'vision_llm.provider' or 'llm.provider' is specified in settings.yaml"
            ) from e

        # 从视觉模型注册表查找实现类。
        provider_class = cls._VISION_PROVIDERS.get(provider_name)

        if provider_class is None:
            available = ", ".join(sorted(cls._VISION_PROVIDERS.keys())) if cls._VISION_PROVIDERS else "none"
            raise ValueError(
                f"Unsupported Vision LLM provider: '{provider_name}'. "
                f"Available Vision LLM providers: {available}. "
                f"Vision LLM implementations will be added in tasks B9+."
            )

        # 创建后端实例。
        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate Vision LLM provider '{provider_name}': {e}"
            ) from e

    @classmethod
    def list_vision_providers(cls) -> list[str]:
        """返回已注册视觉模型后端名称的排序列表。"""
        return sorted(cls._VISION_PROVIDERS.keys())


# 模块加载时注册视觉模型后端。
_register_vision_providers()
