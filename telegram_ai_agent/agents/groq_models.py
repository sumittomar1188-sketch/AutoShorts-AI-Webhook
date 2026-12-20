"""Narrow model-specific ChatGroq compatibility adjustments backed by provider docs."""

from langchain_groq import ChatGroq


GPT_OSS_MODELS = frozenset({"openai/gpt-oss-20b", "openai/gpt-oss-120b"})


def is_gpt_oss_model(model_name: str) -> bool:
    return model_name in GPT_OSS_MODELS


class GPTOSSGroqChatModel(ChatGroq):
    """Omit ChatGroq's default reasoning_format field for GPT-OSS models.

    Groq documents reasoning_format as unsupported for GPT-OSS. ChatGroq 1.2.1
    includes reasoning_format=None in its JSON request, so omit the key entirely.
    """

    @property
    def _default_params(self) -> dict[str, object]:
        params = super()._default_params
        params.pop("reasoning_format", None)
        return params
