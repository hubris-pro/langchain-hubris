"""Hubris chat models."""

from __future__ import annotations

from typing import Any

import openai
from langchain_core.language_models import LangSmithParams
from langchain_core.utils import from_env, secret_from_env
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self

DEFAULT_API_BASE = "https://api.hubris.pro/v1"


class ChatHubris(BaseChatOpenAI):
    """Hubris chat model integration.

    `Hubris <https://hubris.pro>`__ is a ruble-billed, OpenAI-compatible LLM
    gateway giving access to 400+ models (OpenAI, Anthropic, Google, and more)
    behind a single API key.

    Setup:
        Install ``langchain-hubris`` and set the ``HUBRIS_API_KEY`` environment
        variable.

        .. code-block:: bash

            pip install -U langchain-hubris
            export HUBRIS_API_KEY="sk-gw-..."

    Key init args — completion params:
        model: str
            Name of the Hubris model to use, e.g.
            ``"anthropic/claude-sonnet-5"`` — always the full ``vendor/model``
            form shown in the catalog at https://hubris.pro/models (there's no
            alias resolution; an unprefixed name 404s).
        temperature: float
            Sampling temperature.
        max_tokens: Optional[int]
            Max number of tokens to generate.

    Key init args — client params:
        api_key: Optional[SecretStr]
            Hubris API key. If not passed in, it's read from the
            ``HUBRIS_API_KEY`` environment variable.
        api_base: str
            Base URL for API requests. Defaults to Hubris's API endpoint.

    Instantiate:
        .. code-block:: python

            from langchain_hubris import ChatHubris

            llm = ChatHubris(
                model="anthropic/claude-sonnet-5",
                temperature=0,
            )

    Invoke:
        .. code-block:: python

            llm.invoke("Write a haiku about the sea.")

    See the `Hubris integration docs <https://hubris.pro/docs/integrations/langchain>`__
    for streaming, tool calling, and structured output examples — all of it
    comes for free from :class:`~langchain_openai.chat_models.base.BaseChatOpenAI`.
    """

    model_name: str = Field(alias="model")
    """The name of the model."""
    api_key: SecretStr | None = Field(
        default_factory=secret_from_env("HUBRIS_API_KEY", default=None),
    )
    """Hubris API key."""
    api_base: str = Field(
        alias="base_url",
        default_factory=from_env("HUBRIS_API_BASE", default=DEFAULT_API_BASE),
    )
    """Hubris API base URL."""

    model_config = ConfigDict(populate_by_name=True)

    @property
    def _llm_type(self) -> str:
        return "chat-hubris"

    @property
    def lc_secrets(self) -> dict[str, str]:
        return {"api_key": "HUBRIS_API_KEY"}

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        ls_params = super()._get_ls_params(stop=stop, **kwargs)
        ls_params["ls_provider"] = "hubris"
        return ls_params

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        if self.api_base == DEFAULT_API_BASE and not (
            self.api_key and self.api_key.get_secret_value()
        ):
            msg = "If using the default api base, HUBRIS_API_KEY must be set."
            raise ValueError(msg)

        client_params: dict[str, Any] = {
            k: v
            for k, v in {
                "api_key": self.api_key.get_secret_value() if self.api_key else None,
                "base_url": self.api_base,
                "timeout": self.request_timeout,
                "max_retries": self.max_retries,
                "default_headers": self.default_headers,
                "default_query": self.default_query,
            }.items()
            if v is not None
        }

        if not (self.client or None):
            sync_specific: dict[str, Any] = {"http_client": self.http_client}
            self.root_client = openai.OpenAI(**client_params, **sync_specific)
            self.client = self.root_client.chat.completions
        if not (self.async_client or None):
            async_specific: dict[str, Any] = {"http_client": self.http_async_client}
            self.root_async_client = openai.AsyncOpenAI(
                **client_params, **async_specific
            )
            self.async_client = self.root_async_client.chat.completions
        return self
