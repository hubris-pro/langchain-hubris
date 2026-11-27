"""Unit tests for ChatHubris."""

from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_hubris import ChatHubris


class TestChatHubrisUnit(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[ChatHubris]:
        return ChatHubris

    @property
    def chat_model_params(self) -> dict:
        return {"model": "anthropic/claude-sonnet-5", "api_key": "test-api-key"}

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        return (
            {"HUBRIS_API_KEY": "api_key"},
            {"model": "anthropic/claude-sonnet-5"},
            {
                "api_key": "api_key",
                "api_base": "https://api.hubris.pro/v1",
            },
        )
