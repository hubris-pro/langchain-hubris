# langchain-hubris

This package contains the LangChain integration with [Hubris](https://hubris.pro) — a ruble-billed, OpenAI-compatible LLM gateway giving access to 400+ models (OpenAI, Anthropic, Google, and more) behind a single API key.

## Installation

```bash
pip install -U langchain-hubris
```

And set your `HUBRIS_API_KEY` environment variable — create one at [hubris.pro/keys](https://hubris.pro/keys).

## Chat Models

`ChatHubris` exposes the full model catalog at [hubris.pro/models](https://hubris.pro/models):

```python
from langchain_hubris import ChatHubris

llm = ChatHubris(model="anthropic/claude-sonnet-5")
llm.invoke("Write a haiku about the sea.")
```

Model IDs always use the full `vendor/model` form shown in the catalog — there's no alias resolution, an unprefixed name 404s.

`ChatHubris` extends [`BaseChatOpenAI`](https://reference.langchain.com/python/integrations/langchain_openai/), so streaming, tool calling, and structured output all work out of the box.

## Documentation

Full docs: [hubris.pro/docs/integrations/langchain](https://hubris.pro/docs/integrations/langchain)
