from importlib import metadata

from langchain_hubris.chat_models import ChatHubris

try:
    __version__ = metadata.version(__package__)
except metadata.PackageNotFoundError:
    # Package is not installed
    __version__ = ""
del metadata

__all__ = [
    "ChatHubris",
    "__version__",
]
