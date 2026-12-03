"""ProsodyAI integration for LangChain."""

from langchain_prosodyai.client import AsyncProsodyClient, ProsodyClient
from langchain_prosodyai.tool import (
    ProsodyAnalyzeAudioTool,
    ProsodyIpaTool,
    ProsodyListSpeakersTool,
    ProsodyRecallMemoryTool,
    ProsodySpeakerTranscriptTool,
    ProsodyTool,
)

__version__ = "0.4.0"

__all__ = [
    "AsyncProsodyClient",
    "ProsodyAnalyzeAudioTool",
    "ProsodyClient",
    "ProsodyIpaTool",
    "ProsodyListSpeakersTool",
    "ProsodyRecallMemoryTool",
    "ProsodySpeakerTranscriptTool",
    "ProsodyTool",
    "__version__",
]
