"""LangChain tools for ProsodyAI recorded analysis, phonetics, speakers, and memory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, SecretStr

from langchain_prosodyai.client import AsyncProsodyClient, ProsodyClient

_SUPPORTED_AUDIO_EXTENSIONS = {".flac", ".m4a", ".mp3", ".ogg", ".wav"}
_DEFAULT_MAX_AUDIO_BYTES = 50 * 1024 * 1024


def _resolve_sandboxed_audio(
    allowed_audio_root: Path,
    audio_path: str,
    max_audio_bytes: int,
) -> Path:
    try:
        root = allowed_audio_root.expanduser().resolve(strict=True)
    except OSError:
        raise ToolException(
            "The configured audio root does not resolve to an existing directory; "
            "fix allowed_audio_root where the tool is constructed."
        ) from None

    candidate = Path(audio_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate

    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        raise ToolException(
            f"No file exists at {audio_path!r} inside the audio root; pass the "
            "relative path of an existing audio file."
        ) from None

    if not resolved.is_relative_to(root):
        raise ToolException(
            f"The requested path {audio_path!r} resolves outside the allowed audio "
            "root; pass a path inside the audio root."
        )
    if not resolved.is_file():
        raise ToolException(
            f"The requested path {audio_path!r} does not point to a regular file; "
            "pass the path of an audio file."
        )
    if resolved.suffix.lower() not in _SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(_SUPPORTED_AUDIO_EXTENSIONS))
        raise ToolException(
            f"Unsupported audio type {resolved.suffix.lower()!r}. "
            f"Supported extensions: {supported}."
        )

    try:
        size = resolved.stat().st_size
    except OSError:
        raise ToolException(
            f"The audio file at {audio_path!r} could not be inspected; check "
            "filesystem permissions on the audio root."
        ) from None
    if size > max_audio_bytes:
        raise ToolException(
            f"The audio file is {size} bytes, which exceeds the configured size "
            f"limit of {max_audio_bytes} bytes; trim the recording or raise "
            "max_audio_bytes."
        )
    return resolved


class ProsodyAnalyzeAudioInput(BaseModel):
    """Input for a ProsodyAI analysis within the configured audio root."""

    audio_path: str = Field(
        description="Audio path relative to the tool's configured allowed_audio_root"
    )
    language: str = Field(default="en", description="BCP-47 language code, such as en or es")


class ProsodyAnalyzeAudioTool(BaseTool):
    """Return ProsodyAI's structured analysis for an application-owned audio file."""

    name: str = "prosody_analyze_audio"
    description: str = (
        "Analyze an audio file inside the configured audio root. Returns the complete "
        "structured ProsodyAI response: transcript, recording-local speakers and turns, "
        "ordered acoustic measurements, and same-speaker deltas. Input is a relative path."
    )
    args_schema: type[BaseModel] = ProsodyAnalyzeAudioInput

    api_key: SecretStr = Field(repr=False, exclude=True)
    allowed_audio_root: Path
    base_url: str = "https://api.prosodyai.app"
    session_id: str | None = None
    max_audio_bytes: int = Field(default=_DEFAULT_MAX_AUDIO_BYTES, gt=0)

    def _resolve_audio_path(self, audio_path: str) -> Path:
        return _resolve_sandboxed_audio(self.allowed_audio_root, audio_path, self.max_audio_bytes)

    def _run(
        self,
        audio_path: str,
        language: str = "en",
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        """Analyze a validated audio file and preserve the complete API response."""
        del run_manager
        resolved = self._resolve_audio_path(audio_path)
        client: ProsodyClient | None = None

        try:
            client = ProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            )
            return client.analyze(
                audio=resolved,
                language=language,
                session_id=self.session_id,
                diarize=True,
            )
        except ToolException:
            raise
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise ToolException(
                f"ProsodyAI rejected the analysis request with HTTP {status}; check "
                "the API key and the audio file, then retry."
            ) from None
        except Exception:
            # Deliberately opaque: transport errors can carry URLs and tokens,
            # so none of the underlying detail reaches the calling agent.
            raise ToolException(
                "ProsodyAI could not analyze the requested audio file; verify the "
                "configured base_url is reachable and retry."
            ) from None
        finally:
            if client is not None:
                client.close()

    async def _arun(
        self,
        audio_path: str,
        language: str = "en",
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        """Async variant of audio analysis."""
        del run_manager
        resolved = self._resolve_audio_path(audio_path)
        client: AsyncProsodyClient | None = None
        try:
            client = AsyncProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            )
            return await client.analyze(
                audio=resolved,
                language=language,
                session_id=self.session_id,
                diarize=True,
            )
        except ToolException:
            raise
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise ToolException(
                f"ProsodyAI rejected the analysis request with HTTP {status}; check "
                "the API key and the audio file, then retry."
            ) from None
        except Exception:
            raise ToolException(
                "ProsodyAI could not analyze the requested audio file; verify the "
                "configured base_url is reachable and retry."
            ) from None
        finally:
            if client is not None:
                await client.aclose()


class ProsodyIpaInput(BaseModel):
    """Input for acoustic IPA transcription within the configured audio root."""

    audio_path: str = Field(
        description="Audio path relative to the tool's configured allowed_audio_root"
    )


class ProsodyIpaTool(BaseTool):
    """Acoustic IPA transcription read directly off the waveform."""

    name: str = "prosody_ipa"
    description: str = (
        "Transcribe an audio file inside the configured audio root into timed IPA "
        "phoneme segments directly from the acoustic stream."
    )
    args_schema: type[BaseModel] = ProsodyIpaInput

    api_key: SecretStr = Field(repr=False, exclude=True)
    allowed_audio_root: Path
    base_url: str = "https://api.prosodyai.app"
    max_audio_bytes: int = Field(default=_DEFAULT_MAX_AUDIO_BYTES, gt=0)

    def _run(
        self,
        audio_path: str,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        del run_manager
        resolved = _resolve_sandboxed_audio(
            self.allowed_audio_root, audio_path, self.max_audio_bytes
        )
        try:
            with ProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            ) as client:
                return client.ipa(resolved)
        except httpx.HTTPStatusError as exc:
            raise ToolException(
                f"ProsodyAI rejected the IPA request with HTTP {exc.response.status_code}."
            ) from None
        except Exception:
            raise ToolException(
                "ProsodyAI could not transcribe IPA for the requested audio file."
            ) from None

    async def _arun(
        self,
        audio_path: str,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        del run_manager
        resolved = _resolve_sandboxed_audio(
            self.allowed_audio_root, audio_path, self.max_audio_bytes
        )
        try:
            async with AsyncProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            ) as client:
                return await client.ipa(resolved)
        except httpx.HTTPStatusError as exc:
            raise ToolException(
                f"ProsodyAI rejected the IPA request with HTTP {exc.response.status_code}."
            ) from None
        except Exception:
            raise ToolException(
                "ProsodyAI could not transcribe IPA for the requested audio file."
            ) from None


class ProsodyRecallMemoryInput(BaseModel):
    """Input for recalling a saved person's significant moments."""

    person_id: str = Field(description="Durable person_id for an enrolled speaker")
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum moments to recall (1-50)")


class ProsodyRecallMemoryTool(BaseTool):
    """Recall a saved person's top-K significant moments from ProsodyAI memory."""

    name: str = "prosody_recall_memory"
    description: str = (
        "Recall a saved person's most significant stored moments by durable person_id, "
        "including timestamps, measured state deltas, and distilled preamble."
    )
    args_schema: type[BaseModel] = ProsodyRecallMemoryInput

    api_key: SecretStr = Field(repr=False, exclude=True)
    base_url: str = "https://api.prosodyai.app"

    def _run(
        self,
        person_id: str,
        top_k: int = 5,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        del run_manager
        try:
            with ProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            ) as client:
                return client.recall_memory(person_id, top_k=top_k)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise ToolException(
                f"ProsodyAI rejected the memory recall request with HTTP {status}."
            ) from None
        except Exception:
            raise ToolException("ProsodyAI could not recall memory for that person.") from None

    async def _arun(
        self,
        person_id: str,
        top_k: int = 5,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        del run_manager
        try:
            async with AsyncProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            ) as client:
                return await client.recall_memory(person_id, top_k=top_k)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise ToolException(
                f"ProsodyAI rejected the memory recall request with HTTP {status}."
            ) from None
        except Exception:
            raise ToolException("ProsodyAI could not recall memory for that person.") from None


class ProsodyListSpeakersInput(BaseModel):
    """Input for listing enrolled people in the organization."""

    limit: int = Field(default=100, ge=1, le=1000, description="Maximum speakers to return")


class ProsodyListSpeakersTool(BaseTool):
    """List durable enrolled speakers in this organization's voice namespace."""

    name: str = "prosody_list_speakers"
    description: str = (
        "List resolved people enrolled in this organization's ProsodyAI speaker "
        "directory, returning each person's durable person_id and display_name."
    )
    args_schema: type[BaseModel] = ProsodyListSpeakersInput

    api_key: SecretStr = Field(repr=False, exclude=True)
    base_url: str = "https://api.prosodyai.app"

    def _run(
        self,
        limit: int = 100,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        del run_manager
        try:
            with ProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            ) as client:
                return client.list_speakers(limit=limit)
        except httpx.HTTPStatusError as exc:
            raise ToolException(
                f"ProsodyAI rejected the speaker list request with HTTP {exc.response.status_code}."
            ) from None
        except Exception:
            raise ToolException("ProsodyAI could not list speakers.") from None

    async def _arun(
        self,
        limit: int = 100,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        del run_manager
        try:
            async with AsyncProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            ) as client:
                return await client.list_speakers(limit=limit)
        except httpx.HTTPStatusError as exc:
            raise ToolException(
                f"ProsodyAI rejected the speaker list request with HTTP {exc.response.status_code}."
            ) from None
        except Exception:
            raise ToolException("ProsodyAI could not list speakers.") from None


class ProsodySpeakerTranscriptInput(BaseModel):
    """Input for reading turns attributed to one enrolled speaker across sessions."""

    person_id: str = Field(description="Durable person_id for an enrolled speaker")
    max_turns: int = Field(default=200, ge=1, le=1000, description="Maximum turns to return")


class ProsodySpeakerTranscriptTool(BaseTool):
    """Retrieve stored transcript turns attributed to one enrolled person."""

    name: str = "prosody_speaker_transcript"
    description: str = (
        "Retrieve transcript turns attributed to one enrolled person (by durable "
        "person_id) across stored ProsodyAI sessions."
    )
    args_schema: type[BaseModel] = ProsodySpeakerTranscriptInput

    api_key: SecretStr = Field(repr=False, exclude=True)
    base_url: str = "https://api.prosodyai.app"

    def _run(
        self,
        person_id: str,
        max_turns: int = 200,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        del run_manager
        try:
            with ProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            ) as client:
                return client.speaker_transcript(person_id, max_turns=max_turns)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise ToolException(
                f"ProsodyAI rejected the speaker transcript request with HTTP {status}."
            ) from None
        except Exception:
            raise ToolException("ProsodyAI could not load the speaker transcript.") from None

    async def _arun(
        self,
        person_id: str,
        max_turns: int = 200,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        del run_manager
        try:
            async with AsyncProsodyClient(
                api_key=self.api_key.get_secret_value(),
                base_url=self.base_url,
            ) as client:
                return await client.speaker_transcript(person_id, max_turns=max_turns)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise ToolException(
                f"ProsodyAI rejected the speaker transcript request with HTTP {status}."
            ) from None
        except Exception:
            raise ToolException("ProsodyAI could not load the speaker transcript.") from None


# Compatibility with the pre-release repository import. New code should use
# ProsodyAnalyzeAudioTool so the exported class matches the action it performs.
ProsodyTool = ProsodyAnalyzeAudioTool

__all__ = [
    "ProsodyAnalyzeAudioInput",
    "ProsodyAnalyzeAudioTool",
    "ProsodyIpaInput",
    "ProsodyIpaTool",
    "ProsodyListSpeakersInput",
    "ProsodyListSpeakersTool",
    "ProsodyRecallMemoryInput",
    "ProsodyRecallMemoryTool",
    "ProsodySpeakerTranscriptInput",
    "ProsodySpeakerTranscriptTool",
    "ProsodyTool",
]
