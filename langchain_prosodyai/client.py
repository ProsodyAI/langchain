"""Synchronous and asynchronous clients for the ProsodyAI REST API."""

from __future__ import annotations

import mimetypes
import urllib.parse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

AudioInput = bytes | str | Path

_OUTCOME_FIELDS = {
    "kpi_id",
    "scalar_value",
    "boolean_value",
    "category_value",
}


def _quote(value: str) -> str:
    return urllib.parse.quote(value, safe="")


def _audio_part(audio: AudioInput) -> tuple[str, bytes, str]:
    if isinstance(audio, (str, Path)):
        path = Path(audio)
        content = path.read_bytes()
        filename = path.name or "audio.wav"
    elif isinstance(audio, bytes):
        content = audio
        filename = "audio.wav"
    else:
        raise TypeError(f"audio must be bytes, str, or Path; got {type(audio).__name__}")

    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return filename, content, content_type


def _normalize_outcomes(
    outcomes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not outcomes:
        raise ValueError(
            "submit_session_outcome received an empty outcomes sequence; pass at "
            "least one KPI outcome mapping"
        )

    normalized: list[dict[str, Any]] = []
    for outcome in outcomes:
        if not isinstance(outcome, Mapping):
            raise TypeError(f"Each outcome must be a mapping; got {type(outcome).__name__}")
        unknown = set(outcome) - _OUTCOME_FIELDS
        if unknown:
            names = ", ".join(sorted(unknown))
            supported = ", ".join(sorted(_OUTCOME_FIELDS))
            raise ValueError(
                f"Unsupported outcome fields: {names}. Supported fields: {supported}"
            )

        kpi_id = outcome.get("kpi_id")
        if not isinstance(kpi_id, str) or not kpi_id.strip():
            raise ValueError(f"Each outcome requires a non-empty kpi_id string; got {kpi_id!r}")

        entry = {key: value for key, value in outcome.items() if key in _OUTCOME_FIELDS}
        entry["kpi_id"] = kpi_id.strip()
        normalized.append(entry)
    return normalized


def _build_correction_payload(
    prediction_id: str,
    *,
    corrected_valence: float | None = None,
    corrected_arousal: float | None = None,
    corrected_dominance: float | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    if not any(
        value is not None
        for value in (
            corrected_valence,
            corrected_arousal,
            corrected_dominance,
            notes,
        )
    ):
        raise ValueError(
            "At least one corrected value or note is required; submit_correction "
            "received only None values, so pass a corrected_* value or notes"
        )

    data: dict[str, Any] = {"prediction_id": prediction_id}
    for key, value in {
        "corrected_valence": corrected_valence,
        "corrected_arousal": corrected_arousal,
        "corrected_dominance": corrected_dominance,
        "notes": notes,
    }.items():
        if value is not None:
            data[key] = value
    return data


def _validate_int_range(name: str, value: int, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or value > maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}; got {value!r}")


class ProsodyClient:
    """Synchronous client for the authenticated ProsodyAI REST API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.prosodyai.app",
        *,
        timeout: float | httpx.Timeout = 60.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError(
                "ProsodyClient received an empty api_key; pass the API key for your "
                "ProsodyAI organization"
            )
        if client is not None and transport is not None:
            raise ValueError(
                "ProsodyClient received both client and transport; these are mutually "
                "exclusive, so drop one of the two arguments"
            )

        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout, transport=transport)

    @property
    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self._api_key}

    @staticmethod
    def _audio_part(audio: AudioInput) -> tuple[str, bytes, str]:
        return _audio_part(audio)

    @staticmethod
    def _normalize_outcomes(outcomes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return _normalize_outcomes(outcomes)

    def health(self) -> dict[str, Any]:
        """Check API health (`GET /health`)."""
        response = self._client.get(f"{self.base_url}/health", headers=self._headers)
        response.raise_for_status()
        return response.json()

    def analyze(
        self,
        audio: AudioInput,
        *,
        language: str = "en",
        session_id: str | None = None,
        diarize: bool = True,
    ) -> dict[str, Any]:
        """Analyze a recording for transcript, turns, and measured acoustics."""
        filename, content, content_type = _audio_part(audio)
        data = {
            "language": language,
            "diarize": "true" if diarize else "false",
        }
        if session_id:
            data["session_id"] = session_id

        response = self._client.post(
            f"{self.base_url}/v1/analyze/audio",
            headers=self._headers,
            files={"file": (filename, content, content_type)},
            data=data,
        )
        response.raise_for_status()
        return response.json()

    def analyze_url(
        self,
        audio_url: str,
        *,
        language: str = "en",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Analyze audio fetched from an HTTP(S) URL (`POST /v1/analyze/url`)."""
        if not audio_url.startswith(("http://", "https://")):
            raise ValueError(f"audio_url must be an http(s) URL; got {audio_url!r}")
        data: dict[str, Any] = {"audio_url": audio_url, "language": language}
        if session_id:
            data["session_id"] = session_id
        response = self._client.post(
            f"{self.base_url}/v1/analyze/url",
            headers=self._headers,
            json=data,
        )
        response.raise_for_status()
        return response.json()

    def analyze_base64(
        self,
        audio_base64: str,
        *,
        language: str = "en",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Analyze base64-encoded audio using the current base64 endpoint."""
        data: dict[str, Any] = {
            "audio_base64": audio_base64,
            "language": language,
        }
        if session_id:
            data["session_id"] = session_id

        response = self._client.post(
            f"{self.base_url}/v1/analyze/base64",
            headers=self._headers,
            json=data,
        )
        response.raise_for_status()
        return response.json()

    def ipa(self, audio: AudioInput) -> dict[str, Any]:
        """Acoustic IPA phoneme transcription (`POST /v1/phonetics/ipa`)."""
        filename, content, content_type = _audio_part(audio)
        response = self._client.post(
            f"{self.base_url}/v1/phonetics/ipa",
            headers=self._headers,
            files={"file": (filename, content, content_type)},
        )
        response.raise_for_status()
        return response.json()

    def list_speakers(self, *, limit: int = 500) -> dict[str, Any]:
        """List resolved people in this organization's voice namespace."""
        _validate_int_range("limit", limit, 1, 1000)
        response = self._client.get(
            f"{self.base_url}/v1/voice/speakers",
            headers=self._headers,
            params={"limit": limit},
        )
        response.raise_for_status()
        return response.json()

    def rename_speaker(self, person_id: str, display_name: str) -> dict[str, Any]:
        """Update the display name label on an enrolled person."""
        if not person_id.strip():
            raise ValueError("rename_speaker requires a non-empty person_id")
        if not display_name.strip():
            raise ValueError("rename_speaker requires a non-empty display_name")
        response = self._client.patch(
            f"{self.base_url}/v1/voice/speakers/{_quote(person_id)}",
            headers=self._headers,
            json={"display_name": display_name},
        )
        response.raise_for_status()
        return response.json()

    def delete_speaker(self, person_id: str) -> dict[str, Any]:
        """Forget an enrolled person and their stored moments."""
        if not person_id.strip():
            raise ValueError("delete_speaker requires a non-empty person_id")
        response = self._client.delete(
            f"{self.base_url}/v1/voice/speakers/{_quote(person_id)}",
            headers=self._headers,
        )
        response.raise_for_status()
        return response.json()

    def speaker_transcript(self, person_id: str, *, max_turns: int = 200) -> dict[str, Any]:
        """Retrieve turns attributed to an enrolled person across stored sessions."""
        if not person_id.strip():
            raise ValueError("speaker_transcript requires a non-empty person_id")
        _validate_int_range("max_turns", max_turns, 1, 1000)
        response = self._client.get(
            f"{self.base_url}/v1/voice/speakers/{_quote(person_id)}/transcript",
            headers=self._headers,
            params={"max_turns": max_turns},
        )
        response.raise_for_status()
        return response.json()

    def recall_memory(
        self,
        person_id: str,
        *,
        top_k: int = 5,
        include_recent: bool = True,
    ) -> dict[str, Any]:
        """Recall a saved person's top-K significant moments (`POST /v1/memory/recall`)."""
        if not person_id.strip():
            raise ValueError("recall_memory requires a non-empty person_id")
        _validate_int_range("top_k", top_k, 1, 50)
        response = self._client.post(
            f"{self.base_url}/v1/memory/recall",
            headers=self._headers,
            json={
                "person_id": person_id,
                "top_k": top_k,
                "include_recent": include_recent,
            },
        )
        response.raise_for_status()
        return response.json()

    def list_connectors(self, *, secret_refs: Sequence[str] | None = None) -> dict[str, Any]:
        """List configured MCP connectors and the managed catalog (`GET /v1/connectors`)."""
        params = [("secret_refs", ref) for ref in (secret_refs or ())]
        response = self._client.get(
            f"{self.base_url}/v1/connectors",
            headers=self._headers,
            params=params or None,
        )
        response.raise_for_status()
        return response.json()

    def submit_correction(
        self,
        prediction_id: str,
        *,
        corrected_valence: float | None = None,
        corrected_arousal: float | None = None,
        corrected_dominance: float | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Submit a human correction using the current feedback schema."""
        data = _build_correction_payload(
            prediction_id,
            corrected_valence=corrected_valence,
            corrected_arousal=corrected_arousal,
            corrected_dominance=corrected_dominance,
            notes=notes,
        )
        response = self._client.post(
            f"{self.base_url}/v1/feedback/correction",
            headers=self._headers,
            json=data,
        )
        response.raise_for_status()
        return response.json()

    def submit_session_outcome(
        self,
        session_id: str,
        outcomes: Sequence[Mapping[str, Any]],
        *,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Submit tenant-configured KPI outcomes for a completed conversation."""
        normalized = _normalize_outcomes(outcomes)
        data: dict[str, Any] = {
            "session_id": session_id,
            "outcomes": normalized,
        }
        if notes is not None:
            data["notes"] = notes

        response = self._client.post(
            f"{self.base_url}/v1/feedback/session_outcome",
            headers=self._headers,
            json=data,
        )
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        """Close the internally owned HTTP client."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> ProsodyClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AsyncProsodyClient:
    """Asynchronous client for the authenticated ProsodyAI REST API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.prosodyai.app",
        *,
        timeout: float | httpx.Timeout = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise ValueError(
                "AsyncProsodyClient received an empty api_key; pass the API key for your "
                "ProsodyAI organization"
            )
        if client is not None and transport is not None:
            raise ValueError(
                "AsyncProsodyClient received both client and transport; these are mutually "
                "exclusive, so drop one of the two arguments"
            )

        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout, transport=transport)

    @property
    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self._api_key}

    async def health(self) -> dict[str, Any]:
        response = await self._client.get(f"{self.base_url}/health", headers=self._headers)
        response.raise_for_status()
        return response.json()

    async def analyze(
        self,
        audio: AudioInput,
        *,
        language: str = "en",
        session_id: str | None = None,
        diarize: bool = True,
    ) -> dict[str, Any]:
        filename, content, content_type = _audio_part(audio)
        data = {"language": language, "diarize": "true" if diarize else "false"}
        if session_id:
            data["session_id"] = session_id
        response = await self._client.post(
            f"{self.base_url}/v1/analyze/audio",
            headers=self._headers,
            files={"file": (filename, content, content_type)},
            data=data,
        )
        response.raise_for_status()
        return response.json()

    async def analyze_url(
        self,
        audio_url: str,
        *,
        language: str = "en",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if not audio_url.startswith(("http://", "https://")):
            raise ValueError(f"audio_url must be an http(s) URL; got {audio_url!r}")
        data: dict[str, Any] = {"audio_url": audio_url, "language": language}
        if session_id:
            data["session_id"] = session_id
        response = await self._client.post(
            f"{self.base_url}/v1/analyze/url",
            headers=self._headers,
            json=data,
        )
        response.raise_for_status()
        return response.json()

    async def analyze_base64(
        self,
        audio_base64: str,
        *,
        language: str = "en",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {"audio_base64": audio_base64, "language": language}
        if session_id:
            data["session_id"] = session_id
        response = await self._client.post(
            f"{self.base_url}/v1/analyze/base64",
            headers=self._headers,
            json=data,
        )
        response.raise_for_status()
        return response.json()

    async def ipa(self, audio: AudioInput) -> dict[str, Any]:
        filename, content, content_type = _audio_part(audio)
        response = await self._client.post(
            f"{self.base_url}/v1/phonetics/ipa",
            headers=self._headers,
            files={"file": (filename, content, content_type)},
        )
        response.raise_for_status()
        return response.json()

    async def list_speakers(self, *, limit: int = 500) -> dict[str, Any]:
        _validate_int_range("limit", limit, 1, 1000)
        response = await self._client.get(
            f"{self.base_url}/v1/voice/speakers",
            headers=self._headers,
            params={"limit": limit},
        )
        response.raise_for_status()
        return response.json()

    async def rename_speaker(self, person_id: str, display_name: str) -> dict[str, Any]:
        if not person_id.strip():
            raise ValueError("rename_speaker requires a non-empty person_id")
        if not display_name.strip():
            raise ValueError("rename_speaker requires a non-empty display_name")
        response = await self._client.patch(
            f"{self.base_url}/v1/voice/speakers/{_quote(person_id)}",
            headers=self._headers,
            json={"display_name": display_name},
        )
        response.raise_for_status()
        return response.json()

    async def delete_speaker(self, person_id: str) -> dict[str, Any]:
        if not person_id.strip():
            raise ValueError("delete_speaker requires a non-empty person_id")
        response = await self._client.delete(
            f"{self.base_url}/v1/voice/speakers/{_quote(person_id)}",
            headers=self._headers,
        )
        response.raise_for_status()
        return response.json()

    async def speaker_transcript(self, person_id: str, *, max_turns: int = 200) -> dict[str, Any]:
        if not person_id.strip():
            raise ValueError("speaker_transcript requires a non-empty person_id")
        _validate_int_range("max_turns", max_turns, 1, 1000)
        response = await self._client.get(
            f"{self.base_url}/v1/voice/speakers/{_quote(person_id)}/transcript",
            headers=self._headers,
            params={"max_turns": max_turns},
        )
        response.raise_for_status()
        return response.json()

    async def recall_memory(
        self,
        person_id: str,
        *,
        top_k: int = 5,
        include_recent: bool = True,
    ) -> dict[str, Any]:
        if not person_id.strip():
            raise ValueError("recall_memory requires a non-empty person_id")
        _validate_int_range("top_k", top_k, 1, 50)
        response = await self._client.post(
            f"{self.base_url}/v1/memory/recall",
            headers=self._headers,
            json={
                "person_id": person_id,
                "top_k": top_k,
                "include_recent": include_recent,
            },
        )
        response.raise_for_status()
        return response.json()

    async def list_connectors(self, *, secret_refs: Sequence[str] | None = None) -> dict[str, Any]:
        params = [("secret_refs", ref) for ref in (secret_refs or ())]
        response = await self._client.get(
            f"{self.base_url}/v1/connectors",
            headers=self._headers,
            params=params or None,
        )
        response.raise_for_status()
        return response.json()

    async def submit_correction(
        self,
        prediction_id: str,
        *,
        corrected_valence: float | None = None,
        corrected_arousal: float | None = None,
        corrected_dominance: float | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        data = _build_correction_payload(
            prediction_id,
            corrected_valence=corrected_valence,
            corrected_arousal=corrected_arousal,
            corrected_dominance=corrected_dominance,
            notes=notes,
        )
        response = await self._client.post(
            f"{self.base_url}/v1/feedback/correction",
            headers=self._headers,
            json=data,
        )
        response.raise_for_status()
        return response.json()

    async def submit_session_outcome(
        self,
        session_id: str,
        outcomes: Sequence[Mapping[str, Any]],
        *,
        notes: str | None = None,
    ) -> dict[str, Any]:
        normalized = _normalize_outcomes(outcomes)
        data: dict[str, Any] = {"session_id": session_id, "outcomes": normalized}
        if notes is not None:
            data["notes"] = notes
        response = await self._client.post(
            f"{self.base_url}/v1/feedback/session_outcome",
            headers=self._headers,
            json=data,
        )
        response.raise_for_status()
        return response.json()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> AsyncProsodyClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
