import requests


class OllamaClientError(Exception):
    """Base error for Ollama client failures."""
    pass


class OllamaConnectionError(OllamaClientError):
    """Raised when Ollama cannot be reached (connection refused)."""
    pass


class OllamaTimeoutError(OllamaClientError):
    """Raised when an Ollama request times out."""
    pass


class OllamaResponseError(OllamaClientError):
    """Raised when Ollama returns an invalid or incomplete response."""
    pass


class OllamaClient:
    """HTTP client for Ollama's /api/generate endpoint.

    Responsibility: HTTP communication with Ollama ONLY. No prompt building,
    no schema validation, no retry logic, no trading logic.
    """

    def __init__(
        self,
        base_url="http://localhost:11434",
        model="qwen2.5:1.5b",
        temperature=0.1,
        timeout=120,
        num_predict=400,
        seed=42,
        session=None,
    ):
        if not isinstance(base_url, str) or not base_url.strip():
            raise OllamaClientError("base_url must be a non-empty string")
        if not isinstance(model, str) or not model.strip():
            raise OllamaClientError("model must be a non-empty string")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise OllamaClientError("temperature must be a number between 0.0 and 1.0")
        if temperature < 0.0 or temperature > 1.0:
            raise OllamaClientError("temperature must be between 0.0 and 1.0")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise OllamaClientError("timeout must be a positive number")
        if isinstance(num_predict, bool) or not isinstance(num_predict, (int, float)) or num_predict <= 0:
            raise OllamaClientError("num_predict must be a positive number")
        if isinstance(seed, bool) or (seed is not None and not isinstance(seed, int)):
            raise OllamaClientError("seed must be an integer or None")

        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip()
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.num_predict = int(num_predict)
        self.seed = seed
        self.session = session if session is not None else requests.Session()

    def generate_json(self, prompt: str, system: str | None = None) -> str:
        """POST /api/generate and return the raw ``response`` text.

        Never parses or validates the response as an analysis schema.
        Never logs or prints the full prompt.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise OllamaClientError("prompt must be a non-empty string")

        payload = {
            "model": self.model,
            "prompt": prompt.strip(),
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }
        if self.seed is not None:
            payload["options"]["seed"] = self.seed
        if system is not None:
            if not isinstance(system, str):
                raise OllamaClientError("system must be a string or None")
            payload["system"] = system

        url = f"{self.base_url}/api/generate"
        try:
            response = self.session.post(
                url, json=payload, timeout=self.timeout
            )
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(f"cannot reach Ollama at {self.base_url}: {exc}") from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError(f"Ollama request timed out after {self.timeout}s") from exc
        except requests.RequestException as exc:
            raise OllamaResponseError(f"Ollama request failed: {exc}") from exc

        if response.status_code != 200:
            raise OllamaResponseError(
                f"Ollama returned HTTP {response.status_code}: {response.text[:200]}"
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise OllamaResponseError(
                f"Ollama returned invalid JSON: {exc}"
            ) from exc

        if not isinstance(body, dict):
            raise OllamaResponseError(
                f"Ollama response body is not a JSON object: {type(body).__name__}"
            )

        response_text = body.get("response")
        if not isinstance(response_text, str):
            raise OllamaResponseError(
                f"Ollama response 'response' field must be a string, got {type(response_text).__name__}"
            )

        if body.get("done_reason") == "length":
            raise OllamaResponseError(
                "Ollama response was truncated (done_reason: length)"
            )

        return response_text

    def is_available(self) -> bool:
        """Quick GET /api/tags. Returns False on any failure, never raises."""
        try:
            response = self.session.get(
                f"{self.base_url}/api/tags", timeout=5
            )
            return response.status_code == 200
        except Exception:
            return False
