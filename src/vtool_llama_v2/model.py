from __future__ import annotations

import gc
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from .config import ConfigSchema
from .exceptions import (
    InferenceError,
    InvalidModelError,
    ModelNotFoundError,
    OOMError,
)


class ModelManager:
    def __init__(
        self,
        config: ConfigSchema,
        logger_fn: Callable[[str, str], None],
        error_fn: Callable[[str], None],
    ):
        self._config = config
        self._log = logger_fn
        self._error = error_fn

        self._model: Any = None
        self._model_name: str = "No cargado"
        self._model_path: str = ""
        self._context_size: int = config.n_ctx
        self._gpu_layers: int = config.gpu_layers
        self._estimated_vram: float = 0.0
        self._lock = threading.RLock()
        self._tokenize_fn: Optional[Callable] = None
        self._loading = False
        self._hw_cache: Optional[dict] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def loading(self) -> bool:
        return self._loading

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenize_fn(self) -> Optional[Callable]:
        return self._tokenize_fn

    def reload_from_config(self) -> None:
        self._context_size = self._config.n_ctx
        self._gpu_layers = self._config.gpu_layers
        if self._model is not None:
            self._apply_chat_template()

    # ------------------------------------------------------------------
    # Load / Unload / Switch
    # ------------------------------------------------------------------

    def _resolve_model_path(self, model_path: Optional[str] = None) -> Path:
        if model_path:
            path = Path(model_path)
            if path.is_absolute():
                return path
            return Path(self._config.models_directory) / path
        return Path(self._config.models_directory) / self._config.default_model

    def list_available_models(self) -> list[dict[str, str]]:
        models_dir = Path(self._config.models_directory)
        if not models_dir.exists():
            self._log("MODEL", f"Directorio no encontrado: {models_dir}")
            return []
        results = []
        for f in sorted(models_dir.glob("*.gguf")):
            size_gb = round(f.stat().st_size / (1024 ** 3), 2)
            results.append({
                "filename": f.name,
                "path": str(f.resolve()),
                "size_gb": size_gb,
            })
        self._log("MODEL", f"Modelos encontrados: {len(results)}")
        return results

    def load_model(self, model_path: Optional[str] = None) -> None:
        with self._lock:
            if self._loading:
                self._log("MODEL", "Carga en progreso, ignorando...")
                return

            self._loading = True
            path = self._resolve_model_path(model_path)

            try:
                if not path.exists():
                    raise ModelNotFoundError(f"Modelo no encontrado: {path}")
                if not path.is_file():
                    raise InvalidModelError(f"No es un archivo: {path}")

                self._log("MODEL", f"Cargando: {path.name}")

                cuda_available = self._check_cuda()
                kwargs = self._build_llama_kwargs(path, cuda_available)

                try:
                    from llama_cpp import Llama
                except ImportError as e:
                    raise ImportError(
                        "llama-cpp-python no está instalado. "
                        "Ejecuta: pip install llama-cpp-python"
                    ) from e

                self._log("MODEL", "Inicializando modelo...")

                try:
                    model = Llama(**kwargs)
                except Exception as e:
                    error_msg = str(e).lower()
                    if any(t in error_msg for t in ["out of memory", "cuda out of", "memory", "vram"]):
                        raise OOMError(
                            f"Memoria insuficiente para {path.name}. "
                            f"Reduce n_ctx o gpu_layers."
                        ) from e
                    if any(t in error_msg for t in ["invalid", "corrupt", "format", "gguf"]):
                        raise InvalidModelError(
                            f"{path.name} no es un GGUF válido: {e}"
                        ) from e
                    raise InferenceError(f"Error al cargar modelo: {e}") from e

                self._model = model
                self._apply_chat_template()

                self._model_path = str(path)
                self._context_size = self._config.n_ctx
                self._gpu_layers = self._config.gpu_layers
                self._estimated_vram = round(
                    path.stat().st_size / (1024 ** 3) * 1.4, 1
                )
                self._model_name = self._extract_model_name(path)

                if hasattr(model, "tokenize"):
                    self._tokenize_fn = model.tokenize
                elif hasattr(model, "tokenizer"):
                    self._tokenize_fn = model.tokenizer.encode

                self._log("MODEL", f"Modelo cargado: {self._model_name}")
                self._log("MODEL", f"Contexto: {self._context_size} tokens")
                self._log("GPU", f"Capas GPU: {self._gpu_layers}")

            finally:
                self._loading = False

    def unload_model(self) -> None:
        with self._lock:
            if self._model is None:
                return
            self._log("MODEL", f"Descargando: {self._model_name}")
            self._model = None
            self._tokenize_fn = None
            self._model_name = "No cargado"
            self._model_path = ""
            self._hw_cache = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def reload_model(self) -> None:
        with self._lock:
            if not self._model_path:
                self._log("MODEL", "No hay ruta para recargar.")
                return
            path = self._model_path
            self.unload_model()
            self.load_model(path)

    def switch_model(self, model_path: str) -> None:
        with self._lock:
            self._log("MODEL", f"Cambiando a: {Path(model_path).name}")
            self.unload_model()
            self.load_model(model_path)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _fmt_messages_plain(self, messages: list[dict]) -> str:
        parts = []
        for msg in messages:
            content = msg.get("content", "")
            role = msg.get("role", "user")
            if not content:
                continue
            if role == "system":
                parts.append(content)
            elif role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            elif role == "tool":
                parts.append(f"Tool: {content}")
            else:
                parts.append(content)
        return "\n\n".join(parts) + "\n\nAssistant:"

    def generate(
        self,
        messages: list[dict[str, str]],
        stream: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
        tools: Optional[list[dict]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Any:
        with self._lock:
            if self._model is None:
                raise ModelNotFoundError("No hay modelo cargado. Llama a load_model() primero.")

            try:

                has_handler = (
                    hasattr(self._model, "chat_handler")
                    and self._model.chat_handler is not None
                )
                if has_handler:
                    result = self._model.create_chat_completion(
                        messages=messages,
                        max_tokens=max_tokens or self._config.max_tokens,
                        temperature=temperature if temperature is not None else self._config.temperature,
                        top_p=top_p if top_p is not None else self._config.top_p,
                        top_k=top_k if top_k is not None else self._config.top_k,
                        repeat_penalty=repeat_penalty if repeat_penalty is not None else self._config.repeat_penalty,
                        stream=stream,
                        tools=tools,
                        tool_choice=tool_choice or "auto" if tools else None,
                    )
                else:
                    prompt = self._fmt_messages_plain(messages)
                    stop = ["\n\nUser:", "\nUser:"]
                    if stream:
                        result = self._model.create_completion(
                            prompt=prompt,
                            stop=stop,
                            max_tokens=max_tokens or self._config.max_tokens,
                            temperature=temperature if temperature is not None else self._config.temperature,
                            top_p=top_p if top_p is not None else self._config.top_p,
                            top_k=top_k if top_k is not None else self._config.top_k,
                            repeat_penalty=repeat_penalty if repeat_penalty is not None else self._config.repeat_penalty,
                            stream=True,
                        )
                    else:
                        raw = self._model.create_completion(
                            prompt=prompt,
                            stop=stop,
                            max_tokens=max_tokens or self._config.max_tokens,
                            temperature=temperature if temperature is not None else self._config.temperature,
                            top_p=top_p if top_p is not None else self._config.top_p,
                            top_k=top_k if top_k is not None else self._config.top_k,
                            repeat_penalty=repeat_penalty if repeat_penalty is not None else self._config.repeat_penalty,
                        )
                        text = raw["choices"][0]["text"]
                        result = {
                            "choices": [{
                                "message": {
                                    "content": text.strip(),
                                    "tool_calls": None,
                                    "role": "assistant",
                                }
                            }]
                        }

                return result
            except Exception as e:
                error_msg = str(e)
                if any(t in error_msg.lower() for t in [
                    "out of memory", "cuda out of", "cuda error: out of memory",
                ]):
                    raise OOMError(
                        "Memoria insuficiente durante inferencia. "
                        "Reduce n_ctx o usa un modelo más pequeño."
                    ) from e
                raise InferenceError(f"Error durante inferencia: {e}") from e

    # ------------------------------------------------------------------
    # Model Info & Utilities
    # ------------------------------------------------------------------

    def get_model_info(self) -> dict:
        return {
            "model_name": self._model_name,
            "model_path": self._model_path,
            "context_size": self._context_size,
            "gpu_layers": self._gpu_layers,
            "estimated_vram": f"{self._estimated_vram} GB",
            "loaded": self.is_loaded,
            **self._get_hardware_info(),
        }

    def count_tokens(self, text: str) -> int:
        from .utils import count_tokens_exact, estimate_tokens
        if self._tokenize_fn is not None:
            return count_tokens_exact(text, self._tokenize_fn)
        return estimate_tokens(text)

    def supports_tools(self) -> bool:
        if not self._model:
            return False
        try:
            metadata = getattr(self._model, "metadata", None) or {}
            template = metadata.get("tokenizer.chat_template", "")
            return "tools" in template.lower() or "functions" in template.lower()
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_chat_template(self) -> None:
        tpl_file = self._config.chat_template_file
        if not tpl_file or not self._model:
            return
        tpl_path = Path(tpl_file)
        if not tpl_path.is_absolute():
            tpl_path = Path(__file__).parent / tpl_file
        if not tpl_path.exists():
            self._log("MODEL", f"Chat template no encontrado: {tpl_path}")
            return
        try:
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
            template_str = tpl_path.read_text(encoding="utf-8")
            tok = getattr(self._model, "tokenizer_", None) or getattr(self._model, "tokenizer", None)
            eos = tok.eos_token if tok and hasattr(tok, "eos_token") else "<|im_end|>"
            bos = tok.bos_token if tok and hasattr(tok, "bos_token") else ""
            formatter = Jinja2ChatFormatter(template=template_str, eos_token=eos, bos_token=bos)
            self._model.chat_handler = formatter.to_chat_handler()
            self._log("MODEL", f"Chat template aplicado: {tpl_path.name}")
        except Exception as e:
            self._log("MODEL", f"No se pudo aplicar chat template: {e}")

    def _extract_model_name(self, path: Path) -> str:
        try:
            if self._model is not None:
                metadata = getattr(self._model, "metadata", None)
                if metadata:
                    for key in ["general.name", "llama.model_name", "model.name"]:
                        if key in metadata:
                            return str(metadata[key])
                model_type = getattr(self._model, "model_type", None)
                if model_type:
                    return str(model_type)
        except Exception:
            pass
        name = path.stem
        for suffix in ["-Q4_K_M", "-Q4_K_S", "-Q5_K_M", "-Q5_K_S", "-Q6_K", "-Q8_0"]:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        return name

    def _build_llama_kwargs(self, path: Path, cuda_available: bool) -> dict:
        kwargs = {
            "model_path": str(path),
            "n_ctx": self._config.n_ctx,
            "n_batch": self._config.n_batch,
            "n_threads": self._config.threads,
            "flash_attn": self._config.flash_attn,
            "verbose": False,
            "temperature": self._config.temperature,
            "top_p": self._config.top_p,
            "top_k": self._config.top_k,
            "repeat_penalty": self._config.repeat_penalty,
        }
        if cuda_available:
            kwargs["n_gpu_layers"] = self._config.gpu_layers
        else:
            kwargs["n_gpu_layers"] = 0
        if self._config.seed != -1:
            kwargs["seed"] = self._config.seed
        return kwargs

    def _check_cuda(self) -> bool:
        try:
            import llama_cpp
            if hasattr(llama_cpp, "llama_supports_gpu_offload"):
                return llama_cpp.llama_supports_gpu_offload()
        except ImportError:
            pass
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _get_hardware_info(self) -> dict:
        if self._hw_cache is not None:
            return self._hw_cache
        hw = {
            "cuda_available": False,
            "gpu_name": "No GPU",
            "vram_total_gb": 0.0,
        }
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
            )
            lines = result.stdout.strip().split("\n")
            if lines and lines[0]:
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 2:
                    hw["cuda_available"] = True
                    hw["gpu_name"] = parts[0]
                    hw["vram_total_gb"] = round(float(parts[1]) / 1024, 2)
        except Exception:
            pass
        if not hw["cuda_available"]:
            try:
                import torch
                if torch.cuda.is_available():
                    hw["cuda_available"] = True
                    hw["gpu_name"] = torch.cuda.get_device_name(0)
                    try:
                        free, total = torch.cuda.mem_get_info(0)
                        hw["vram_total_gb"] = round(total / (1024 ** 3), 2)
                    except Exception:
                        pass
            except Exception:
                pass
        self._hw_cache = hw
        return hw
