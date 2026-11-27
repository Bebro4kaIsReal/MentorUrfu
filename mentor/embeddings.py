"""CPU-only multilingual E5, quantized ONNX export pinned to a public revision."""
from pathlib import Path
import os

from .ingest import DATA

MODEL = "intfloat/multilingual-e5-small"
REPOSITORY = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_FILE = "onnx/model_quantized.onnx"
DIMENSION = 384
MODEL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", MODEL_FILE]


class EmbeddingUnavailable(RuntimeError):
    pass


def model_directory(data=DATA):
    return Path(data) / "models" / ("e5-small-" + REVISION[:8])


def prepare_model(data=DATA):
    directory = model_directory(data)
    if all((directory / name).is_file() for name in MODEL_FILES):
        print("Модель E5 уже находится в локальном кеше.", flush=True)
        return directory
    # Keep all caches within the project, including in restricted/cloud environments.
    os.environ.setdefault("HF_HOME", str(Path(data) / "models" / "hub-cache"))
    os.environ.setdefault("HF_XET_CACHE", str(Path(data) / "models" / "xet-cache"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download
    print("Загружаю multilingual-e5-small (ONNX int8 с токенизатором, около 140 МБ). Нужен интернет; ключ не требуется.", flush=True)
    snapshot_download(repo_id=REPOSITORY, revision=REVISION, local_dir=str(directory),
                      allow_patterns=MODEL_FILES + ["README.md"], max_workers=2)
    return directory


class E5Encoder:
    def __init__(self, data=DATA):
        directory = model_directory(data)
        if not all((directory / name).is_file() for name in MODEL_FILES):
            raise EmbeddingUnavailable("Модель E5 не подготовлена. Запустите setup-telegram.bat или python -m mentor.semantic --prepare.")
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType
        if MODEL not in {m["model"] for m in TextEmbedding.list_supported_models()}:
            TextEmbedding.add_custom_model(model=MODEL, pooling=PoolingType.MEAN, normalization=True,
                sources=ModelSource(hf=REPOSITORY), dim=DIMENSION, model_file=MODEL_FILE,
                license="MIT", size_in_gb=0.12,
                description="intfloat multilingual-e5-small, Xenova quantized ONNX export; explicit E5 prefixes")
        self.model = TextEmbedding(model_name=MODEL, specific_model_path=str(directory),
                                   threads=max(1, min(4, os.cpu_count() or 1)),
                                   providers=["CPUExecutionProvider"])

    def passages(self, texts):
        return list(self.model.embed(["passage: " + text for text in texts], batch_size=8))

    def query(self, text):
        return next(iter(self.model.embed(["query: " + text], batch_size=1)))


if __name__ == "__main__":
    prepare_model()
    encoder = E5Encoder()
    print("E5 готова:", encoder.query("Проверка модели").shape, flush=True)
