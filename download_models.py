"""Разовая загрузка моделей Конспектора в HF_HOME (D:\\huggingface)."""
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import huggingface_hub.file_download as _fd
from huggingface_hub import snapshot_download

# Windows без Developer Mode не даёт создавать симлинки: кэш хранит обычные копии
_fd.are_symlinks_supported = lambda *args, **kwargs: False

MODELS = [
    # (репозиторий, маски файлов или None для всего)
    ("Systran/faster-whisper-large-v3", None),
    ("pyannote/segmentation-3.0", None),
    ("pyannote/speaker-diarization-3.1", None),
    ("pyannote/wespeaker-voxceleb-resnet34-LM", None),
    ("pyannote/speaker-diarization-community-1", None),  # модель диаризации по умолчанию в WhisperX 3.8
    ("jonatasgrosman/wav2vec2-large-xlsr-53-russian",
     ["*.json", "*.txt", "pytorch_model.bin"]),  # модель выравнивания меток для русского
]

for repo, patterns in MODELS:
    print(f"--> {repo}", flush=True)
    path = snapshot_download(repo, allow_patterns=patterns)
    print(f"    готово: {path}", flush=True)
print("ВСЕ МОДЕЛИ СКАЧАНЫ", flush=True)
