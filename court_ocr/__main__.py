import argparse
import json
import sys
from pathlib import Path

from .recognition import BASE_PROFILE, DETECTOR, RECOGNIZER, Engine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = ROOT / "court_ocr" / "resources" / "profile.json"
INPUT_TYPES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


def models(path):
    if path:
        return path
    for folder in (ROOT / "models", ROOT.parent / ".ocr-tools" / "paddle-models",
                   ROOT.parent / "OCR" / ".ocr-tools" / "paddle-models"):
        if all((folder / name).is_dir() for name in (DETECTOR, RECOGNIZER)):
            return folder
    return None


def load_profile(path, baseline=False):
    if baseline:
        return BASE_PROFILE
    if path == DEFAULT_PROFILE and not path.is_file():
        return {**BASE_PROFILE, "preprocess": True}
    return json.loads(path.read_text(encoding="utf-8"))


def parser():
    root = argparse.ArgumentParser(description="Локальное OCR судебных документов.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--models-dir", type=Path, help="Папка локальных моделей PaddleOCR.")
    common.add_argument("--device", default="cpu", help="Устройство Paddle. По умолчанию cpu.")
    sub = root.add_subparsers(dest="command", required=True)

    read = sub.add_parser("read", parents=[common], help="Распознать документ или папку.")
    read.add_argument("source", type=Path)
    read.add_argument("-o", "--output", type=Path, required=True)
    read.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    preprocessing = read.add_mutually_exclusive_group()
    preprocessing.add_argument("--baseline", action="store_true", help="Базовый прогон без нормализации.")
    preprocessing.add_argument("--normalize", action="store_true", help="Включить полную нормализацию страниц.")
    read.add_argument("--debug-images", action="store_true", help="Сохранить изображения и разметку.")
    read.add_argument("--dpi", type=int, default=240)

    dataset = sub.add_parser("dataset", help="Сформировать размеченный учебный набор.")
    dataset.add_argument("-o", "--output", type=Path, default=Path("data/generated"))
    dataset.add_argument("--font-dir", type=Path)

    train = sub.add_parser("train", parents=[common], help="Подобрать параметры и обучить выбор кандидата.")
    train.add_argument("manifest", type=Path)
    train.add_argument("-o", "--output", type=Path, required=True)

    evaluate = sub.add_parser("evaluate", parents=[common], help="Проверить готовый профиль по разметке.")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("-o", "--output", type=Path, required=True)
    evaluate.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    evaluate.add_argument("--baseline", action="store_true")
    return root


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "dataset":
            from .dataset import generate
            print(f"Размечено страниц: {len(generate(args.output, args.font_dir))}")
            return 0
        if args.command == "read":
            from .output import export, process
            if not 72 <= args.dpi <= 600:
                raise ValueError("--dpi должен быть от 72 до 600.")
            directory = args.source.is_dir()
            paths = sorted(args.source.iterdir()) if directory else [args.source]
            paths = [path for path in paths if path.is_file() and path.suffix.lower() in INPUT_TYPES]
            if not paths:
                raise ValueError("Документ отсутствует или его формат не поддерживается.")
            profile = load_profile(args.profile, args.baseline)
            if args.normalize:
                profile = {**profile, "preprocess": True}
            engine = Engine(models(args.models_dir), args.device)
            failed = False
            for path in paths:
                target = args.output / path.name if directory else args.output
                try:
                    result = process(path, engine, profile, args.dpi, target / "images" if args.debug_images else None)
                    export(result, target)
                    print(f"{path.name}: {len(result['pages'])} стр., результат в {target}")
                except (ValueError, OSError, RuntimeError) as error:
                    if not directory:
                        raise
                    print(f"{path.name}: {error}", file=sys.stderr)
                    failed = True
            return int(failed)
        from .evaluation import run_external, run_training
        engine = Engine(models(args.models_dir), args.device)
        if args.command == "evaluate":
            run_external(engine, args.manifest, load_profile(args.profile, args.baseline), args.output)
        else:
            run_training(engine, args.manifest, args.output)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        cli.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
