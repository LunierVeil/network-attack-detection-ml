import json
from pathlib import Path


def save_training_time(config, model_name, seconds, logger):
    """Write the duration used by the bachelor pipeline's comparison report."""
    report_dir = Path(config["paths"]["reports"][model_name])
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "training_time.json").open("w", encoding="utf-8") as stream:
        json.dump({"model": model_name, "training_time_s": round(seconds, 2)}, stream)
    logger.info(" Время обучения %s: %.1f мин", model_name, seconds / 60)
