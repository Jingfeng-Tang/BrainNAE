import atexit
import json
import logging
import os
import platform
import re
import shlex
import socket
import sys
from datetime import datetime


_STATE = None


class TeeStream:
    def __init__(self, primary, secondary):
        self.primary = primary
        self.secondary = secondary

    def write(self, message):
        if not message:
            return
        self.primary.write(message)
        self.secondary.write(message)

    def flush(self):
        self.primary.flush()
        self.secondary.flush()

    def isatty(self):
        return bool(getattr(self.primary, "isatty", lambda: False)())

    @property
    def encoding(self):
        return getattr(self.primary, "encoding", "utf-8")


def _safe_name(value):
    text = str(value or "run").strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("._-") or "run"


def _level_from_name(level):
    if isinstance(level, int):
        return level
    return getattr(logging, str(level).strip().upper(), logging.INFO)


def _resolve_log_path(log_dir, log_file, run_name):
    log_dir = log_dir or "./logs"
    if log_file:
        path = log_file
        if not os.path.isabs(path):
            path = os.path.join(log_dir, path)
        return os.path.abspath(path)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{_safe_name(run_name)}_{timestamp}.log"
    return os.path.abspath(os.path.join(log_dir, filename))


def close_logging():
    global _STATE
    if _STATE is None:
        return

    root_logger = logging.getLogger()
    for handler in _STATE.get("handlers", []):
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    if _STATE.get("capture_stdio"):
        sys.stdout = _STATE["stdout"]
        sys.stderr = _STATE["stderr"]

    log_fp = _STATE.get("log_fp")
    if log_fp is not None:
        try:
            log_fp.flush()
            log_fp.close()
        except Exception:
            pass

    _STATE = None


def setup_logging(stage_name, config=None, log_dir="./logs", log_file="", level="INFO", capture_stdio=True):
    """
    Configure project logging.

    Existing print()/traceback output is mirrored to the log file when
    capture_stdio=True. Code can also use logging.getLogger(...).
    """
    global _STATE
    close_logging()

    run_name = stage_name
    if config is not None:
        unique_name = getattr(config, "unique_name", "")
        if unique_name:
            run_name = f"{stage_name}_{unique_name}"

    log_path = _resolve_log_path(log_dir, log_file, run_name)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_fp = open(log_path, "a", encoding="utf-8", buffering=1)

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    capture_stdio = bool(capture_stdio)
    if capture_stdio:
        sys.stdout = TeeStream(original_stdout, log_fp)
        sys.stderr = TeeStream(original_stderr, log_fp)

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()
    root_logger.setLevel(_level_from_name(level))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers = []

    stream_handler = logging.StreamHandler(sys.stdout if capture_stdio else original_stdout)
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)
    handlers.append(stream_handler)

    if not capture_stdio:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        handlers.append(file_handler)

    _STATE = {
        "capture_stdio": capture_stdio,
        "stdout": original_stdout,
        "stderr": original_stderr,
        "log_fp": log_fp if capture_stdio else None,
        "log_path": log_path,
        "handlers": handlers,
    }
    atexit.register(close_logging)

    logger = logging.getLogger(stage_name)
    logger.info("Logging initialized: %s", log_path)
    return logger, log_path


def _config_to_dict(config):
    if config is None:
        return {}
    result = {}
    for key, value in sorted(vars(config).items()):
        if callable(value):
            continue
        result[key] = value
    return result


def log_run_info(logger, config=None):
    command = " ".join(shlex.quote(arg) for arg in sys.argv)
    logger.info("Command: %s", command)
    logger.info("Working directory: %s", os.getcwd())
    logger.info("Host: %s", socket.gethostname())
    logger.info("Platform: %s", platform.platform())
    logger.info("Python: %s", sys.version.replace("\n", " "))

    try:
        import torch

        logger.info(
            "Torch: %s | CUDA available=%s | CUDA version=%s",
            torch.__version__,
            torch.cuda.is_available(),
            getattr(torch.version, "cuda", None),
        )
    except Exception as err:
        logger.info("Torch info unavailable: %s", err)

    config_dict = _config_to_dict(config)
    if config_dict:
        logger.info("Config: %s", json.dumps(config_dict, ensure_ascii=False, sort_keys=True, default=str))
