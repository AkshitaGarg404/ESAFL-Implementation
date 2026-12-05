"""
Tiny loader for the `config.env` file.

Every number used by the simulation lives in config.env, tagged either
  [PAPER]       - taken directly from the paper (with the equation/section), or
  [ASSUMPTION]  - not specified in the paper; our choice, change freely.

Format: one KEY=VALUE per line, '#' starts a comment. Values are auto-typed
(int -> float -> bool -> string). No third-party dependency is needed.

Overrides (highest priority last):
  1. config.env (or the file given with --config)
  2. --set KEY=VALUE on the command line (may be repeated)
"""

from pathlib import Path


def _auto_type(text: str):
    """Convert a raw string from the env file to int / float / bool / str."""
    t = text.strip()
    low = t.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        pass
    return t.strip('"').strip("'")


class Config:
    """Attribute-style access to config values: cfg.NUM_CVS, cfg.LAMBDA, ..."""

    def __init__(self, values: dict):
        self.__dict__.update(values)

    def as_dict(self) -> dict:
        return dict(self.__dict__)

    def copy_with(self, **overrides) -> "Config":
        d = self.as_dict()
        d.update(overrides)
        return Config(d)


def parse_env_file(path) -> dict:
    values = {}
    for lineno, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()          # drop comments
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected KEY=VALUE, got '{raw}'")
        key, val = line.split("=", 1)
        values[key.strip()] = _auto_type(val)
    return values


def load_config(path="config.env", overrides=None) -> Config:
    """Load `path` and apply a list of "KEY=VALUE" override strings."""
    values = parse_env_file(path)
    for item in overrides or []:
        key, val = item.split("=", 1)
        key = key.strip()
        if key not in values:
            raise KeyError(f"--set {key}: unknown key (typo?). Check config.env.")
        values[key] = _auto_type(val)
    return Config(values)
