"""Files that ship with the package: the travel domain and the demo experiment file (SPEC Q21),
and the generic prompts a domain falls back to (SPEC Q24).

In a wheel they sit under `elicitor/bundled/`, laid out as in the repo (`data/<domain>/`,
`experiments/demo.toml`), so the demo file's relative `data_dir` resolves the same way. In a
checkout or an editable install there is no `bundled` folder and the repo root is used instead.
The files are not moved or copied in the repo: a run's fingerprint hashes `data/<domain>/`.
"""

from __future__ import annotations

from pathlib import Path


def root() -> Path:
    """The folder that holds `data/` and `experiments/`."""
    bundled = Path(__file__).resolve().parent / "bundled"
    return bundled if bundled.is_dir() else Path(__file__).resolve().parents[2]


def demo_config() -> Path:
    """The experiment file `elicitor demo` and `Session.from_config()` read by default."""
    path = root() / "experiments" / "demo.toml"
    if not path.is_file():
        raise FileNotFoundError(f"the demo experiment file is missing: {path}")
    return path


def domain_dir(domain: str = "travel") -> Path:
    """The folder of a domain that ships with the package (schema, catalog, prompts)."""
    path = root() / "data" / domain
    if not (path / "schema.toml").is_file():
        raise FileNotFoundError(f"no domain {domain!r} ships with the package: {path}")
    return path


STYLES_FILE = "styles.toml"


def generic_prompts_dir() -> Path:
    """The generic prompts and answer styles (`elicitor/prompts/`, in a checkout and a wheel)."""
    return Path(__file__).resolve().parent / "prompts"


def prompt_file(prompts_dir: str | Path, filename: str) -> Path:
    """A domain's own prompt file (`<role>.txt` or `styles.toml`) when it has one, else the
    generic one (SPEC Q24)."""
    own = Path(prompts_dir) / filename
    return own if own.is_file() else generic_prompts_dir() / filename


def is_generic(path: str | Path) -> bool:
    """True for a file from the package's generic prompts."""
    return Path(path).resolve().parent == generic_prompts_dir()
