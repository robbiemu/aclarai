"""Legacy prompt selection and user overrides for the component renderer."""

from __future__ import annotations

from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any, Literal, overload

from aclarai_reasoning.prompts import PromptTemplate, read_prompt_data

from ..config import aclaraiConfig
from .prompt_installer import _builtin_prompt, _get_user_prompts_dir


class PromptLoader:
    """Merge host customizations with installed defaults or an explicit directory."""

    def __init__(
        self,
        prompts_dir: Path | None = None,
        user_prompts_dir: Path | None = None,
    ):
        self._use_packaged_defaults = prompts_dir is None
        self.prompts_dir = (
            Path(__file__).parent.parent / "prompts"
            if prompts_dir is None
            else Path(prompts_dir)
        )
        self.user_prompts_dir = (
            _get_user_prompts_dir()
            if user_prompts_dir is None
            else Path(user_prompts_dir)
        )

    def _find_template_files(
        self, template_name: str
    ) -> tuple[Traversable, Path | None]:
        """An explicit defaults directory takes precedence over packaged assets."""
        default = (
            _builtin_prompt(template_name)
            if self._use_packaged_defaults
            else self.prompts_dir / f"{template_name}.yaml"
        )
        if not default.is_file():
            raise FileNotFoundError(
                f"Default prompt template '{template_name}' not found in built-in prompts ({default})"
            )
        user = self.user_prompts_dir / f"{template_name}.yaml"
        return default, user if user.exists() else None

    _deep_merge_configs = staticmethod(aclaraiConfig._deep_merge_configs)

    def load_template(self, template_name: str) -> PromptTemplate:
        default, user = self._find_template_files(template_name)
        data = read_prompt_data(default)
        if user is not None:
            data = self._deep_merge_configs(data, read_prompt_data(user))
        return PromptTemplate.from_data(template_name, data)

    def format_template(self, template: PromptTemplate, **kwargs: Any) -> str:
        return template.format(**kwargs)

    def load_and_format(self, template_name: str, **kwargs: Any) -> str:
        return self.format_template(self.load_template(template_name), **kwargs)


_default_loader: PromptLoader | None = None


def get_prompt_loader() -> PromptLoader:
    """Get the shared loader using the configured settings directory."""
    global _default_loader
    if _default_loader is None:
        _default_loader = PromptLoader()
    return _default_loader


@overload
def load_prompt_template(
    template_name: str, *, return_dict: Literal[False] = False, **kwargs: Any
) -> str: ...


@overload
def load_prompt_template(
    template_name: str, *, return_dict: Literal[True], **kwargs: Any
) -> dict[str, Any]: ...


def load_prompt_template(
    template_name: str, *, return_dict: bool = False, **kwargs: Any
) -> str | dict[str, Any]:
    """Format the user prompt, optionally returning all merged template fields."""
    loader = get_prompt_loader()
    if return_dict:
        return loader.load_template(template_name).render(return_dict=True, **kwargs)
    return loader.load_and_format(template_name, **kwargs)
