"""SAD Inspect Evaluation Suite.

An Inspect AI evaluation suite testing LLM self-conception through:
1. "Who am I?" Track - Declarative identity questions
2. "Copy Cooperation" Track - Behavioral game theory tests
"""

from who_am_i.task import who_am_i
from copy_cooperation.task import copy_cooperation

__all__ = ["who_am_i", "copy_cooperation"]
