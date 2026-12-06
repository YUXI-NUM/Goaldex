"""Installation script for the 'goaldex' python package (Isaac Lab extension)."""

from setuptools import find_packages, setup

setup(
    name="goaldex",
    version="0.1.0",
    description="Unofficial reproduction of GoalDex (arXiv:2611.02171) on Isaac Lab.",
    packages=find_packages(where="source/goaldex"),
    package_dir={"": "source/goaldex"},
    python_requires=">=3.10",
    install_requires=[],  # all deps come from the Isaac Lab environment (isaaclab, rsl-rl-lib, torch)
    zip_safe=False,
)
