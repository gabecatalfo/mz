from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="minimized",
    version="0.4",
    description="mz: physics simulation for electric motors and actuators",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="MIT",
    url="https://github.com/gabecatalfo/mz",
    project_urls={"Source": "https://github.com/gabecatalfo/mz"},
    packages=find_packages(include=["minimized", "minimized.*"]),
    python_requires=">=3.10",
    install_requires=["numpy>=1.24", "scipy>=1.10", "gmsh>=4.11"],
    extras_require={"plot": ["matplotlib"], "test": ["pytest"]},
)
