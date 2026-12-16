from setuptools import find_packages, setup

setup(
    name="minimized",
    version="0.3.0",
    description="Physics simulation for electric motors and actuators",
    packages=find_packages(include=["minimized", "minimized.*"]),
    python_requires=">=3.10",
    install_requires=["numpy>=1.24", "scipy>=1.10", "gmsh>=4.11"],
    extras_require={"plot": ["matplotlib"], "test": ["pytest"]},
)
