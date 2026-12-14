import os
from setuptools import setup

_HERE = os.path.dirname(os.path.abspath(__file__))
_README_PATH = os.path.join(_HERE, "README.md")
if os.path.exists(_README_PATH):
    with open(_README_PATH, "r", encoding="utf-8") as fh:
        long_description = fh.read()
else:
    long_description = "Neuravex Native 3D Spatial Perception SDK"

setup(
    name="neuravex-spatial3d",
    version="0.4.0",
    author="ELANGKATHIR11",
    description="High-performance Native 3D Spatial Perception, LWH Bounding, Camera/LiDAR Sensor Fusion, DEM, and Volumetric Counting SDK",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ELANGKATHIR11/Neuravex",
    packages=["neuravex_spatial3d"],
    package_dir={"neuravex_spatial3d": "."},
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires=">=3.8",
    install_requires=[
        "neuravex>=0.4.0",
        "numpy>=1.22.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "scipy>=1.9.0",
        "opencv-python>=4.5.0",
        "Pillow>=8.0.0",
    ],
    extras_require={
        "cuda": ["torch>=2.0.0"],
        "dev": ["pytest>=7.0.0", "ruff>=0.1.0"],
    },
    entry_points={
        "console_scripts": [
            "neuravex-spatial3d=neuravex_spatial3d.cli:main",
        ],
    }
)
