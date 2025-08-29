from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="heart-attack-prediction",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A machine learning project for heart attack prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/heart-attack-prediction",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "heart-predict=src.predict:main",
            "heart-train=src.model_training:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["data/*.csv"],
    },
    keywords="machine-learning, healthcare, heart-disease, prediction, medical-ai",
    project_urls={
        "Bug Reports": "https://github.com/your-username/heart-attack-prediction/issues",
        "Source": "https://github.com/your-username/heart-attack-prediction",
    },
)
