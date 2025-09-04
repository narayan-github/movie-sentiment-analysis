from setuptools import setup, find_packages

setup(
    name="movie-sentiment-analysis",
    version="1.0.0",
    description="Sentiment Analysis on Movie Reviews using NLTK",
    packages=find_packages(),
    install_requires=[
        "nltk==3.8.1",
        "scikit-learn==1.3.0",
        "pandas==2.0.3",
        "numpy==1.24.3",
        "matplotlib==3.7.2",
        "seaborn==0.12.2",
        "wordcloud==1.9.2",
        "textblob==0.17.1"
    ],
    python_requires=">=3.8",
)