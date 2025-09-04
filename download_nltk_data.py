#!/usr/bin/env python3

import ssl
import nltk

# Create unverified HTTPS context for NLTK downloads
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download NLTK data
print("Downloading NLTK data packages...")

try:
    nltk.download('punkt')
    print("✓ Downloaded punkt")
except Exception as e:
    print(f"✗ Failed to download punkt: {e}")

try:
    nltk.download('stopwords')
    print("✓ Downloaded stopwords")
except Exception as e:
    print(f"✗ Failed to download stopwords: {e}")

try:
    nltk.download('wordnet')
    print("✓ Downloaded wordnet")
except Exception as e:
    print(f"✗ Failed to download wordnet: {e}")

try:
    nltk.download('vader_lexicon')
    print("✓ Downloaded vader_lexicon")
except Exception as e:
    print(f"✗ Failed to download vader_lexicon: {e}")

try:
    nltk.download('omw-1.4')
    print("✓ Downloaded omw-1.4")
except Exception as e:
    print(f"✗ Failed to download omw-1.4: {e}")

try:
    nltk.download('averaged_perceptron_tagger')
    print("✓ Downloaded averaged_perceptron_tagger")
except Exception as e:
    print(f"✗ Failed to download averaged_perceptron_tagger: {e}")

try:
    nltk.download('sentiwordnet')
    print("✓ Downloaded sentiwordnet")
except Exception as e:
    print(f"✗ Failed to download sentiwordnet: {e}")

print("\nNLTK data download completed!")