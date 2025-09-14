# 🎤 Speech Analytics Platform
*Advanced AI-powered speech analysis for customer service optimization and emotional intelligence insights*

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active%20Development-orange.svg)

---

## 🌟 Overview

The **Speech Analytics Platform** is a comprehensive suite of tools designed to extract meaningful insights from audio conversations. Built with state-of-the-art machine learning models, this platform enables businesses to understand customer emotions, analyze conversation patterns, and optimize service quality through data-driven approaches.

### ✨ What Makes This Platform Special?

- **Real-time Emotion Detection**: Advanced neural networks identify 7+ emotional states
- **Multi-Speaker Intelligence**: Sophisticated diarization separates and analyzes individual speakers
- **Conversation Flow Analysis**: Track emotional journeys throughout entire interactions
- **Synthetic Voice Detection**: Filter out automated responses for pure human insight
- **Visual Analytics Dashboard**: Beautiful, interactive charts and trend analysis

---

## 🚀 Key Features

### Core Analytics Capabilities

| Feature | Description | Status |
|---------|-------------|--------|
| **Channel Separation** | Split stereo audio into individual speaker channels | ✅ Complete |
| **Voice Activity Detection** | Identify speech segments and silence periods | ✅ Complete |
| **Synthetic Voice Removal** | Filter out automated/bot responses | ✅ Complete |
| **Emotion Recognition** | 7-category emotion classification with confidence scores | ✅ Complete |
| **Speaker Diarization** | "Who spoke when" with timestamp precision | ✅ Complete |
| **Waiting Time Analysis** | Calculate customer wait times and service delays | ✅ Complete |
| **Trend Visualization** | Interactive emotion journey mapping | ✅ Complete |

### Advanced Analytics

| Metric | Description | Output Format |
|--------|-------------|---------------|
| **Emotion Scores** | Numerical happiness/satisfaction ratings (1-10) | JSON, CSV |
| **Conversation Flow** | Positive/Neutral/Negative progression tracking | Time-series plots |
| **Speaker Statistics** | Talk time, interruption patterns, engagement levels | Statistical reports |
| **Quality Indicators** | Service quality metrics and recommendations | Dashboard visualizations |

---

## 🎯 Use Cases & Applications

### Business Intelligence
- **Customer Service Optimization**: Identify pain points and improve agent training
- **Quality Assurance**: Automated call scoring and compliance monitoring
- **Customer Satisfaction**: Real-time emotion tracking for service improvement
- **Sales Performance**: Analyze successful conversation patterns

### Research & Development
- **Human-Computer Interaction**: Study natural conversation patterns
- **Psychological Research**: Emotion pattern analysis in controlled environments
- **Product Development**: User experience feedback through voice analysis
- **Market Research**: Sentiment analysis for product launches

---

## 🛠️ Quick Start Guide

### Prerequisites

```bash
# System Requirements
Python 3.8+
FFmpeg (for audio processing)
4GB+ RAM recommended
CUDA-compatible GPU (optional, for faster processing)
```

### Installation

```bash
# Clone the repository
git clone https://github.com/vishnu-thirumurugan/Speech-Analytics-Platform.git
cd Speech-Analytics-Platform

# Install dependencies
pip install -r requirements.txt

# Install additional audio libraries
sudo apt-get install ffmpeg  # Ubuntu/Debian
# or
brew install ffmpeg  # macOS
```

### Basic Usage

```bash
# 1. Prepare your audio file
python 01_split_audio_channels.py --input conversation.wav

# 2. Detect voice activity
python 02_voice_activity_detection.py --input processed_audio/

# 3. Remove synthetic voices
python 03_remove-synthetic-voice.py --input voice_segments/

# 4. Analyze emotions and generate insights
python 05_plots_customer_emotions_trend.py --input clean_audio/
```

### Demo Workflow

```bash
# Complete pipeline example
./run_full_analysis.sh sample_conversation.wav

# Output: Comprehensive analysis report with:
# - Emotion timeline graphs
# - Speaker statistics
# - Quality metrics dashboard
# - Actionable recommendations
```

---

## 📊 Sample Outputs

### Emotion Analysis Dashboard
- **Timeline Visualization**: Real-time emotion progression
- **Heatmap Analysis**: Conversation hotspots and critical moments
- **Comparative Analytics**: Before/after service improvements
- **Predictive Insights**: Customer satisfaction forecasting

### Generated Reports
- **Detailed CSV exports** for further analysis
- **Interactive HTML dashboards**
- **High-resolution plot images**
- **JSON APIs** for integration with existing systems

---

## 🔐 Important: Hugging Face Token Requirements

### 🚨 Authentication Notice

This platform utilizes advanced pre-trained models from Hugging Face Hub. You will need a Hugging Face account and access token to use the emotion recognition features.

> ⚠️ **SECURITY NOTICE FOR BEGINNERS**: 
> 
> **This repository contains hardcoded Hugging Face (HF) tokens in the source code as examples for educational purposes and beginner understanding only. This is NOT a security best practice.**
> 
> **For production use or when sharing your code publicly, you MUST:**
> - Replace hardcoded tokens with your personal Hugging Face token
> - Use environment variables or secure configuration files
> - Never commit sensitive tokens to public repositories
> - Consider using token rotation and access controls

#### Setup Instructions:

1. **Create Account**: Sign up at [huggingface.co](https://huggingface.co/)
2. **Generate Token**: Go to Settings → Access Tokens → New Token
3. **Configure Environment**:

```bash
# Method 1: Environment variable (RECOMMENDED)
export HUGGINGFACE_HUB_TOKEN="your_token_here"

# Method 2: Login via CLI
huggingface-cli login

# Method 3: Programmatic setup (for development only)
from huggingface_hub import login
login(token="your_token_here")
```

#### Required Model Access:
- **Primary Model**: 3loi/SER-Odyssey-Baseline-WavLM-Categorical-Attributes
- **License**: Check model card for usage terms
- **Performance**: GPU recommended for real-time processing

#### Troubleshooting:
- **401 Unauthorized**: Verify token permissions
- **Model Not Found**: Ensure model access is granted
- **Rate Limiting**: Consider Hugging Face Pro for higher limits

---

## 📁 Project Structure

```
Speech-Analytics-Platform/
├── 01_split_audio_channels.py       # Audio preprocessing
├── 02_voice_activity_detection.py   # Speech segment extraction
├── 03_remove-synthetic-voice.py     # Artificial voice filtering
├── 04_waiting_time_analysis.py      # Service delay calculations
├── 05_plots_customer_emotions_trend.py  # Main emotion analysis
├── audio_concatenation.py           # Audio utilities
├── happiness-trend.py               # Specific happiness tracking
├── speaker_diarization_functions.py # Speaker identification
├── speaker_labelling.py             # Speaker role assignment
├── audio-characteristics/           # Audio feature extraction
├── speech-emotion/                  # Emotion model utilities
└── README.md                        # This file
```

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Development installation
pip install -e .
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Code formatting
black .
flake8 .
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 📬 Contact & Support

- **Developer**: Vishnu Thirumurugan
- **GitHub**: [@vishnu-thirumurugan](https://github.com/vishnu-thirumurugan)
- **Issues**: [GitHub Issues](https://github.com/vishnu-thirumurugan/Speech-Analytics-Platform/issues)
- **Discussions**: [GitHub Discussions](https://github.com/vishnu-thirumurugan/Speech-Analytics-Platform/discussions)

---

## 🌟 Acknowledgments

- **Hugging Face** for providing state-of-the-art transformer models
- **PyTorch** and **TensorFlow** communities for ML framework support
- **Librosa** team for excellent audio processing capabilities
- **Matplotlib/Seaborn** for beautiful data visualization tools

---

<div align="center">

**Built with ❤️ for better human-computer interaction**

*Star this repository if you find it useful!* ⭐

</div>
