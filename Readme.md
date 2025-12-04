# Lightweight LLMs for Few-Shot Forecasting in Vehicular Ad-Hoc Networks (VANETs)

## Project Overview
This project implements lightweight Large Language Model architectures for real-time traffic forecasting, anomaly detection, and congestion control in Vehicular Ad-Hoc Networks [file:1]. The framework achieves 98.38% accuracy in task-incremental learning while maintaining computational efficiency suitable for edge deployment in vehicular environments [file:1].

## Authors
- **Satyam Sharma** (B22CS047)
- **Abhay Kashyap** (B22CS001)

## Key Features
- **Traffic Flow Forecasting**: MAE of 2.78 using DistilGPT2 with Temporal GRU [file:1]
- **Anomaly Detection**: 97.33% accuracy with hybrid LLM-LightGBM approach [file:1]
- **Congestion Control**: RMSE of 13.63 using U-Net architecture [file:1]
- **Unified Multi-Task Framework**: 98.38% accuracy across all tasks using DistilBERT [file:1]

## Architecture Components

### 1. Traffic Forecasting
- LLM Wrapper (DistilGPT2)
- Temporal GRU for time-series modeling
- Optional GCN for spatial relationships
- MLP Classifier

### 2. Anomaly Detection
- Hybrid architecture combining LLM feature extraction with LightGBM
- Trained on NGSIM dataset (15% sampling)

### 3. Congestion Control
- U-Net based encoder-decoder architecture
- Deep convolutional blocks for spatial feature extraction
- Trained on TaxiBJ dataset (15% + K-shot examples)

### 4. Task-Incremental Learning
- Common DistilBERT backbone
- Task-specific heads for each forecasting task
- Feature concatenation from multiple datasets

## Datasets
- **METR-LA**: Traffic sensor data from Los Angeles highways (15% + K-shot) [file:1]
- **NGSIM**: Next Generation Simulation vehicle trajectory data (15%) [file:1]
- **TaxiBJ**: Beijing citywide traffic flow data (15% to 100%) [file:1]

## Results

| Task | Metric | Performance |
|------|--------|-------------|
| Traffic Forecasting | MAE | 2.78 |
| Anomaly Detection | Accuracy | 97.33% |
| Congestion Control | Test RMSE | 13.63 |
| Unified Multi-Task | Accuracy | 98.38% |
| Unified Multi-Task | F1-Score | 0.9837 |

## Google Colab Notebooks
- [Traffic Forecasting](https://colab.research.google.com/drive/1pUXL394n8MTzOf6khY7EnkwPOqi2bQdi?usp=sharing) [file:2]
- [Anomaly Detection](https://colab.research.google.com/drive/1_3fWR5E-xmVw2Lbd9-VFi_CteAAObypk?usp=sharing) [file:2]
- [Congestion Control](https://colab.research.google.com/drive/1r1-IvOP7YcXEXYvbJU93L13liFIAb5C6?usp=sharing) [file:2]
- [Unified LLM Model](https://colab.research.google.com/drive/1QpvTxl6yL17-Qtog7jUeRCwtidMtH1jd?usp=sharing) [file:2]

## Installation
pip install torch transformers lightgbm numpy pandas scikit-learn

## Usage
Refer to individual Colab notebooks for detailed implementation and execution instructions.

## Future Work
- Real-time deployment on vehicular hardware
- Federated learning across multiple vehicles
- Continuous learning mechanisms
- Model compression through quantization
- Multi-modal integration (camera, LiDAR, GPS)

## References
1. Y. Chen et al., "VegaEdge: Edge AI for Anomaly Detection in Vehicular Networks," IEEE Trans. Vehic. Tech., 2023
2. T. Li et al., "Traffic Flow Prediction with Deep Learning: A Survey," IEEE Trans. Intell. Transport. Syst., 2022
3. V. Sanh et al., "DistilBERT, a distilled version of BERT," arXiv:1910.01108, 2019


