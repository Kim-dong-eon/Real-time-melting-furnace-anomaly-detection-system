# 🚨 Melting Furnace Real-Time Anomaly Detection System  
### Conv Autoencoder · PyTorch · OpenCV · FastAPI

> 오토인코더 기반 재구성 오차(Reconstruction Error)를 활용하여  
> 용강 제조 공정 영상을 실시간 분석하고 이상 상황을 자동 감지하는  
> 멀티 카메라 기반 AI 안전 모니터링 시스템

---

## 📌 Project Overview

용강 제조 공정은 고온·고위험 환경으로, 이상 상황이 짧은 시간 안에 급격히 발생할 수 있습니다.  
본 시스템은 IP 카메라(RTSP) 기반 영상 데이터를 실시간으로 수집하고, ROI 중심 분석과 오토인코더 기반 이상 탐지를 통해 제조 공정의 안전성을 실시간으로 모니터링합니다.

### 주요 기능

- 🔴 실시간 이상 탐지 (Autoencoder 기반)
- 📹 멀티 카메라 동시 모니터링 (1호기, 3호기, 4호기)
- 🎯 ROI(관심영역) 기반 분석
- 🌐 RTSP 스트리밍 영상 수신
- 🔄 네트워크 오류 시 자동 재연결
- 📡 FastAPI 기반 실시간 데이터 스트리밍
- 📊 NDJSON 로그 저장 및 외부 시스템 연동

---

# 🧠 Core Detection Logic

Autoencoder는 정상 상태 영상 패턴을 복원하도록 학습됩니다.

- ✅ 정상 상태 → 재구성 오차 낮음  
- 🚨 이상 상태 → 재구성 오차 증가 → Threshold 초과 시 이상 판정  

즉, 복원 오차 기반 비지도 이상 탐지 시스템입니다.

---


# 📂 Project Structure

melting-furnace-anomaly-detection/  
├── README.md  
├── 사용설명서.md  
├── pipe.md  
├── process.py                  # 이상 탐지 엔진  
├── rt_detect.py                # RTSP 처리 + FastAPI 서버  
├── 1hogi_autoencoder_model.pth  
├── 3hogi_autoencoder_model.pth  
├── 4hogi_autoencoder_model.pth  
└── rt_output/  
  ├── 1hogi/  
  ├── 3hogi/  
  ├── 4hogi/  
  └── rtsp_realtime.ndjson  

---

# 🔧 주요 컴포넌트

## 1️⃣ process.py — Anomaly Detection Engine

### RealTimeAnomalyDetector

- ROI 추출
- 이미지 리사이징 및 정규화
- Autoencoder 추론
- Reconstruction Error 계산
- Threshold 기반 이상 판정
- 결과 시각화 및 저장

### ConvAutoencoder

- 경량 CNN Encoder/Decoder 구조
- 실시간 추론 최적화 설계

---

## 2️⃣ rt_detect.py — Real-Time Multi-Stream Processing

- 멀티 RTSP 스트림 동시 처리
- 각 호기별 독립 모델 적용
- 멀티스레딩 기반 병렬 처리
- 자동 재연결 로직
- FastAPI 기반 실시간 NDJSON 스트리밍

---

# 👨‍💻 My Role

- Autoencoder 재구성 오차 기반 이상 판정 로직 설계  
- 호기별 Threshold 튜닝 전략 수립  

수행자 [김동언] - 직접하기 보단 조언과 autoencoder 구조에 대해서 많이 다룸  
