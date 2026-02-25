"""
실시간 이상 탐지를 위한 RealTimeAnomalyDetector 클래스
1호기/3호기/4호기 모델에 최적화
"""
import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import json
from datetime import datetime, timezone, timedelta
from PIL import Image


class ConvAutoencoder(nn.Module):
    """
    Convolutional Autoencoder for 이상 탐지
    입력 크기: (batch, 3, 128, 128)
    """
    def __init__(self, latent_dim=128):
        super(ConvAutoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            # Input: (3, 128, 128)
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # (32, 64, 64)
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # (64, 32, 32)
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # (128, 16, 16)
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # (256, 8, 8)
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),  # (512, 4, 4)
            nn.BatchNorm2d(512),
            nn.ReLU(True),
        )
        
        # Latent space
        self.fc_encode = nn.Linear(512 * 4 * 4, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 512 * 4 * 4)
        
        # Decoder
        self.decoder = nn.Sequential(
            # Input: (512, 4, 4)
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),  # (256, 8, 8)
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # (128, 16, 16)
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # (64, 32, 32)
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # (32, 64, 64)
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),  # (3, 128, 128)
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Encode
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        z = self.fc_encode(x)
        
        # Decode
        x = self.fc_decode(z)
        x = x.view(x.size(0), 512, 4, 4)
        x = self.decoder(x)
        
        return x


class RealTimeAnomalyDetector:
    """
    실시간 이상 탐지 클래스
    1호기/3호기/4호기 모델 사용
    """
    def __init__(self, pth_path, video_path="", output_path="rt_output", fixed_device_num=None):
        self.pth_path = pth_path
        self.video_path = video_path
        self.base_output_path = output_path
        self.fixed_device_num = fixed_device_num
        
        # 호기별 폴더 설정
        if fixed_device_num is not None:
            hogi_folder = f"{fixed_device_num}hogi"
            self.output_path = os.path.join(output_path, hogi_folder)
        else:
            self.output_path = output_path
        
        # Device 설정
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 기본 설정
        self.roi = (0, 0, 100, 100)  # 기본 ROI (외부에서 설정 필요)
        self.threshold = 0.01  # 기본 임계값 (외부에서 설정 필요)
        
        # 출력 폴더 생성 (호기별 폴더 포함)
        os.makedirs(self.output_path, exist_ok=True)
        
        # 모델 로드
        self.load_model()
        
    def load_model(self):
        """모델 로드"""
        # 상대 경로를 절대 경로로 변환
        if not os.path.isabs(self.pth_path):
            # 현재 스크립트가 있는 디렉토리를 기준으로 절대 경로 생성
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.pth_path = os.path.join(script_dir, self.pth_path)
        
        print(f"[모델 로드] {self.pth_path}")
        
        # 체크포인트 로드
        checkpoint = torch.load(self.pth_path, map_location=self.device)
        
        # 모델 생성
        self.model = ConvAutoencoder(latent_dim=128).to(self.device)
        
        # 가중치 로드
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"  - 모델 로드 완료 (Device: {self.device})")
        if 'epoch' in checkpoint:
            print(f"  - Epoch: {checkpoint['epoch'] + 1}")
        if 'val_loss' in checkpoint:
            print(f"  - Val Loss: {checkpoint['val_loss']:.6f}")
    
    def preprocess_image(self, image, target_size=(128, 128)):
        """
        이미지 전처리
        
        Args:
            image: numpy array (H, W, C) BGR format
            target_size: 목표 크기
        
        Returns:
            tensor: (1, C, H, W) normalized
        """
        # BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # PIL Image로 변환
        image = Image.fromarray(image)
        
        # Resize
        image = image.resize(target_size, Image.LANCZOS)
        
        # Numpy array로 변환 및 정규화
        image = np.array(image, dtype=np.float32) / 255.0
        
        # (H, W, C) -> (C, H, W)
        image = np.transpose(image, (2, 0, 1))
        
        # Tensor로 변환 및 배치 차원 추가
        tensor = torch.from_numpy(image).unsqueeze(0).to(self.device)
        
        return tensor
    
    def detect_anomaly(self, frame, time_sec):
        """
        프레임에서 이상 탐지
        
        Args:
            frame: numpy array (H, W, C) BGR format
            time_sec: 경과 시간 (초)
        
        Returns:
            is_anomaly: 이상 여부
            error_score: 재구성 오차
            contours: 이상 영역 윤곽선 (빈 리스트)
        """
        # ROI 추출
        x1, y1, x2, y2 = self.roi
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return False, 0.0, []
        
        # 전처리
        roi_tensor = self.preprocess_image(roi, target_size=(128, 128))
        
        # 모델 추론
        with torch.no_grad():
            reconstructed = self.model(roi_tensor)
        
        # 재구성 오차 계산 (MSE)
        mse = torch.mean((roi_tensor - reconstructed) ** 2).item()
        
        # 이상 판정
        is_anomaly = mse > self.threshold
        
        return is_anomaly, mse, []
    
    def draw_visualization(self, frame, time_sec, is_anomaly, error_score, contours):
        """
        프레임에 시각화 추가
        
        Args:
            frame: 원본 프레임
            time_sec: 경과 시간
            is_anomaly: 이상 여부
            error_score: 재구성 오차
            contours: 윤곽선 (사용 안함)
        
        Returns:
            vis: 시각화된 프레임
        """
        vis = frame.copy()
        x1, y1, x2, y2 = self.roi
        
        # ROI 박스 색상 및 두께
        color = (0, 0, 255) if is_anomaly else (0, 255, 0)  # 빨강(이상) / 초록(정상)
        thickness = 3 if is_anomaly else 2
        
        # ROI 박스 그리기
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        
        # 상태 텍스트
        status = "ANOMALY" if is_anomaly else "Normal"
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # 텍스트 배경 (가독성 향상)
        cv2.putText(vis, f"Status: {status}", (x1, y1 - 40),
                    font, 0.7, color, 2)
        cv2.putText(vis, f"Error: {error_score:.6f}", (x1, y1 - 10),
                    font, 0.7, color, 2)
        cv2.putText(vis, f"Threshold: {self.threshold:.6f}", (x1, y1 + 20),
                    font, 0.5, (255, 255, 255), 1)
        
        # 시간 표시 (우측 상단)
        h, w = vis.shape[:2]
        cv2.putText(vis, f"Time: {time_sec:.1f}s", (w - 200, 30),
                    font, 0.7, (255, 255, 255), 2)
        
        return vis
    
    def create_ndjson_record(self, timestamp, device_num, is_anomaly, error_score=None):
        """
        NDJSON 레코드 생성
        
        Args:
            timestamp: 타임스탬프 문자열
            device_num: 장비 번호
            is_anomaly: 이상 여부
            error_score: 재구성 오차 (옵션)
        
        Returns:
            ndjson_string: JSON 문자열
        """
        # 호기별 번호 매핑: 1호기=0, 2호기=1, 3호기=2, 4호기=3
        num_mapping = {1: 0, 2: 1, 3: 2, 4: 3}
        mapped_num = num_mapping.get(device_num, device_num)
        
        record = {
            "ts": timestamp,
            "num": mapped_num,
            "anl": int(is_anomaly)  # boolean을 int로 변환 (0 또는 1)
        }
        
        return json.dumps(record, ensure_ascii=False, separators=(',', ':'))
    
    def get_current_timestamp(self, start_time, elapsed_seconds):
        """실제 현재 시간으로 타임스탬프 생성"""
        from datetime import timedelta
        current_time = start_time + timedelta(seconds=elapsed_seconds)
        return current_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    
    def process_video_realtime_format(self):
        """실제 실시간 형식으로 비디오 처리 - 4개 파일 생성"""
        import time
        from datetime import datetime, timezone, timedelta
        
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps
        
        start_time = datetime.now().replace()
        start_time = start_time.replace(tzinfo=timezone(timedelta(hours=9)))
        
        print(f"Video info: {width}x{height}, {fps}fps, {total_frames} frames, {duration:.1f}s")
        print(f"Start time: {start_time.strftime('%H:%M:%S')}")
        print(f"Output directory: {self.output_path}")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ndjson_filename = "rtsp_realtime.ndjson"  # 고정된 파일명
        log_filename = f"realtime_format_log_{timestamp}.txt"
        
        ndjson_path = os.path.join(self.output_path, ndjson_filename)
        log_path = os.path.join(self.output_path, log_filename)
        anomaly_video_filename = f"realtime_anomaly_only_{timestamp}.avi"  # XVID 코덱에 맞게 .avi
        full_video_filename    = f"realtime_full_analysis_{timestamp}.avi"    # XVID 코덱에 맞게 .avi

        anomaly_video_path = os.path.join(self.output_path, anomaly_video_filename)
        full_video_path    = os.path.join(self.output_path, full_video_filename)

        # 개선된 VideoWriter 초기화
        fourcc = cv2.VideoWriter_fourcc(*'XVID')  # XVID 코덱 - 더 안정적
        print(f"VideoWriter 초기화: {width}x{height}, FPS: 1.0")
        
        full_writer = cv2.VideoWriter(full_video_path, fourcc, 1.0, (width, height))
        if not full_writer.isOpened():
            print(f"❌ Full VideoWriter 초기화 실패: {full_video_path}")
            full_writer = None
        else:
            print(f"✅ Full VideoWriter 초기화 성공")
            
        anomaly_writer = cv2.VideoWriter(anomaly_video_path, fourcc, 1.0, (width, height))
        if not anomaly_writer.isOpened():
            print(f"❌ Anomaly VideoWriter 초기화 실패: {anomaly_video_path}")
            anomaly_writer = None
        else:
            print(f"✅ Anomaly VideoWriter 초기화 성공")

        total_processed = 0
        normal_count = 0
        abnormal_count = 0
        detection_data = []
        processing_times = []
        
        print(f"Starting REAL-TIME processing: {duration:.0f}s duration")
        
        with open(ndjson_path, 'w', encoding='utf-8') as ndjson_file, \
             open(log_path, 'w', encoding='utf-8') as log_file:
            
            log_file.write(f"REAL-TIME FORMAT Processing Log - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            log_file.write(f"Video: {self.video_path}\n")
            log_file.write(f"Total Duration: {duration:.1f}s, Frames: {total_frames}\n")
            log_file.write(f"Start Time: {start_time.strftime('%H:%M:%S')}\n")
            log_file.write(f"Output Directory: {self.output_path}\n")
            log_file.write("-" * 80 + "\n")
            log_file.flush()
            
            current_time = 0.0
            while current_time < duration:
                processing_start = time.time()
                
                frame_idx = int(current_time * fps)
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if not ret:
                    print(f"Failed to read frame at time {current_time:.1f}s (frame {frame_idx})")
                    break
                
                is_anomaly, error_score, contours = self.detect_anomaly(frame, current_time)
                device_num = self.fixed_device_num if self.fixed_device_num is not None else 1
                
                detection_data.append({
                    'time': current_time,
                    'detected': is_anomaly,
                    'device': device_num,
                    'score': error_score
                })
                
                current_timestamp = self.get_current_timestamp(start_time, current_time)
                
                ndjson_record = self.create_ndjson_record(current_timestamp, device_num, is_anomaly, error_score)
                ndjson_file.write(ndjson_record + '\n')
                ndjson_file.flush()
                
                vis_frame = self.draw_visualization(frame, current_time, is_anomaly, error_score, contours)

                # 전체 비디오에 프레임 저장 (에러 처리 추가)
                if full_writer is not None:
                    try:
                        for _ in range(max(1, int(fps))):
                            success = full_writer.write(vis_frame)
                            if not success:
                                print(f"⚠️ Full video 프레임 쓰기 실패")
                                break
                    except Exception as e:
                        print(f"❌ Full video 쓰기 오류: {e}")

                # 이상 탐지된 경우 별도 비디오에 저장
                if is_anomaly and anomaly_writer is not None:
                    try:
                        success = anomaly_writer.write(vis_frame)
                        if not success:
                            print(f"⚠️ Anomaly video 프레임 쓰기 실패")
                    except Exception as e:
                        print(f"❌ Anomaly video 쓰기 오류: {e}")

                total_processed += 1
                if is_anomaly:
                    abnormal_count += 1
                    print(f"ANOMALY at {current_time:.1f}s (Frame {frame_idx}) - Device {device_num}")
                else:
                    normal_count += 1
                
                processing_time = time.time() - processing_start
                processing_times.append(processing_time)
                
                log_message = f"Time: {current_time:6.1f}s | Device: {device_num} | Status: {'ANOMALY' if is_anomaly else 'NORMAL':7s} | Processing: {processing_time:.4f}s | Current Time: {current_timestamp}"
                print(log_message)
                log_file.write(log_message + '\n')
                log_file.flush()
                
                current_time += 1.0
                
                remaining_time = 1.0 - processing_time
                if remaining_time > 0:
                    time.sleep(remaining_time)
        
        cap.release()
        
        # VideoWriter 안전하게 해제
        if anomaly_writer is not None:
            try:
                anomaly_writer.release()
                print("✅ Anomaly VideoWriter 해제 완료")
            except Exception as e:
                print(f"❌ Anomaly VideoWriter 해제 오류: {e}")
                
        if full_writer is not None:
            try:
                full_writer.release()
                print("✅ Full VideoWriter 해제 완료")
            except Exception as e:
                print(f"❌ Full VideoWriter 해제 오류: {e}")

        avg_processing_time = sum(processing_times) / len(processing_times) if processing_times else 0
        min_processing_time = min(processing_times) if processing_times else 0
        max_processing_time = max(processing_times) if processing_times else 0
        
        with open(log_path, 'a', encoding='utf-8') as log_file:
            log_file.write(f"\n=== Final Statistics ===\n")
            log_file.write(f"Total Seconds Processed: {len(processing_times)}\n")
            log_file.write(f"Average Processing Time: {avg_processing_time:.4f}s\n")
            log_file.write(f"Min Processing Time: {min_processing_time:.4f}s\n")
            log_file.write(f"Max Processing Time: {max_processing_time:.4f}s\n")
            log_file.write(f"Total Processing Time: {sum(processing_times):.2f}s\n")
            log_file.write(f"Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        return {
            'total_processed': total_processed,
            'normal_count': normal_count,
            'abnormal_count': abnormal_count,
            'ndjson_path': ndjson_path,
            'log_path': log_path,
            'avg_processing_time': avg_processing_time,
            'anomaly_video_path': anomaly_video_path,
            'full_video_path': full_video_path,
        }


def get_model(latent_dim=128, device='cuda'):
    """
    모델 생성 함수 (호환성 유지)
    
    Args:
        latent_dim: 잠재 공간 차원
        device: 디바이스
    
    Returns:
        model: ConvAutoencoder 모델
    """
    model = ConvAutoencoder(latent_dim=latent_dim)
    model = model.to(device)
    return model


if __name__ == "__main__":
    # 테스트 코드
    print("RealTimeAnomalyDetector 클래스 로드 성공!")
    print("사용 방법:")
    print("  detector = RealTimeAnomalyDetector('model.pth')")
    print("  detector.roi = (x1, y1, x2, y2)")
    print("  detector.threshold = 0.01")
    print("  is_anomaly, error, contours = detector.detect_anomaly(frame, time_sec)")


