import os, cv2, time, threading, queue, json
# import pymysql  # DB 사용 시 주석 해제
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import uvicorn
from process import RealTimeAnomalyDetector

# ===============================
# 기본 설정
# ===============================
# ===============================
# RTSP 스트림 설정
# 실제 사용 시 아래 설정을 실제 환경에 맞게 변경하세요
# ===============================

# ⚠️ 중요: 실제 카메라 사용 시 반드시 아래 값들을 실제 정보로 변경하세요
# - your_username: 실제 카메라 사용자명
# - your_password: 실제 카메라 비밀번호  
# - your_camera_ip: 실제 카메라 IP 주소
# - stream_path: 실제 스트림 경로 (카메라 모델에 따라 다름)
# - enabled: False → True로 변경하여 활성화

STREAMS = [
    {
        "url": "rtsp://your_username:your_password@your_camera_ip:554/stream_path",
        "roi": (1650, 875, 2200, 1200),  # 1호기 - 4K, 550×325
        "tag": "1호기",
        "num": 1,
        "resolution": "4K",
        "model_path": "1hogi_autoencoder_model.pth",
        "threshold": 0.03,  # 1호기 임계값
        "enabled": False,  # 실제 카메라 연결 시 True로 변경
    },
    {
        "url": "rtsp://your_username:your_password@your_camera_ip:555/stream_path",
        "roi": (1620, 500, 1820, 680),  # 3호기 - FHD, 200×180
        "tag": "3호기",
        "num": 3,
        "resolution": "FHD",
        "model_path": "3hogi_autoencoder_model.pth",
        "threshold": 0.035,  # 3호기 임계값
        "enabled": False,  # 실제 카메라 연결 시 True로 변경
    },
    {
        "url": "rtsp://your_username:your_password@your_camera_ip:556/stream_path",
        "roi": (1175, 480, 1435, 650),  # 4호기 - FHD, 260×170
        "tag": "4호기",
        "num": 4,
        "resolution": "FHD",
        "model_path": "4hogi_autoencoder_model.pth",
        "threshold": 0.03,  # 4호기 임계값
        "enabled": False,  # 실제 카메라 연결 시 True로 변경
    },
]

OUTPUT_DIR = "rt_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

KST = timezone(timedelta(hours=9))
NDJSON_PATH = os.path.join(OUTPUT_DIR, "rtsp_realtime.ndjson")
NDJSON_LOCK = threading.Lock()  # 공유 NDJSON 파일에 동시 접근 제어

# ===============================
# DB 연결 설정 (주석 처리)
# ===============================
# DB_CONFIG = {
#     "host": "localhost",
#     "port": 3306,
#     "user": "root",
#     "password": "password",
#     "database": "anomaly_db",
#     "charset": "utf8mb4",
# }

# def insert_to_db(ts, num, anl):
#     try:
#         conn = pymysql.connect(**DB_CONFIG)
#         with conn.cursor() as cur:
#             sql = """
#             INSERT INTO anomaly_log (ts, num, anl, created_at, created_by)
#             VALUES (%s, %s, %s, CURRENT_TIMESTAMP(3), 'generator')
#             """
#             cur.execute(sql, (ts, num, anl))
#             conn.commit()
#         conn.close()
#         print(f"[DB] inserted → ts={ts}, num={num}, anl={anl}")
#     except Exception as e:
#         print(f"[DB ERROR] {e}")

# ===============================
# FastAPI NDJSON Streaming
# ===============================
app = FastAPI()

def stream_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        f.seek(0, 2)
        while True:
            line = f.readline()
            if not line:
                time.sleep(1)
                continue
            yield line

@app.get("/stream")
def stream():
    return StreamingResponse(stream_file(NDJSON_PATH), media_type="application/x-ndjson")

# ===============================
# RTSP 처리 함수
# ===============================
def open_cap(url):
    """RTSP 연결을 안정적으로 열기"""
    print(f"RTSP 연결 시도: {url}")
    
    # FFmpeg 백엔드로 연결
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    
    # 연결 설정 최적화
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 버퍼 크기 최소화
        cap.set(cv2.CAP_PROP_FPS, 30)        # FPS 설정
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)   # 해상도 설정
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    except Exception as e:
        print(f"RTSP 설정 오류: {e}")
    
    # 연결 대기 (최대 5초)
    t0 = time.time()
    while not cap.isOpened() and time.time() - t0 < 5.0:
        time.sleep(0.1)
    
    if cap.isOpened():
        print(f"✅ RTSP 연결 성공")
        return cap
    else:
        print(f"❌ RTSP 연결 실패")
        return None

def worker_stream(stream_cfg, frame_queue, stop_event):
    url = stream_cfg["url"]
    roi = stream_cfg["roi"]
    tag = stream_cfg.get("tag", "cam")
    model_path = stream_cfg.get("model_path", "")  # 호기별 모델 경로
    threshold = stream_cfg.get("threshold", 0.01)  # 호기별 임계값
    device_num = stream_cfg.get("num", 1)
    enabled = stream_cfg.get("enabled", True)  # 비활성화 여부
    
    # 비활성화된 호기는 처리하지 않음
    if not enabled:
        print(f"[{tag}] ⏭️ 스킵: 비활성화된 호기")
        return

    detector = RealTimeAnomalyDetector(model_path, video_path="", output_path=OUTPUT_DIR, fixed_device_num=device_num)
    detector.roi = roi
    detector.threshold = threshold  # 호기별 임계값 설정

    # 호기별 폴더 설정
    hogi_folder = f"{device_num}hogi"
    hogi_output_dir = os.path.join(OUTPUT_DIR, hogi_folder)
    os.makedirs(hogi_output_dir, exist_ok=True)
    
    # 파일 생성 설정 (호기별 폴더에 저장)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ndjson_filename = "rtsp_realtime.ndjson"  # 고정된 파일명
    log_filename = f"realtime_format_log_{timestamp}.txt"
    anomaly_video_filename = f"realtime_anomaly_only_{timestamp}.avi"  # XVID 코덱에 맞게 .avi
    full_video_filename = f"realtime_full_analysis_{timestamp}.avi"    # XVID 코덱에 맞게 .avi
    
    # NDJSON은 rt_output 폴더에 단일 파일로 저장 (모든 호기 공유)
    ndjson_path = os.path.join(OUTPUT_DIR, ndjson_filename)
    log_path = os.path.join(hogi_output_dir, log_filename)
    anomaly_video_path = os.path.join(hogi_output_dir, anomaly_video_filename)
    full_video_path = os.path.join(hogi_output_dir, full_video_filename)

    # 비디오 라이터 초기화 (개선된 에러 처리)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # XVID 코덱 - 더 안정적
    full_writer = None
    anomaly_writer = None
    video_initialized = False
    
    # 비디오 저장 비활성화 옵션 (문제가 계속되면 True로 설정)
    DISABLE_VIDEO_SAVE = False  # True로 설정하면 비디오 저장 비활성화
    
    ndjson_file = open(ndjson_path, "a", encoding="utf-8")
    log_file = open(log_path, "w", encoding="utf-8")
    
    # 로그 헤더 작성
    log_file.write(f"REAL-TIME FORMAT Processing Log - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    log_file.write(f"RTSP Stream: {url}\n")
    log_file.write(f"Device: {device_num} ({tag})\n")
    log_file.write(f"ROI: {roi}\n")
    log_file.write(f"Threshold: {threshold}\n")
    log_file.write(f"Output Directory: {hogi_output_dir}\n")
    log_file.write(f"Hogi Folder: {hogi_folder}\n")
    if DISABLE_VIDEO_SAVE:
        log_file.write(f"⚠️ VIDEO SAVE DISABLED - Only NDJSON and Log files will be created\n")
    log_file.write("-" * 80 + "\n")
    log_file.flush()

    next_emit_ts = time.time()
    emit_interval = 1.0
    t0_wall = time.time()
    cap = None
    frame_count = 0
    anomaly_count = 0
    normal_count = 0

    try:
        while not stop_event.is_set():
            if cap is None:
                print(f"[{tag}] TRY open: {url}")
                cap = open_cap(url)
                if cap is None:
                    print(f"[{tag}] FAIL open; retry in 1s")
                    time.sleep(1)
                    continue

                last_frame_time = time.time()
                next_emit_ts = time.time()

            ok, frame = cap.read()
            now = time.time()

            if ok and frame is not None and frame.size > 0:
                # 프레임 유효성 검사 추가
                if frame.shape[0] == 0 or frame.shape[1] == 0:
                    print(f"[{tag}] WARN: 빈 프레임 감지, 건너뜀")
                    continue
                last_frame_time = now
                frame_count += 1

                # 비디오 라이터 초기화 (첫 프레임에서) - 개선된 에러 처리
                if not video_initialized:
                    height, width = frame.shape[:2]
                    print(f"[{tag}] VideoWriter 초기화 시도: {width}x{height}")
                    
                    # 전체 비디오 라이터 (해상도 검증 추가)
                    if width > 0 and height > 0:
                        full_writer = cv2.VideoWriter(full_video_path, fourcc, 1.0, (width, height))
                        if not full_writer.isOpened():
                            print(f"❌ [{tag}] Full VideoWriter 초기화 실패: {full_video_path}")
                            print(f"   - 해상도: {width}x{height}, FPS: 1.0, 코덱: XVID")
                            full_writer = None
                        else:
                            print(f"✅ [{tag}] Full VideoWriter 초기화 성공")
                            print(f"   - 파일: {full_video_path}")
                            print(f"   - 해상도: {width}x{height}, FPS: 1.0, 코덱: XVID")
                    else:
                        print(f"❌ [{tag}] 유효하지 않은 프레임 크기: {width}x{height}")
                        full_writer = None
                    
                    # 이상 비디오 라이터 (해상도 검증 추가)
                    if width > 0 and height > 0:
                        anomaly_writer = cv2.VideoWriter(anomaly_video_path, fourcc, 1.0, (width, height))
                        if not anomaly_writer.isOpened():
                            print(f"❌ [{tag}] Anomaly VideoWriter 초기화 실패: {anomaly_video_path}")
                            print(f"   - 해상도: {width}x{height}, FPS: 1.0, 코덱: XVID")
                            anomaly_writer = None
                        else:
                            print(f"✅ [{tag}] Anomaly VideoWriter 초기화 성공")
                            print(f"   - 파일: {anomaly_video_path}")
                            print(f"   - 해상도: {width}x{height}, FPS: 1.0, 코덱: XVID")
                    else:
                        print(f"❌ [{tag}] Anomaly VideoWriter - 유효하지 않은 프레임 크기: {width}x{height}")
                        anomaly_writer = None
                    
                    video_initialized = True

                if now >= next_emit_ts:
                    elapsed_seconds = now - t0_wall
                    is_anomaly, error_score, contours = detector.detect_anomaly(frame, elapsed_seconds)

                    # ✅ 올바른 시간 처리 (KST 기준 현재시간)
                    current_timestamp = datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

                    record = detector.create_ndjson_record(current_timestamp, device_num, is_anomaly, error_score)

                    # NDJSON 파일 저장 (Thread-safe)
                    with NDJSON_LOCK:
                        ndjson_file.write(record + '\n')
                        ndjson_file.flush()

                    # 통계 업데이트
                    if is_anomaly:
                        anomaly_count += 1
                    else:
                        normal_count += 1

                    # 로그 기록
                    log_message = f"Time: {elapsed_seconds:6.1f}s | Device: {device_num} | Status: {'ANOMALY' if is_anomaly else 'NORMAL':7s} | Error: {error_score:.6f} | Current Time: {current_timestamp}"
                    log_file.write(log_message + '\n')
                    log_file.flush()

                    vis = detector.draw_visualization(frame, elapsed_seconds, is_anomaly, error_score, contours)
                    
                    # 프레임 유효성 검사
                    if vis is None or vis.size == 0:
                        print(f"[{tag}] WARN: 시각화 프레임이 유효하지 않음, 건너뜀")
                        continue
                    
                    # 전체 비디오에 프레임 저장 (에러 처리 추가)
                    if not DISABLE_VIDEO_SAVE and full_writer is not None:
                        try:
                            # 프레임 크기 확인
                            vis_height, vis_width = vis.shape[:2]
                            
                            # 프레임 쓰기 시도 (조용히 실패 허용)
                            if vis.shape[0] > 0 and vis.shape[1] > 0:
                                success = full_writer.write(vis)
                                # 실패해도 경고 메시지 출력하지 않음 (너무 많은 로그 방지)
                                if not success and frame_count % 10 == 0:  # 10프레임마다 한 번만 경고
                                    print(f"⚠️ [{tag}] Full video 프레임 쓰기 실패 (프레임 {frame_count})")
                                    # VideoWriter 상태 재확인
                                    if not full_writer.isOpened():
                                        print(f"   - VideoWriter가 닫혔습니다!")
                                        full_writer = None
                            else:
                                print(f"[{tag}] WARN: 유효하지 않은 프레임 크기: {vis.shape}")
                        except Exception as e:
                            print(f"❌ [{tag}] Full video 쓰기 오류: {e}")
                            print(f"   - 프레임 크기: {vis.shape}")
                            print(f"   - 파일: {full_video_path}")
                    
                    # 이상 탐지된 경우 별도 비디오에 저장
                    if not DISABLE_VIDEO_SAVE and is_anomaly and anomaly_writer is not None:
                        try:
                            # 프레임 크기 확인
                            vis_height, vis_width = vis.shape[:2]
                            
                            # 프레임 쓰기 시도 (조용히 실패 허용)
                            if vis.shape[0] > 0 and vis.shape[1] > 0:
                                success = anomaly_writer.write(vis)
                                # 실패해도 경고 메시지 출력하지 않음 (너무 많은 로그 방지)
                                if not success and frame_count % 10 == 0:  # 10프레임마다 한 번만 경고
                                    print(f"⚠️ [{tag}] Anomaly video 프레임 쓰기 실패 (프레임 {frame_count})")
                                    # VideoWriter 상태 재확인
                                    if not anomaly_writer.isOpened():
                                        print(f"   - Anomaly VideoWriter가 닫혔습니다!")
                                        anomaly_writer = None
                            else:
                                print(f"[{tag}] WARN: Anomaly video - 유효하지 않은 프레임 크기: {vis.shape}")
                        except Exception as e:
                            print(f"❌ [{tag}] Anomaly video 쓰기 오류: {e}")
                            print(f"   - 프레임 크기: {vis.shape}")
                    
                    if not frame_queue.empty():
                        try: frame_queue.get_nowait()
                        except: pass
                    frame_queue.put(vis, block=False)

                    print(f"[{tag}] EMIT {current_timestamp} status={'ANOMALY' if is_anomaly else 'Normal'}")
                    next_emit_ts += emit_interval

            else:
                if now - last_frame_time > 5:
                    print(f"[{tag}] WARN read timeout → reconnect")
                    cap.release(); cap = None
                    time.sleep(1)

    except Exception as e:
        print(f"[{tag}] ERROR: {e}")
    finally:
        # 파일 정리
        ndjson_file.close()
        log_file.close()
        
        # VideoWriter 안전하게 해제
        if full_writer is not None:
            try:
                full_writer.release()
                print(f"✅ [{tag}] Full VideoWriter 해제 완료")
            except Exception as e:
                print(f"❌ [{tag}] Full VideoWriter 해제 오류: {e}")
            finally:
                full_writer = None
                
        if anomaly_writer is not None:
            try:
                anomaly_writer.release()
                print(f"✅ [{tag}] Anomaly VideoWriter 해제 완료")
            except Exception as e:
                print(f"❌ [{tag}] Anomaly VideoWriter 해제 오류: {e}")
            finally:
                anomaly_writer = None
        if cap: 
            cap.release()
            
        # 최종 통계 로그에 기록
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n=== Final Statistics ===\n")
            f.write(f"Total Frames Processed: {frame_count}\n")
            f.write(f"Normal Frames: {normal_count} ({normal_count/max(frame_count,1)*100:.1f}%)\n")
            f.write(f"Anomaly Frames: {anomaly_count} ({anomaly_count/max(frame_count,1)*100:.1f}%)\n")
            f.write(f"Processing completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        print(f"[{tag}] worker stopped.")
        print(f"[{tag}] Files created in {hogi_folder} folder:")
        print(f"  - NDJSON: {ndjson_path}")
        print(f"  - Log: {log_path}")
        print(f"  - Full Video: {full_video_path}")
        print(f"  - Anomaly Video: {anomaly_video_path}")

# ===============================
# RTSP 모니터 메인
# ===============================
def run_rtsp_monitor():
    win_names = [f"RTSP Monitor - Unit {s['num']}" for s in STREAMS]
    for wn in win_names:
        cv2.namedWindow(wn, cv2.WINDOW_NORMAL)

    queues = [queue.Queue(maxsize=1) for _ in STREAMS]
    stop_event = threading.Event()
    threads = []

    for s, q in zip(STREAMS, queues):
        t = threading.Thread(target=worker_stream, args=(s, q, stop_event), daemon=True)
        t.start()
        threads.append(t)

    try:
        while True:
            for wn, q in zip(win_names, queues):
                if not q.empty():
                    try:
                        frame = q.get_nowait()
                        cv2.imshow(wn, frame)
                    except queue.Empty:
                        pass
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                print("[MAIN] ESC pressed → stop all")
                break
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=2)
        cv2.destroyAllWindows()
        print("[MAIN] all stopped.")

# ===============================
# 비디오 파일 처리 함수
# ===============================
def process_video_file():
    """비디오 파일을 처리하여 4개 파일 생성"""
    print("\n=== 비디오 파일 처리 모드 ===")
    
    # 비디오 파일 경로 입력
    video_path = input("비디오 파일 경로를 입력하세요 (예: test_video.mp4): ").strip()
    if not video_path or not os.path.exists(video_path):
        print("❌ 비디오 파일을 찾을 수 없습니다.")
        return
    
    # 출력 경로 설정
    output_path = r"C:\Users\bigdata01\Desktop\py\용탕자료\output"
    os.makedirs(output_path, exist_ok=True)
    
    print(f"📁 출력 경로: {output_path}")
    
    # 호기 선택
    print("\n호기를 선택하세요:")
    print("1. 1호기 (4K, ROI: 1650,875,2200,1200)")
    print("2. 3호기 (FHD, ROI: 1620,500,1820,680)")
    print("3. 4호기 (FHD, ROI: 1175,480,1435,650)")
    
    choice = input("선택 (1-3): ").strip()
    
    if choice == "1":
        model_path = r"C:\Users\bigdata01\Desktop\py\fwemodel\1hogi\models\autoencoder_model.pth"
        roi = (1650, 875, 2200, 1200)
        threshold = 0.0075
        device_num = 1
    elif choice == "2":
        model_path = r"C:\Users\bigdata01\Desktop\py\fwemodel\3hogi\models\autoencoder_model.pth"
        roi = (1620, 500, 1820, 680)
        threshold = 0.009
        device_num = 3
    elif choice == "3":
        model_path = r"C:\Users\bigdata01\Desktop\py\fwemodel\4호기_autoencoder_model.pth"
        roi = (1175, 480, 1435, 650)
        threshold = 0.011
        device_num = 4
    else:
        print("❌ 잘못된 선택입니다.")
        return
    
    print(f"🔧 설정: 호기 {device_num}, 임계값 {threshold}")
    
    try:
        # 감지기 생성
        detector = RealTimeAnomalyDetector(
            pth_path=model_path,
            video_path=video_path,
            output_path=output_path,
            fixed_device_num=device_num
        )
        detector.roi = roi
        detector.threshold = threshold
        
        print("🚀 비디오 처리 시작...")
        
        # 실시간 형식으로 처리
        stats = detector.process_video_realtime_format()
        
        print(f"\n✅ 처리 완료!")
        print(f"📊 총 처리 시간: {stats['total_processed']}초")
        print(f"✅ 정상: {stats['normal_count']} ({stats['normal_count']/stats['total_processed']*100:.1f}%)")
        print(f"⚠️  이상: {stats['abnormal_count']} ({stats['abnormal_count']/stats['total_processed']*100:.1f}%)")
        
        print(f"\n📁 생성된 파일들:")
        print(f"📄 NDJSON 데이터: {stats['ndjson_path']}")
        print(f"📝 처리 로그: {stats['log_path']}")
        print(f"🎬 이상 비디오: {stats['anomaly_video_path']}")
        print(f"🎥 전체 분석 비디오: {stats['full_video_path']}")
        
    except Exception as e:
        print(f"❌ 오류 발생: {e}")

# ===============================
# 메인 실행부
# ===============================
if __name__ == "__main__":
    print("=== FWE 모델 실시간 이상 탐지 시스템 ===")
    print("🚀 RTSP 실시간 모니터링 시작...")
    
    # RTSP 실시간 모니터링 자동 시작
    monitor_thread = threading.Thread(target=run_rtsp_monitor, daemon=True)
    monitor_thread.start()

    print("\n=== RTSP 실시간 모니터링 시작 ===")
    print("FastAPI 서버: http://localhost:8001")
    print("NDJSON 스트림: http://localhost:8001/stream")
    print("API 문서: http://localhost:8001/docs")
    print("ESC 키를 눌러서 종료하세요.")
    uvicorn.run(app, host="0.0.0.0", port=8001)
