# flask_app.py

import os
from flask import Flask, render_template, request
from flask import redirect, url_for
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import cv2
from pathlib import Path
import time

app = Flask(__name__)

# 파일 업로드 제한 크기를 늘림 (예: 100MB)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# 업로드 HTML 렌더링
@app.route('/')
def render_file():
    return render_template('main.html')

# upload.html을 렌더링하는 라우트
@app.route('/upload', methods=['GET'])
def render_upload_page():
    return render_template('upload.html')

# 이미지 또는 동영상 업로드 및 object detection 처리
@app.route('/upload', methods=['POST'])
def upload_file():
    # 파일 업로드 처리
    if 'file' not in request.files:
        return render_template('upload.html', error='No file part')

    file = request.files['file']

    if file.filename == '':
        return render_template('upload.html', error='No selected file')

    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join('uploads', filename)
        file.save(file_path)

        # YOLO 모델 초기화
        model = YOLO('best.pt', 'scooter.yaml')

        # 동영상 파일인지 여부 확인
        allowed_video_extensions = {'.mp4', '.avi', '.mov'}
        is_video = any(file.filename.lower().endswith(ext) for ext in allowed_video_extensions)

        video_path = None  # video_path를 None으로 초기화

        if is_video:
            # 동영상인 경우
            cap = cv2.VideoCapture(file_path)
            result_images = []
            tmp =1
            video_filename = Path(file_path).stem + '_with_detection.avi'
            video_path = os.path.join('results', video_filename)
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(video_path, fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # YOLO로 object detection 수행
                results = model.predict(frame)
                
                # 결과 이미지 생성 및 저장
                result_image_path = os.path.join('static/results', f'result_{cap.get(cv2.CAP_PROP_POS_FRAMES)}.jpg')
                cv2.imwrite(result_image_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

                # 결과 출력 및 HTML에 전달
                for idx, result in enumerate(results):
                    # result 객체에서 boxes 속성 얻기
                    boxes = result.boxes

                    # 모든 바운딩 박스에 대해 반복
                    for i, box in enumerate(boxes.xyxy.cpu().numpy()):
                        class_label = None
                        # box에서 bounding box 좌표 얻기
                        x_min, y_min, x_max, y_max = map(int, box[:4])
                        
                        # 이미지에 바운딩 박스 그리기
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                        # 예측 번호 얻기
                        prediction_number = int(boxes.data[i, -1])
                        if prediction_number == 0:
                            class_label = "helmetX"
                        elif prediction_number == 1:
                            class_label = "scooter"
                        elif prediction_number == 2:
                            class_label = "helmetO"
                        elif prediction_number == 3:
                            class_label = "fellow"
                        else:
                            class_label = "unknown"
                        
                        # 이미지에 예측 번호 출력
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        org = (x_min, y_min - 10)
                        font_scale = 0.7
                        font_color = (0, 0, 0)
                        thickness = 1
                        frame = cv2.putText(frame, class_label , org, font, font_scale, font_color, thickness, cv2.LINE_AA)

                # 모든 바운딩 박스가 그려진 이미지 저장
                cv2.imwrite(result_image_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                result_images.append(result_image_path)

                out.write(frame)

            cap.release()
            out.release()
        else:
            # 이미지인 경우
            results = model.predict(file_path)
            result_images = []
            tmp =2
            for idx, result in enumerate(results):
                # 이미지 데이터 가져오기
                image_data = result.orig_img

                # 결과 이미지 저장
                result_image_path = os.path.join('results', f'result_{idx}.jpg')
                cv2.imwrite(result_image_path, cv2.cvtColor(image_data, cv2.COLOR_RGB2BGR))
                result_images.append(result_image_path)
    # 결과 출력
                print(f"Prediction #{idx + 1}")
                print(result)

                # result 객체에서 boxes 속성 얻기
                boxes = result.boxes
                print(boxes)

                # 모든 바운딩 박스에 대해 반복
                for i, box in enumerate(boxes.xyxy.cpu().numpy()):
                    class_label = None
                    # box에서 bounding box 좌표 얻기
                    x_min, y_min, x_max, y_max = map(int, box[:4])
                    
                    # 이미지에 바운딩 박스 그리기
                    cv2.rectangle(image_data, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                    # 예측 번호 얻기
                    prediction_number = int(boxes.data[i, -1])
                    if prediction_number == 0:
                        class_label = "helmetX"
                    elif prediction_number == 1:
                        class_label = "scooter"
                    elif prediction_number == 2:
                        class_label = "helmetO"
                    elif prediction_number == 3:
                        class_label = "fellow"
                    else:
                        class_label = "unknown"
                        
                    
                    # 이미지에 예측 번호 출력
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    org = (x_min, y_min - 10)
                    font_scale = 0.7
                    font_color = (0, 0, 0)
                    thickness = 1
                    image_data = cv2.putText(image_data, class_label , org, font, font_scale, font_color, thickness, cv2.LINE_AA)

                # 모든 바운딩 박스가 그려진 이미지 저장
                    cv2.imwrite('static/results/result_with_bbox.jpg', cv2.cvtColor(image_data, cv2.COLOR_RGB2BGR))

        # 결과를 HTML에 전달하여 표시
        return render_template('upload.html', tmp=tmp, result_video=video_path, result_images=result_images)


# # 추가: 최근 이미지를 반환하는 함수
# def get_latest_image():
#     capture_folder = 'detection_results'
    
#     # captured_images 폴더에서 가장 최근의 이미지 파일 찾기
#     images = [f for f in os.listdir(capture_folder) if f.endswith('.jpg')]
#     if images:
#         latest_image = sorted(images)[-1]
#         image_path = os.path.join(capture_folder, latest_image)
#         return image_path
#     else:
#         return None
def get_latest_image_path():
    capture_folder = 'captured_images'
    
    # captured_images 폴더에서 가장 최근의 이미지 파일 찾기
    images = [f for f in os.listdir(capture_folder) if f.endswith('.jpg')]
    if images:
        latest_image = sorted(images)[-1]
        image_path = os.path.join(capture_folder, latest_image)
        return image_path
    else:
        return None
        
@app.route('/latest-image')
def get_latest_image():
    image_path = get_latest_image_path()
    return url_for('static', filename=image_path)
    
# 추가: detection 결과를 합쳐서 영상 파일로 저장하는 함수
def combine_results_to_video():
    capture_folder = 'detection_results'
    output_video_path = 'combined_results.avi'

    # captured_images 폴더에서 가장 최근의 이미지 파일 찾기
    images = [f for f in os.listdir(capture_folder) if f.endswith('.jpg')]
    if images:
        images = sorted(images)
        frame = cv2.imread(os.path.join(capture_folder, images[0]))
        height, width, layers = frame.shape
        video = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'XVID'), 1, (width, height))

        for image in images:
            video.write(cv2.imread(os.path.join(capture_folder, image)))

        cv2.destroyAllWindows()
        video.release()
        print(f"Combined results saved at {output_video_path}")
    else:
        print("No images found for video creation.")
        
def perform_object_detection(image_path):
    # YOLO 모델 초기화
    model = YOLO('best.pt', 'scooter.yaml')

    # YOLO로 object detection 수행
    results = model.predict(image_path)

    # 결과 이미지 생성 및 저장
    result_image_path = os.path.join('detection_results', os.path.basename(image_path))
    frame = cv2.imread(image_path)

    for idx, result in enumerate(results):
        # result 객체에서 boxes 속성 얻기
        boxes = result.boxes

        # 모든 바운딩 박스에 대해 반복
        for i, box in enumerate(boxes.xyxy.cpu().numpy()):
            class_label = None
            # box에서 bounding box 좌표 얻기
            x_min, y_min, x_max, y_max = map(int, box[:4])

            # 이미지에 바운딩 박스 그리기
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            # 예측 번호 얻기
            prediction_number = int(boxes.data[i, -1])
            if prediction_number == 0:
                class_label = "helmetX"
            elif prediction_number == 1:
                class_label = "scooter"
            elif prediction_number == 2:
                class_label = "helmetO"
            elif prediction_number == 3:
                class_label = "fellow"
            else:
                class_label = "unknown"

            # 이미지에 예측 번호 출력
            font = cv2.FONT_HERSHEY_SIMPLEX
            org = (x_min, y_min - 10)
            font_scale = 0.7
            font_color = (0, 0, 0)
            thickness = 1
            frame = cv2.putText(frame, class_label, org, font, font_scale, font_color, thickness, cv2.LINE_AA)

    # 모든 바운딩 박스가 그려진 이미지 저장
    cv2.imwrite(result_image_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return result_image_path

# 추가: object detection 수행 함수
def perform_detection_on_new_image(image_path):
    # object detection 수행
    result_image_path = perform_object_detection(image_path)
    print(f"Object detection completed for {image_path}. Result saved at {result_image_path}")

# 추가: 3초마다 웹캠으로부터 이미지를 캡처하여 로컬 폴더에 저장하는 기능
import threading
# capture_thread를 전역 변수로 정의
capture_thread = None


def capture_images_periodically():
    duration = 0.5  # 0.5 seconds interval
    capture_folder = 'captured_images'

    if not os.path.exists(capture_folder):
        os.makedirs(capture_folder)

    while True:
        # OpenCV를 사용하여 웹캠에서 이미지를 읽어오기
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()

        if ret:
            # 이미지를 고유한 파일 이름으로 저장
            timestamp = int(time.time())
            image_filename = f"{timestamp}.jpg"
            image_path = os.path.join(capture_folder, image_filename)

            cv2.imwrite(image_path, frame)
            # object detection 수행
            perform_detection_on_new_image(image_path)

            # 추가: 일정 수의 이미지가 쌓이면 결과를 합쳐서 영상으로 저장
            if len(os.listdir('detection_results')) >= 20:
                combine_results_to_video()


        time.sleep(duration)

# 추가: 쓰레드 시작 함수
def start_capture_thread():
    global capture_thread
    capture_thread = threading.Thread(target=capture_images_periodically)
    capture_thread.daemon = True
    capture_thread.start()


# 추가: 실시간 화면 렌더링을 위한 라우트
@app.route('/real-time', methods=['GET', 'POST'])
def real_time_detection_page():
    # capture_thread가 None이면 시작하고 아니면 이미 실행 중이라고 출력
    if capture_thread is None or not capture_thread.is_alive():
        start_capture_thread()
        print("Capture thread started.")
    else:
        print("Capture thread is already running.")

    return render_template('real-time.html')

if __name__ == '__main__':
    app.run(debug=True, extra_files=['./static'])
    app.run(debug=True)