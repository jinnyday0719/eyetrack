import cv2
import numpy as np
import json
import os
import time
import onnxruntime as ort

# ==========================================
# 1. OneEuroFilter (제공해주신 코드)
# ==========================================
def smoothing_factor(t_e, cutoff):
    r = 2 * np.pi * cutoff * t_e
    return r / (r + 1)

def exponential_smoothing(a, x, x_prev):
    return a * x + (1 - a) * x_prev

class OneEuroFilter:
    def __init__(self, x0, dx0=0.0, min_cutoff=0.1, beta=0.1, d_cutoff=1.0):
        """Initialize the one euro filter."""
        # The parameters.
        self.data_shape = x0.shape
        self.min_cutoff = np.full(x0.shape, min_cutoff)
        self.beta = np.full(x0.shape, beta)
        self.d_cutoff = np.full(x0.shape, d_cutoff)
        # Previous values.
        self.x_prev = x0
        self.dx_prev = np.full(x0.shape, dx0)
        self.t_prev = time.time()

    def __call__(self, x):
        """Compute the filtered signal."""
        assert x.shape == self.data_shape
        try:
            t = time.time()
            t_e = t - self.t_prev
            
            # 시간 차이가 너무 작으면 계산 건너뜀 (Zero Division 방지)
            if t_e > 0.0:
                t_e_array = np.full(x.shape, t_e)

                # The filtered derivative of the signal.
                a_d = smoothing_factor(t_e_array, self.d_cutoff)
                dx = (x - self.x_prev) / t_e_array
                dx_hat = exponential_smoothing(a_d, dx, self.dx_prev)

                # The filtered signal.
                cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
                a = smoothing_factor(t_e_array, cutoff)
                x_hat = exponential_smoothing(a, x, self.x_prev)

                # Memorize the previous values.
                self.x_prev = x_hat
                self.dx_prev = dx_hat
                self.t_prev = t

                return x_hat
            else:
                return self.x_prev
        except Exception as e:
            print(f"One Euro Filter Error: {e}")
            return x

# ==========================================
# 2. 설정 및 모델 정의
# ==========================================
IMG_SIZE = 128
CALIB_FILE = "calibration_full.json"

MODEL_PATH = "./model/custom_model.onnx"
VIDEO_LEFT_PATH = "./videos/left.mp4"
VIDEO_RIGHT_PATH = "./videos/right.mp4"

def preprocess_frame(frame, flip_input=False):
    if flip_input:
        frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    min_dim = min(h, w)
    start_x = (w - min_dim) // 2
    start_y = (h - min_dim) // 2
    cropped_bgr = frame[start_y : start_y + min_dim, start_x : start_x + min_dim]
    gray = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY)
    input_img = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    
    # Normalize and add dimensions to match ONNX input shape (1, 1, 128, 128)
    input_data = input_img.astype(np.float32) / 255.0
    input_data = np.expand_dims(input_data, axis=0) # Add channel dim -> (1, 128, 128)
    input_data = np.expand_dims(input_data, axis=0) # Add batch dim -> (1, 1, 128, 128)
    
    return cropped_bgr, input_data, min_dim

# ==========================================
# 3. 캘리브레이션 및 계산 로직 (cal_osc 적용)
# ==========================================
default_calib = {
    "center": [64.0, 64.0],
    "up": [64.0, 30.0],
    "down": [64.0, 100.0],
    "left": [30.0, 64.0],
    "right": [100.0, 64.0],
    "dist_normal": 30.0,
    "dist_closed": 5.0,
    "dist_wide": 50.0
}

calib_data = {
    "L": default_calib.copy(),
    "R": default_calib.copy()
}

def load_calibration():
    global calib_data
    if os.path.exists(CALIB_FILE):
        try:
            with open(CALIB_FILE, 'r') as f:
                calib_data = json.load(f)
                print("설정 불러오기 완료")
        except:
            print("설정 불러오기 실패, 기본값 사용")

def save_calibration():
    with open(CALIB_FILE, 'w') as f:
        json.dump(calib_data, f, indent=4)
    print("설정 저장됨")

def normalize_and_filter_gaze(curr_x, curr_y, key, filter_instance):
    """
    cal_osc 로직을 적용하여 정규화 후 OneEuroFilter 적용
    """
    # 캘리브레이션 데이터 매핑
    # User's data -> Snippet's variable names
    XOFF = calib_data[key]["center"][0]
    YOFF = calib_data[key]["center"][1]
    
    # 좌/우/상/하 최대 범위 계산
    XMAX = calib_data[key]["right"][0] if key == "R" else calib_data[key]["right"][0] # 캘리브레이션 방향 주의
    XMIN = calib_data[key]["left"][0]
    YMAX = calib_data[key]["down"][1]
    YMIN = calib_data[key]["up"][1]

    # cal_osc 방식의 Diff 계산
    calib_diff_x_MAX = XMAX - XOFF
    if calib_diff_x_MAX == 0: calib_diff_x_MAX = 1.0

    calib_diff_x_MIN = XMIN - XOFF
    if calib_diff_x_MIN == 0: calib_diff_x_MIN = 1.0

    calib_diff_y_MAX = YMAX - YOFF
    if calib_diff_y_MAX == 0: calib_diff_y_MAX = 1.0

    calib_diff_y_MIN = YMIN - YOFF
    if calib_diff_y_MIN == 0: calib_diff_y_MIN = 1.0

    # 비율 계산 (Snippet logic)
    xl = float((curr_x - XOFF) / calib_diff_x_MAX) # Right side ratio (snippet names are opposite sometimes depending on coords)
    xr = float((curr_x - XOFF) / calib_diff_x_MIN) # Left side ratio
    yu = float((curr_y - YOFF) / calib_diff_y_MIN) # Up ratio
    yd = float((curr_y - YOFF) / calib_diff_y_MAX) # Down ratio

    out_x = 0.5
    out_y = 0.5

    # Y축 처리
    if yd >= 0:
        out_y = max(0.0, min(1.0, yd)) # 0 ~ 1 (Below center)
    if yu > 0:
        out_y = -abs(max(0.0, min(1.0, yu))) # -1 ~ 0 (Above center)

    # X축 처리
    if xr >= 0: # Note: This logic assumes negative is left
        out_x = -abs(max(0.0, min(1.0, xr))) # -1 ~ 0 (Left)
    if xl > 0:
        out_x = max(0.0, min(1.0, xl)) # 0 ~ 1 (Right)
    
    # 캘리브레이션 로직 상 Left/Right 정의가 섞일 수 있으므로 
    # 기존 코드의 "X가 작으면 왼쪽, 크면 오른쪽" 규칙에 맞게 재조정
    # 위 로직대로면:
    # curr_x < XOFF (왼쪽) -> xr은 양수 -> out_x는 음수 (OK)
    # curr_x > XOFF (오른쪽) -> xl은 양수 -> out_x는 양수 (OK)
    
    # OneEuroFilter 적용 
    noisy_point = np.array([float(out_x), float(out_y)])
    point_hat = filter_instance(noisy_point)
    
    # 값 제한 (-1.0 ~ 1.0)
    final_x = np.clip(point_hat[0], -1.0, 1.0)
    final_y = np.clip(point_hat[1], -1.0, 1.0)

    return final_x, final_y

def get_weighted_gaze(lx, ly, rx, ry):
    avg_x = (lx + rx) / 2.0
    weight = 1 / (1 + np.exp(-5 * avg_x))
    final_x = lx * (1 - weight) + rx * weight
    final_y = (ly + ry) / 2.0
    return final_x, final_y

def draw_gauge(img, current_dist, base_dist, label=""):
    h, w = img.shape[:2]
    ratio = current_dist / base_dist if base_dist > 0 else 0
    
    bar_width = 20
    bar_max_height = 150
    bar_x = 20
    bar_y = h - 50 - bar_max_height
    
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_max_height), (50, 50, 50), -1)
    
    fill_height = int(ratio * (bar_max_height * 0.7)) 
    fill_height = min(fill_height, bar_max_height)
    
    color = (0, 255, 0)
    if ratio < 0.4: color = (0, 0, 255) 
    if ratio > 1.2: color = (0, 255, 255) 
    
    cv2.rectangle(img, (bar_x, bar_y + bar_max_height - fill_height), (bar_x + bar_width, bar_y + bar_max_height), color, -1)
    
    baseline_y = bar_y + bar_max_height - int(bar_max_height * 0.7)
    cv2.line(img, (bar_x - 5, baseline_y), (bar_x + bar_width + 5, baseline_y), (255, 255, 255), 2)
    
    cv2.putText(img, f"{ratio:.2f}", (bar_x, bar_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, label, (bar_x, bar_y + bar_max_height + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

# ==========================================
# 4. 메인 실행
# ==========================================
# ==========================================
# 4. 메인 실행
# ==========================================
# print(f"장치: {DEVICE}") # PyTorch device removed
# ONNX Runtime Session
try:
    # Mac M1/M2 등에서 CoreML 사용 가능 시 사용, 아니면 CPU
    providers = ['CoreMLExecutionProvider', 'CPUExecutionProvider']
    ort_session = ort.InferenceSession(MODEL_PATH, providers=providers)
    print(f"모델 로드 완료 (ONNX). Providers: {ort_session.get_providers()}")
except Exception as e:
    print(f"로드 실패: {e}")
    exit()

input_name = ort_session.get_inputs()[0].name

load_calibration()

cap_l = cv2.VideoCapture(VIDEO_LEFT_PATH)
cap_r = cv2.VideoCapture(VIDEO_RIGHT_PATH)

# OneEuroFilter 초기화 (초기값 0.0, 0.0)
# min_cutoff: 떨림 방지 (작을수록 부드러움)
# beta: 반응 속도 (클수록 빠름)
filter_l = OneEuroFilter(np.array([0.0, 0.0]), min_cutoff=0.01, beta=0.1)
filter_r = OneEuroFilter(np.array([0.0, 0.0]), min_cutoff=0.01, beta=0.1)

paused = False
combined_view = None

raw_l = [0.0, 0.0]
raw_r = [0.0, 0.0]
dist_l_val = 0.0
dist_r_val = 0.0

last_valid_pupil_l = [0.0, 0.0]
last_valid_pupil_r = [0.0, 0.0]
BLINK_THRESHOLD_RATIO = 0.2

print("시작됨")
print("조작: Space(일시정지), Q(종료)")
print("보정: Z(중앙), X(위), C(아래), V(왼쪽), B(오른쪽)")
print("눈: A(보통), S(감음), D(크게)")

while True:
    if not paused:
        ret_l, frame_l = cap_l.read()
        ret_r, frame_r = cap_r.read()

        if not ret_l:
            cap_l.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_l, frame_l = cap_l.read()
        if not ret_r:
            cap_r.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_r, frame_r = cap_r.read()
        
        if not ret_l or not ret_r: break

        # --- Left Eye ---
        crop_l, input_l, dim_l = preprocess_frame(frame_l, flip_input=False)
        # ONNX Inference
        preds_l_out = ort_session.run(None, {input_name: input_l})
        preds_l_raw = preds_l_out[0][0] # batch index 0

        lid_y1_l, lid_y2_l = preds_l_raw[3], preds_l_raw[5]
        temp_dist_l = abs(lid_y1_l - lid_y2_l)
        scale_l_temp = dim_l / IMG_SIZE
        real_dist_l = temp_dist_l * scale_l_temp
        
        closed_threshold_l = calib_data["L"]["dist_closed"] + (calib_data["L"]["dist_normal"] - calib_data["L"]["dist_closed"]) * BLINK_THRESHOLD_RATIO
        is_blink_l = real_dist_l < closed_threshold_l

        if is_blink_l:
            preds_l_raw[0] = last_valid_pupil_l[0]
            preds_l_raw[1] = last_valid_pupil_l[1]
        else:
            last_valid_pupil_l[0] = preds_l_raw[0]
            last_valid_pupil_l[1] = preds_l_raw[1]

        preds_l_raw[1] = np.clip(preds_l_raw[1], min(lid_y1_l, lid_y2_l), max(lid_y1_l, lid_y2_l))
        
        # SimpleSmoother 제거됨, Raw값 사용
        scale_l = dim_l / IMG_SIZE
        raw_l = [float(preds_l_raw[0] * scale_l), float(preds_l_raw[1] * scale_l)]
        
        px_l, py_l = int(raw_l[0]), int(raw_l[1])
        top_l = (int(preds_l_raw[2] * scale_l), int(preds_l_raw[3] * scale_l))
        bot_l = (int(preds_l_raw[4] * scale_l), int(preds_l_raw[5] * scale_l))
        dist_l_val = float(abs(top_l[1] - bot_l[1]))

        cv2.circle(crop_l, (px_l, py_l), 5, (0, 0, 255), -1) 
        cv2.circle(crop_l, top_l, 3, (0, 255, 0), -1)
        cv2.circle(crop_l, bot_l, 3, (255, 0, 0), -1)

        # --- Right Eye ---
        _, input_r, min_dim_r = preprocess_frame(frame_r, flip_input=True)
        # ONNX Inference
        preds_r_out = ort_session.run(None, {input_name: input_r})
        preds_r_raw = preds_r_out[0][0]
            
        lid_y1_r, lid_y2_r = preds_r_raw[3], preds_r_raw[5]
        temp_dist_r = abs(lid_y1_r - lid_y2_r)
        
        scale_r_temp = min_dim_r / IMG_SIZE
        real_dist_r = temp_dist_r * scale_r_temp

        closed_threshold_r = calib_data["R"]["dist_closed"] + (calib_data["R"]["dist_normal"] - calib_data["R"]["dist_closed"]) * BLINK_THRESHOLD_RATIO
        is_blink_r = real_dist_r < closed_threshold_r

        if is_blink_r:
            preds_r_raw[0] = last_valid_pupil_r[0]
            preds_r_raw[1] = last_valid_pupil_r[1]
        else:
            last_valid_pupil_r[0] = preds_r_raw[0]
            last_valid_pupil_r[1] = preds_r_raw[1]

        preds_r_raw[1] = np.clip(preds_r_raw[1], min(lid_y1_r, lid_y2_r), max(lid_y1_r, lid_y2_r))
        
        scale_r = min_dim_r / IMG_SIZE
        
        pred_x_flipped = preds_r_raw[0] * scale_r
        pred_x_real = min_dim_r - pred_x_flipped
        
        raw_r = [float(pred_x_real), float(preds_r_raw[1] * scale_r)]

        px_r = int(raw_r[0])
        py_r = int(raw_r[1])
        
        tx_r = int(min_dim_r - (preds_r_raw[2] * scale_r))
        ty_r = int(preds_r_raw[3] * scale_r)
        bx_r = int(min_dim_r - (preds_r_raw[4] * scale_r))
        by_r = int(preds_r_raw[5] * scale_r)
        dist_r_val = float(abs(ty_r - by_r))
        
        h_r, w_r = frame_r.shape[:2]
        sx_r = (w_r - min_dim_r) // 2
        sy_r = (h_r - min_dim_r) // 2
        crop_r_original = frame_r[sy_r : sy_r + min_dim_r, sx_r : sx_r + min_dim_r]

        cv2.circle(crop_r_original, (px_r, py_r), 5, (255, 0, 0), -1) 
        cv2.circle(crop_r_original, (tx_r, ty_r), 3, (0, 255, 0), -1)
        cv2.circle(crop_r_original, (bx_r, by_r), 3, (255, 0, 0), -1)

        # --- Gaze Plot & Sync (OneEuroFilter Applied inside normalize function) ---
        plot_size = 400
        gaze_plot = np.zeros((plot_size, plot_size, 3), dtype=np.uint8)
        
        cv2.line(gaze_plot, (plot_size//2, 0), (plot_size//2, plot_size), (50, 50, 50), 1)
        cv2.line(gaze_plot, (0, plot_size//2), (plot_size, plot_size//2), (50, 50, 50), 1)
        
        # 여기서 cal_osc 로직 + OneEuroFilter가 적용된 값을 받아옵니다.
        nx_l, ny_l = normalize_and_filter_gaze(raw_l[0], raw_l[1], "L", filter_l)
        nx_r, ny_r = normalize_and_filter_gaze(raw_r[0], raw_r[1], "R", filter_r)
        
        final_gx, final_gy = get_weighted_gaze(nx_l, ny_l, nx_r, ny_r)
        
        # 1.0일 때 박스 끝(200)에 닿게 설정 (1.0 * 195 = 195px 이동 + 반지름5 = 200px)
        plot_px = int(200 + (final_gx * 195))
        plot_py = int(200 + (final_gy * 195))
        
        cv2.circle(gaze_plot, (plot_px, plot_py), 10, (255, 0, 255), -1) 
        
        cv2.putText(gaze_plot, "Synced Gaze", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        crop_l_resized = cv2.resize(crop_l, (plot_size, plot_size))
        crop_r_resized = cv2.resize(crop_r_original, (plot_size, plot_size))
        
        dist_scale_l = plot_size / dim_l
        dist_scale_r = plot_size / min_dim_r
        
        draw_gauge(crop_l_resized, dist_l_val * dist_scale_l, calib_data["L"]["dist_normal"] * dist_scale_l, "L")
        draw_gauge(crop_r_resized, dist_r_val * dist_scale_r, calib_data["R"]["dist_normal"] * dist_scale_r, "R")

        combined_view = np.hstack((crop_r_resized, gaze_plot, crop_l_resized))

    if combined_view is not None:
        view_copy = combined_view.copy()
        if paused:
            cv2.putText(view_copy, "PAUSED", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow('Tracker', view_copy)

    key = cv2.waitKey(20) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        paused = not paused
    elif not paused:
        if key == ord('z'): 
            calib_data["L"]["center"] = raw_l
            calib_data["R"]["center"] = raw_r
            print("보정: 중앙 설정")
            save_calibration()
        elif key == ord('x'): 
            calib_data["L"]["up"] = raw_l
            calib_data["R"]["up"] = raw_r
            print("보정: 위 설정")
            save_calibration()
        elif key == ord('c'): 
            calib_data["L"]["down"] = raw_l
            calib_data["R"]["down"] = raw_r
            print("보정: 아래 설정")
            save_calibration()
        elif key == ord('v'): 
            calib_data["L"]["left"] = raw_l
            calib_data["R"]["left"] = raw_r
            print("보정: 왼쪽 설정")
            save_calibration()
        elif key == ord('b'): 
            calib_data["L"]["right"] = raw_l
            calib_data["R"]["right"] = raw_r
            print("보정: 오른쪽 설정")
            save_calibration()
        elif key == ord('a'): 
            calib_data["L"]["dist_normal"] = dist_l_val
            calib_data["R"]["dist_normal"] = dist_r_val
            print("보정: 눈 보통")
            save_calibration()
        elif key == ord('s'): 
            calib_data["L"]["dist_closed"] = dist_l_val
            calib_data["R"]["dist_closed"] = dist_r_val
            print("보정: 눈 감음")
            save_calibration()
        elif key == ord('d'): 
            calib_data["L"]["dist_wide"] = dist_l_val
            calib_data["R"]["dist_wide"] = dist_r_val
            print("보정: 눈 크게")
            save_calibration()

cap_l.release()
cap_r.release()
cv2.destroyAllWindows()