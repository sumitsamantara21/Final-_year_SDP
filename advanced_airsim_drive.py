import airsim
import cv2
import numpy as np
import time
import math

from tensorflow.keras.models import load_model
from collections import deque



# LOAD MODEL

model = load_model(
    "outputs/saved_models/best_cnn_lstm_model.h5",
    compile=False
)

print("Advanced CNN-LSTM Model Loaded")



# CONNECT TO AIRSIM


client = airsim.CarClient()

client.confirmConnection()

client.enableApiControl(True)

client.armDisarm(True)

print("Connected To AirSimNH")



# PREPROCESS FUNCTION


def preprocess_image(image):

    image = image[60:135, :, :]

    image = cv2.resize(
        image,
        (200, 66)
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = image / 255.0

    return image



# LANE DETECTION (ADVANCED)


def detect_lane_lines(image):
    
    h, w = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    edges = cv2.Canny(blur, 40, 130)

    # TRAPEZOID ROI
    roi_vertices = np.array([[
        (int(w * 0.0),  h),
        (int(w * 0.38), int(h * 0.52)),
        (int(w * 0.62), int(h * 0.52)),
        (w,             h)
    ]], dtype=np.int32)

    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, roi_vertices, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        masked_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=35,
        minLineLength=40,
        maxLineGap=120
    )

    left_lines_pts  = []
    right_lines_pts = []

    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = line[0]

            if x2 - x1 == 0:
                continue

            slope  = (y2 - y1) / (x2 - x1)
            length = math.hypot(x2 - x1, y2 - y1)

            # LEFT LANE (negative slope in image coords)
            if -0.95 < slope < -0.28 and x1 < w * 0.55:
                left_lines_pts.append((x1, y1, x2, y2, length))

            # RIGHT LANE (positive slope)
            elif 0.28 < slope < 0.95 and x2 > w * 0.45:
                right_lines_pts.append((x1, y1, x2, y2, length))

    
    # WEIGHTED AVERAGE LINE FITTING
   

    def weighted_average_line(pts_list):
        if not pts_list:
            return None
        weights = [p[4] for p in pts_list]
        total_w = sum(weights)
        ax = sum(p[0] * p[4] for p in pts_list) / total_w
        ay = sum(p[1] * p[4] for p in pts_list) / total_w
        bx = sum(p[2] * p[4] for p in pts_list) / total_w
        by = sum(p[3] * p[4] for p in pts_list) / total_w
        return (ax, ay, bx, by)

    left_avg  = weighted_average_line(left_lines_pts)
    right_avg = weighted_average_line(right_lines_pts)

    
    # EXTRAPOLATE TO FIXED Y LEVELS
   

    y_bottom = h
    y_top    = int(h * 0.55)

    def extrapolate_x(line, y):
        if line is None:
            return None
        x1, y1, x2, y2 = line[:4]
        if abs(x2 - x1) < 1e-3:
            return x1
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 1e-3:
            return None
        return x1 + (y - y1) / slope

    left_bottom_x  = extrapolate_x(left_avg,  y_bottom)
    left_top_x     = extrapolate_x(left_avg,  y_top)
    right_bottom_x = extrapolate_x(right_avg, y_bottom)
    right_top_x    = extrapolate_x(right_avg, y_top)

   
    # LANE CENTER OFFSET
   

    lane_offset = 0.0

    if left_bottom_x is not None and right_bottom_x is not None:
        lane_center   = (left_bottom_x + right_bottom_x) / 2.0
        lane_offset   = (lane_center - w / 2.0) / (w / 2.0)   # -1 to +1

   
    # DIRECTION DECISION
   \

    direction = "STRAIGHT"

    if left_avg is not None and right_avg is not None:

        # COMPUTE SLOPE OF EACH AVERAGED LINE
        def slope_of(line):
            x1, y1, x2, y2 = line[:4]
            if abs(x2 - x1) < 1e-3:
                return 0
            return (y2 - y1) / (x2 - x1)

        left_slope  = slope_of(left_avg)
        right_slope = slope_of(right_avg)

        # ROAD CURVATURE: if both lanes tilt same direction strongly
        avg_tilt = (abs(left_slope) - abs(right_slope))

        if left_top_x is not None and right_top_x is not None:
            top_width    = right_top_x - left_top_x
            bottom_width = (right_bottom_x or w) - (left_bottom_x or 0)

            # PERSPECTIVE RATIO: shrinks more to side of turn
            if bottom_width > 10:
                ratio = top_width / bottom_width
                center_top    = (left_top_x + right_top_x) / 2.0
                center_bottom = ((left_bottom_x or 0) + (right_bottom_x or w)) / 2.0
                shift = center_top - center_bottom

                if shift < -30:
                    direction = "LEFT"
                elif shift > 30:
                    direction = "RIGHT"

    elif left_avg is None and right_avg is not None:
        # ONLY RIGHT LANE VISIBLE → road curves LEFT
        direction = "LEFT"

    elif right_avg is None and left_avg is not None:
        # ONLY LEFT LANE VISIBLE → road curves RIGHT
        direction = "RIGHT"

    return direction, lane_offset, left_avg, right_avg, left_bottom_x, right_bottom_x, y_bottom, y_top

 
# OBSTACLE / COLLISION DETECTION (MULTI-ZONE)


class ObstacleDetector:
    

    NEAR_PIXEL_THRESHOLD  = 18000
    FAR_PIXEL_THRESHOLD   = 9000
    DARK_THRESHOLD        = 62

    def detect(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        blur = cv2.GaussianBlur(gray, (7, 7), 0)

        # BINARY THRESHOLD (dark blobs = obstacles / vehicles)
        _, thresh = cv2.threshold(
            blur,
            self.DARK_THRESHOLD,
            255,
            cv2.THRESH_BINARY_INV
        )

        
        # ZONE DEFINITIONS (row_start, row_end, col_start, col_end)
       

        zones = {
            "near_left":   thresh[int(h*0.55):int(h*0.90), 0           : int(w*0.33)],
            "near_center": thresh[int(h*0.45):int(h*0.90), int(w*0.33) : int(w*0.67)],
            "near_right":  thresh[int(h*0.55):int(h*0.90), int(w*0.67) : w          ],
            "far_left":    thresh[int(h*0.30):int(h*0.55), 0           : int(w*0.33)],
            "far_center":  thresh[int(h*0.30):int(h*0.55), int(w*0.33) : int(w*0.67)],
            "far_right":   thresh[int(h*0.30):int(h*0.55), int(w*0.67) : w          ],
        }

        pixel_counts = {k: cv2.countNonZero(v) for k, v in zones.items()}

        results = {
            "near_left":    pixel_counts["near_left"]   > self.NEAR_PIXEL_THRESHOLD,
            "near_center":  pixel_counts["near_center"] > self.NEAR_PIXEL_THRESHOLD,
            "near_right":   pixel_counts["near_right"]  > self.NEAR_PIXEL_THRESHOLD,
            "far_left":     pixel_counts["far_left"]    > self.FAR_PIXEL_THRESHOLD,
            "far_center":   pixel_counts["far_center"]  > self.FAR_PIXEL_THRESHOLD,
            "far_right":    pixel_counts["far_right"]   > self.FAR_PIXEL_THRESHOLD,
            "pixel_counts": pixel_counts,
        }

        # SEVERITY: 0=clear, 1=far warning, 2=near danger, 3=critical
        severity = 0

        if results["near_center"]:
            severity = 3
        elif results["near_left"] or results["near_right"]:
            severity = 2
        elif results["far_center"]:
            severity = 1
        elif results["far_left"] or results["far_right"]:
            severity = 0   # just awareness, no action needed

        results["severity"] = severity
        results["any_near"] = results["near_left"] or results["near_center"] or results["near_right"]

        return results



# COLLISION AVOIDANCE CONTROLLER


class CollisionAvoidanceController:
   

    AVOIDANCE_HOLD_FRAMES = 18   # frames to hold avoidance direction
    RECOVERY_HOLD_FRAMES  = 10

    def __init__(self):
        self.avoidance_active     = False
        self.avoidance_direction  = 0.0   # steering value during avoidance
        self.avoidance_counter    = 0
        self.recovery_counter     = 0
        self.last_avoidance_dir   = 0.0

    def compute(self, obstacle_results, current_steering):

        severity = obstacle_results["severity"]

      
        # STILL IN AVOIDANCE HOLD
       

        if self.avoidance_counter > 0:

            self.avoidance_counter -= 1

            throttle = 0.30 if severity >= 2 else 0.45

            return (
                self.avoidance_direction,
                throttle,
                True,
                f"SWERVING {'LEFT' if self.avoidance_direction < 0 else 'RIGHT'} ({self.avoidance_counter})"
            )

        # RECOVERY CENTERING
        

        if self.recovery_counter > 0:

            self.recovery_counter -= 1

            recover_steer = -self.last_avoidance_dir * 0.35

            return (
                recover_steer,
                0.50,
                False,
                f"RECOVERING ({self.recovery_counter})"
            )

       
        # CLEAR — NO AVOIDANCE
       

        if severity == 0:
            self.avoidance_active = False
            return None   # caller handles normal driving

        # COMPUTE AVOIDANCE DIRECTION
      

        near_l = obstacle_results["near_left"]
        near_c = obstacle_results["near_center"]
        near_r = obstacle_results["near_right"]
        far_c  = obstacle_results["far_center"]

        # CRITICAL: emergency brake + hard swerve
        if severity == 3:

            # SWERVE AWAY FROM DENSEST SIDE
            lc = obstacle_results["pixel_counts"]["near_left"]
            rc = obstacle_results["pixel_counts"]["near_right"]

            if lc > rc:
                avoid_steer = 0.85    # swerve RIGHT (away from left obstacle)
            else:
                avoid_steer = -0.85   # swerve LEFT

            throttle  = 0.20
            hold      = self.AVOIDANCE_HOLD_FRAMES
            label     = "EMERGENCY AVOID"

        # NEAR SIDE: moderate swerve
        elif severity == 2:

            if near_l and not near_r:
                avoid_steer = 0.65    # swerve RIGHT
            elif near_r and not near_l:
                avoid_steer = -0.65   # swerve LEFT
            else:
                avoid_steer = 0.65 if current_steering >= 0 else -0.65

            throttle  = 0.35
            hold      = self.AVOIDANCE_HOLD_FRAMES - 4
            label     = "AVOID NEAR"

        # FAR CENTER: gentle swerve / slow down
        else:

            avoid_steer = -0.40 if current_steering >= 0 else 0.40
            throttle    = 0.45
            hold        = 8
            label       = "WARN FAR"

        self.avoidance_direction = avoid_steer
        self.last_avoidance_dir  = avoid_steer
        self.avoidance_counter   = hold
        self.avoidance_active    = True

        if severity >= 2:
            self.recovery_counter = self.RECOVERY_HOLD_FRAMES

        return (avoid_steer, throttle, True, label)



# STEERING HISTORY (PID-LIKE SMOOTHING)


class SteeringController:

    def __init__(self, alpha=0.25, history_len=5):
        self.alpha       = alpha
        self.prev        = 0.0
        self.history     = deque(maxlen=history_len)

    def smooth(self, raw_steering):
        self.history.append(raw_steering)
        smoothed = self.alpha * raw_steering + (1 - self.alpha) * self.prev
        self.prev = smoothed
        return float(np.clip(smoothed, -1.0, 1.0))

    def reset(self, value=0.0):
        self.prev = value
        self.history.clear()


# DRAW LANE OVERLAY


def draw_lane_overlay(display_img, left_avg, right_avg,
                      left_bx, right_bx, y_bottom, y_top,
                      lane_offset):

    overlay = display_img.copy()
    h, w    = display_img.shape[:2]

    scale_x = w / 256.0
    scale_y = h / 144.0

    def sx(x): return int(x * scale_x) if x is not None else None
    def sy(y): return int(y * scale_y)

    def extrapolate_x(line, y):
        if line is None:
            return None
        x1, y1, x2, y2 = line[:4]
        if abs(x2 - x1) < 1e-3:
            return x1
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 1e-3:
            return None
        return x1 + (y - y1) / slope

    y_b = y_bottom
    y_t = y_top

    left_bx_raw   = extrapolate_x(left_avg,  y_b)
    left_tx_raw   = extrapolate_x(left_avg,  y_t)
    right_bx_raw  = extrapolate_x(right_avg, y_b)
    right_tx_raw  = extrapolate_x(right_avg, y_t)

    # DRAW LEFT LANE LINE
    if left_bx_raw and left_tx_raw:
        cv2.line(
            overlay,
            (sx(left_bx_raw),  sy(y_b)),
            (sx(left_tx_raw),  sy(y_t)),
            (0, 255, 100), 3
        )

    # DRAW RIGHT LANE LINE
    if right_bx_raw and right_tx_raw:
        cv2.line(
            overlay,
            (sx(right_bx_raw), sy(y_b)),
            (sx(right_tx_raw), sy(y_t)),
            (0, 255, 100), 3
        )

    # FILL LANE POLYGON
    if all(v is not None for v in [left_bx_raw, left_tx_raw, right_bx_raw, right_tx_raw]):
        pts = np.array([
            [sx(left_bx_raw),  sy(y_b)],
            [sx(left_tx_raw),  sy(y_t)],
            [sx(right_tx_raw), sy(y_t)],
            [sx(right_bx_raw), sy(y_b)],
        ], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (0, 200, 80))

    result = cv2.addWeighted(overlay, 0.22, display_img, 0.78, 0)

    # LANE OFFSET BAR
    bar_cx = w // 2
    bar_y  = h - 30
    bar_hw = 120
    cv2.rectangle(result, (bar_cx - bar_hw, bar_y - 10),
                  (bar_cx + bar_hw, bar_y + 10), (40, 40, 40), -1)
    car_pos = int(bar_cx + lane_offset * bar_hw)
    cv2.circle(result, (car_pos, bar_y), 10,
               (0, 255, 255) if abs(lane_offset) < 0.25 else (0, 80, 255), -1)
    cv2.line(result, (bar_cx, bar_y - 10), (bar_cx, bar_y + 10), (180, 180, 180), 1)

    return result


# STORAGE


sequence_length = 5
frame_sequence  = []

obstacle_detector  = ObstacleDetector()
avoidance_ctrl     = CollisionAvoidanceController()
steering_ctrl      = SteeringController(alpha=0.25)


# CONTROLS


controls = airsim.CarControls()


# WINDOW

cv2.namedWindow("AirSimNH Autonomous Driving", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "AirSimNH Autonomous Driving",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)


# MAIN LOOP

while True:

  

    responses = client.simGetImages([
        airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
    ])

    response = responses[0]

    img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)

    image = img1d.reshape(response.height, response.width, 3)


  

    (road_direction,
     lane_offset,
     left_avg, right_avg,
     left_bx, right_bx,
     y_bottom, y_top) = detect_lane_lines(image)

    obstacle_results = obstacle_detector.detect(image)


   

    processed = preprocess_image(image)
    frame_sequence.append(processed)

    if len(frame_sequence) > sequence_length:
        frame_sequence.pop(0)

    if len(frame_sequence) < sequence_length:
        continue


   

    sequence_input = np.expand_dims(frame_sequence, axis=0)

    prediction = model.predict(sequence_input, verbose=0)

    model_steering = float(prediction[0][0])


   

    # Base steering from model
    steering = model_steering

    if road_direction == "LEFT":

        # HARD LEFT TURN: blend model with forced left
        # Use lane_offset to fine-tune: if car is already left of center,
        # soften the turn to avoid hugging the left edge
        turn_strength = 0.70 - max(0.0, -lane_offset) * 0.20
        steering = -abs(turn_strength)

    elif road_direction == "RIGHT":

        turn_strength = 0.70 - max(0.0, lane_offset) * 0.20
        steering = abs(turn_strength)

    else:

        # STRAIGHT: use model output scaled down + lane correction
        # Lane offset correction: push car back to center
        lane_correction = -lane_offset * 0.30
        steering = model_steering * 0.20 + lane_correction



    if road_direction in ("LEFT", "RIGHT"):
        base_throttle = 0.32
    elif abs(steering) > 0.55:
        base_throttle = 0.30
    elif abs(steering) > 0.35:
        base_throttle = 0.42
    else:
        base_throttle = 0.65


   

    avoidance_result = avoidance_ctrl.compute(obstacle_results, steering)

    if avoidance_result is not None:

        steering, throttle, is_avoiding, status = avoidance_result

        # EMERGENCY BRAKE FOR CRITICAL
        if obstacle_results["severity"] == 3:
            brake = 0.45
        else:
            brake = 0.0

    else:

        throttle   = base_throttle
        brake      = 0.0
        is_avoiding = False
        status     = f"ROAD CLEAR | {road_direction}"


   
  

    # Skip smoothing during hard avoidance to react instantly
    if is_avoiding and obstacle_results["severity"] >= 3:
        final_steering = float(np.clip(steering, -1.0, 1.0))
        steering_ctrl.reset(final_steering)
    else:
        final_steering = steering_ctrl.smooth(steering)


   

    controls.steering = final_steering
    controls.throttle = throttle
    controls.brake    = brake

    client.setCarControls(controls)


    

    display_image = cv2.resize(image, (1920, 1080))

    display_image = draw_lane_overlay(
        display_image,
        left_avg, right_avg,
        left_bx, right_bx,
        y_bottom, y_top,
        lane_offset
    )


    

    dh, dw = display_image.shape[:2]
    orig_h, orig_w = image.shape[:2]

    sx = dw / orig_w
    sy = dh / orig_h

    zone_defs = {
        "NL": (0,           int(orig_h*0.55), int(orig_w*0.33), int(orig_h*0.90), obstacle_results["near_left"]),
        "NC": (int(orig_w*0.33), int(orig_h*0.45), int(orig_w*0.67), int(orig_h*0.90), obstacle_results["near_center"]),
        "NR": (int(orig_w*0.67), int(orig_h*0.55), orig_w,           int(orig_h*0.90), obstacle_results["near_right"]),
        "FL": (0,           int(orig_h*0.30), int(orig_w*0.33), int(orig_h*0.55), obstacle_results["far_left"]),
        "FC": (int(orig_w*0.33), int(orig_h*0.30), int(orig_w*0.67), int(orig_h*0.55), obstacle_results["far_center"]),
        "FR": (int(orig_w*0.67), int(orig_h*0.30), orig_w,           int(orig_h*0.55), obstacle_results["far_right"]),
    }

    for label, (x1, y1, x2, y2, triggered) in zone_defs.items():

        color = (0, 60, 255) if triggered else (60, 180, 60)

        cv2.rectangle(
            display_image,
            (int(x1*sx), int(y1*sy)),
            (int(x2*sx), int(y2*sy)),
            color, 2
        )

        cv2.putText(
            display_image,
            label,
            (int(x1*sx) + 6, int(y1*sy) + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )


    

    overlay_panel = display_image.copy()

    cv2.rectangle(overlay_panel, (0, 0), (820, 370), (15, 15, 15), -1)

    display_image = cv2.addWeighted(overlay_panel, 0.50, display_image, 0.50, 0)

    # SEVERITY COLOR
    sev_colors = {
        0: (0, 230, 100),
        1: (0, 200, 255),
        2: (0, 130, 255),
        3: (0, 50, 255),
    }
    sev_color = sev_colors.get(obstacle_results["severity"], (255, 255, 255))

    lines_hud = [
        ("AIRSIMNH AUTONOMOUS DRIVING",  (25, 48),  1.1, (0, 255, 255), 2),
        (f"Road Direction : {road_direction}",       (25, 103), 0.85, (0, 255, 80),  2),
        (f"Lane Offset    : {lane_offset:+.3f}",     (25, 150), 0.85, (180, 255, 80), 2),
        (f"Obstacle Sev.  : {obstacle_results['severity']} / 3", (25, 197), 0.85, sev_color, 2),
        (f"Steering       : {final_steering:+.3f}",  (25, 244), 0.85, (255, 255, 255), 2),
        (f"Throttle       : {throttle:.2f}   Brake: {brake:.2f}", (25, 291), 0.85, (255, 255, 255), 2),
        (status,                                     (25, 345), 0.95, sev_color, 3),
    ]

    for text, pos, scale, color, thick in lines_hud:
        cv2.putText(display_image, text, pos,
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)



    cv2.imshow("AirSimNH Autonomous Driving", display_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# RELEASE

cv2.destroyAllWindows()

client.enableApiControl(False)
