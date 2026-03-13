import json
import time
import threading
import mss
import cv2
import numpy as np
import keyboard
import winsound

CONFIG_FILE = "config.json"

class QTEBot:
    def __init__(self):
        self.load_config()
        self.sct = mss.mss()
        self.running = True
        self.active = True

        # Screen dimensions
        monitor = self.sct.monitors[1]  # primary monitor
        screen_w = monitor["width"]
        screen_h = monitor["height"]

        # Capture region centered on screen
        region_w = self.config["capture_region"]["width"]
        region_h = self.config["capture_region"]["height"]

        self.capture_box = {
            "top": int((screen_h - region_h) / 2),
            "left": int((screen_w - region_w) / 2),
            "width": region_w,
            "height": region_h
        }

        print(f"Capture region: {self.capture_box}")

        # Load color thresholds
        rt1 = self.config["color_thresholds"]["red_needle"]
        self.lower_red1 = np.array(rt1["lower_hsv"])
        self.upper_red1 = np.array(rt1["upper_hsv"])
        self.lower_red2 = np.array(rt1["lower_hsv2"])
        self.upper_red2 = np.array(rt1["upper_hsv2"])

        wt = self.config["color_thresholds"]["white_zone"]
        self.lower_white = np.array(wt["lower_hsv"])
        self.upper_white = np.array(wt["upper_hsv"])

        # Pre-load template for center detection
        try:
            self.template = cv2.imread('template.png', cv2.IMREAD_GRAYSCALE)
            self.template_w, self.template_h = self.template.shape[::-1]
            print(f"Loaded template.png: {self.template_w}x{self.template_h}")
        except Exception as e:
            print(f"WARNING: Could not load template.png. Ensure it is in the same directory. {e}")
            self.template = None

        # Fixed parameters for QTE circle
        self.qte_radius = 120 # Approximate pixel radius from center to the QTE ring

        # State tracking for dynamic speed prediction
        self.last_red_angle = None
        self.last_time = None
        self.calculated_speed = None
        self.action_taken = False
        self.last_white_start = None
        self.locked_center = None

        # Setup hotkeys
        keyboard.on_press(self.keyboard_callback)

    def load_config(self):
        try:
            with open(CONFIG_FILE, 'r') as f:
                self.config = json.load(f)
        except Exception as e:
            print(f"Failed to load config: {e}")
            self.config = {
                "debug_mode": False,
                "capture_region": {"width": 600, "height": 600},
                "color_thresholds": {
                    "red_needle": {
                        "lower_hsv": [0, 150, 150], "upper_hsv": [10, 255, 255],
                        "lower_hsv2": [170, 150, 150], "upper_hsv2": [180, 255, 255]
                    },
                    "white_zone": {
                        "lower_hsv": [0, 0, 200], "upper_hsv": [180, 50, 255]
                    }
                },
                "timings": {
                    "press_and_release_delay": 0.003,
                    "reaction_time_padding": 0.02
                }
            }

    def keyboard_callback(self, event):
        if event.name == 'f1':
            self.active = not self.active
            if self.active:
                winsound.Beep(350, 500)
                print("Bot ACTIVE")
            else:
                winsound.Beep(200, 500)
                print("Bot PAUSED")

    def get_frame(self):
        # Capture raw pixels from the screen
        sct_img = self.sct.grab(self.capture_box)

        # Convert to numpy array
        # Note: mss returns BGRA, OpenCV uses BGR (or BGRA)
        img_np = np.array(sct_img)

        # Drop the alpha channel for faster processing
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_BGRA2BGR)

        return img_bgr

    def find_qte_center(self, frame_gray):
        if self.template is None:
            return None

        # Match template
        res = cv2.matchTemplate(frame_gray, self.template, cv2.TM_CCOEFF_NORMED)
        threshold = 0.7  # Adjust if it fails to find or finds false positives
        loc = np.where(res >= threshold)

        if len(loc[0]) > 0:
            # Get the best match
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
            # Center of the match
            center_x = max_loc[0] + self.template_w // 2
            center_y = max_loc[1] + self.template_h // 2
            return (center_x, center_y)

        return None

    def process_frame(self, frame):
        # Convert frame to grayscale for template matching
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Locked Target optimization: Don't scan 600x600 if we already found it
        if self.locked_center is None:
            self.locked_center = self.find_qte_center(frame_gray)
            if self.locked_center is None:
                return None, None, None, None

        center = self.locked_center

        # Draw center on debug frame
        if self.config["debug_mode"]:
            cv2.circle(frame, center, 5, (0, 255, 0), -1)
            cv2.circle(frame, center, self.qte_radius, (0, 255, 0), 1)

        # Unroll the image into polar coordinates
        # Output is dsize=(width, height). In OpenCV warpPolar, width=radius, height=angle (0-360)
        # We unroll a bit past the radius to ensure we capture the thick ring
        polar_frame = cv2.warpPolar(frame, (self.qte_radius + 20, 360), center, self.qte_radius + 20, cv2.WARP_POLAR_LINEAR)

        # Convert polar image to HSV for color masking
        polar_hsv = cv2.cvtColor(polar_frame, cv2.COLOR_BGR2HSV)

        # Mask for Red Needle
        mask_red1 = cv2.inRange(polar_hsv, self.lower_red1, self.upper_red1)
        mask_red2 = cv2.inRange(polar_hsv, self.lower_red2, self.upper_red2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)

        # Mask for White Perfect Zone
        mask_white = cv2.inRange(polar_hsv, self.lower_white, self.upper_white)

        # Find Y coordinates (angles) in the unrolled masks
        # Since radius is X and angle is Y, we sum across the X axis (axis=1) to find rows with color
        red_rows = np.where(np.sum(mask_red, axis=1) > 0)[0]
        white_rows = np.where(np.sum(mask_white, axis=1) > 0)[0]

        red_angle = None
        if len(red_rows) > 0:
            # Center of the red needle mass
            red_angle = int(np.mean(red_rows))

        white_start = None
        if len(white_rows) > 0:
            # Start of the white zone
            white_start = white_rows[0]

        return center, polar_frame, red_angle, white_start

    def reset_state(self):
        self.last_red_angle = None
        self.last_time = None
        self.calculated_speed = None
        self.action_taken = False
        self.last_white_start = None
        self.locked_center = None

    def run(self):
        print("Bot started. Press F1 to toggle pause/resume. Ctrl+C to exit.")
        try:
            while self.running:
                if not self.active:
                    time.sleep(0.1)
                    continue

                start_time = time.time()
                frame = self.get_frame()

                center, polar_frame, red_angle, white_start = self.process_frame(frame)

                if center is None or red_angle is None or white_start is None:
                    # If we lose the QTE or don't see the needed elements, reset tracking
                    self.reset_state()
                else:
                    if self.last_red_angle is not None and not self.action_taken:
                        time_delta = start_time - self.last_time
                        if time_delta > 0:
                            # Calculate speed in degrees per second
                            angle_delta = red_angle - self.last_red_angle

                            # Handle wrapping around 360 degrees
                            if angle_delta < -180:
                                angle_delta += 360
                            elif angle_delta > 180:
                                angle_delta -= 360

                            current_speed = angle_delta / time_delta

                            # Reset action taken if Merciless storm moves the white zone
                            if self.last_white_start is not None and abs(white_start - self.last_white_start) > 10:
                                self.action_taken = False
                            self.last_white_start = white_start

                            # Only trust the speed if it's consistently moving (forward or backward)
                            if abs(current_speed) > 50:
                                # Smooth speed calculation (basic moving average)
                                if self.calculated_speed is None:
                                    self.calculated_speed = current_speed
                                else:
                                    self.calculated_speed = (self.calculated_speed * 0.7) + (current_speed * 0.3)

                                # Calculate angular distance to target
                                distance_to_target = white_start - red_angle

                                # Adjust distance based on rotation direction
                                if self.calculated_speed > 0:
                                    if distance_to_target < 0:
                                        distance_to_target += 360
                                else:
                                    if distance_to_target > 0:
                                        distance_to_target -= 360

                                # Calculate exact time until impact
                                time_to_impact = distance_to_target / self.calculated_speed

                                # Include the manual delay/padding offsets
                                offset = self.config["timings"]["reaction_time_padding"] + self.config["timings"]["press_and_release_delay"]
                                adjusted_time = time_to_impact - offset

                                # DEBUG print
                                # print(f"Speed: {self.calculated_speed:.1f} deg/s | Distance: {distance_to_target:.1f} | ETA: {adjusted_time:.4f}s")

                                # ACTION TRIGGER: If within threshold, trigger action.
                                if adjusted_time < 0.03 and adjusted_time > -0.1:
                                    print(f"BULLSEYE! Speed: {self.calculated_speed:.1f} ETA: {adjusted_time:.3f}")

                                    # Hybrid Sleep for sub-millisecond accuracy on Windows
                                    if adjusted_time > 0:
                                        target_time = time.perf_counter() + adjusted_time
                                        # Standard sleep until 2ms before impact
                                        while time.perf_counter() < target_time - 0.002:
                                            time.sleep(0.001)
                                        # Busy-wait the final 2ms for absolute precision
                                        while time.perf_counter() < target_time:
                                            pass

                                    keyboard.send('space')
                                    self.action_taken = True
                                    winsound.Beep(440, 100) # Optional beep to confirm

                    self.last_red_angle = red_angle
                    self.last_time = start_time

                # Small sleep to yield CPU. Adjust lower for faster reactions, higher for less CPU usage
                time.sleep(0.005)

                if self.config["debug_mode"]:
                    if polar_frame is not None:
                        # Draw detection lines on the polar frame
                        if red_angle is not None:
                            cv2.line(polar_frame, (red_angle, 0), (red_angle, polar_frame.shape[0]), (0, 0, 255), 2)
                        if white_start is not None:
                            cv2.line(polar_frame, (white_start, 0), (white_start, polar_frame.shape[0]), (255, 255, 0), 2)

                        cv2.imshow("Polar Unrolled", polar_frame)

                    cv2.imshow("Debug View", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self.running = False

        except KeyboardInterrupt:
            print("Exiting...")
        finally:
            cv2.destroyAllWindows()
            self.sct.close()

if __name__ == "__main__":
    bot = QTEBot()
    bot.run()
