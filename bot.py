import cv2
import numpy as np
import mss
import time
import json
import keyboard

class QTEBot:
    def __init__(self):
        with open('config.json', 'r') as f:
            self.config = json.load(f)

        self.sct = mss.mss()
        self.monitor = self.sct.monitors[1]

        self.scan_w, self.scan_h = 600, 600
        self.scan_rect = {
            "top": int(self.monitor["height"] / 2 - self.scan_h / 2),
            "left": int(self.monitor["width"] / 2 - self.scan_w / 2),
            "width": self.scan_w,
            "height": self.scan_h
        }

        self.qte_center = None
        self.qte_center_local = None

        self.radius = 120
        self.polar_r = self.radius + 20
        self.polar_a = 360

        self.running = True
        self.active = True
        self.debug = self.config.get("debug_mode", False)

        keyboard.on_press_key(self.config["hotkeys"]["toggle_bot"], self.toggle_bot)
        keyboard.on_press_key(self.config["hotkeys"]["debug_mode"], self.toggle_debug)

        self.template = self._create_synthetic_template()

        self.last_needle_angle = None
        self.last_time = None
        self.needle_speed = 0.0

    def _create_synthetic_template(self):
        r = self.radius
        template = np.zeros((r*2, r*2), dtype=np.uint8)
        cv2.circle(template, (r, r), r - 5, 255, 3)
        return template

    def toggle_bot(self, e):
        self.active = not self.active
        print(f"Bot active: {self.active}")

    def toggle_debug(self, e):
        self.debug = not self.debug
        print(f"Debug mode: {self.debug}")

    def find_qte_center(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

        res = cv2.matchTemplate(thresh, self.template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

        if max_val > 0.3:
            cx = max_loc[0] + self.template.shape[1] // 2
            cy = max_loc[1] + self.template.shape[0] // 2
            return (cx, cy)
        return None

    def lock_target(self, cx, cy):
        self.qte_center = (cx, cy)
        r = self.polar_r

        # Original coordinates are relative to the 600x600 scan_rect
        global_cx = self.scan_rect["left"] + cx
        global_cy = self.scan_rect["top"] + cy

        self.scan_rect = {
            "top": global_cy - r,
            "left": global_cx - r,
            "width": r * 2,
            "height": r * 2
        }
        self.qte_center_local = (r, r)

    def unlock_target(self):
        self.qte_center = None
        self.scan_rect = {
            "top": int(self.monitor["height"] / 2 - self.scan_h / 2),
            "left": int(self.monitor["width"] / 2 - self.scan_w / 2),
            "width": self.scan_w,
            "height": self.scan_h
        }
        self.last_needle_angle = None
        self.last_time = None

    def get_color_mask(self, hsv, color_config):
        lower = np.array(color_config["lower"])
        upper = np.array(color_config["upper"])
        mask = cv2.inRange(hsv, lower, upper)

        if "lower_alt" in color_config:
            lower_alt = np.array(color_config["lower_alt"])
            upper_alt = np.array(color_config["upper_alt"])
            mask_alt = cv2.inRange(hsv, lower_alt, upper_alt)
            mask = cv2.bitwise_or(mask, mask_alt)

        return mask

    def precise_sleep(self, duration):
        if duration <= 0:
            return

        target_time = time.perf_counter() + duration
        sleep_time = duration - 0.002

        if sleep_time > 0:
            time.sleep(sleep_time)

        while time.perf_counter() < target_time:
            pass

    def unroll_and_detect(self, frame_bgr):
        if not self.qte_center:
            return None, None, None

        polar = cv2.warpPolar(frame_bgr, (self.polar_r, self.polar_a), self.qte_center_local, self.polar_r, cv2.WARP_POLAR_LINEAR)
        # Rotate to map angle to x-axis
        polar = cv2.rotate(polar, cv2.ROTATE_90_COUNTERCLOCKWISE)

        hsv = cv2.cvtColor(polar, cv2.COLOR_BGR2HSV)

        needle_mask = self.get_color_mask(hsv, self.config["qte_needle_color"])
        target_mask = self.get_color_mask(hsv, self.config["qte_target_color"])

        # Sum along y-axis (radius) to get 1D array of angles (x-axis)
        needle_1d = np.sum(needle_mask, axis=0)
        target_1d = np.sum(target_mask, axis=0)

        needle_angles = np.argwhere(needle_1d > 0)
        target_angles = np.argwhere(target_1d > 0)

        needle_angle = np.mean(needle_angles) if len(needle_angles) > 0 else None

        # For target, we want the start of the target zone depending on needle direction
        # But for now, we just take the center or closest edge
        target_angle = np.mean(target_angles) if len(target_angles) > 0 else None

        return needle_angle, target_angle, polar

    def run(self):
        print("Bot started. Press caps lock to toggle active state.")
        while self.running:
            if not self.active:
                time.sleep(0.1)
                continue

            frame = np.array(self.sct.grab(self.scan_rect))
            # Slice to BGR and ensure memory contiguous
            frame_bgr = np.ascontiguousarray(frame[:, :, :3])

            if self.qte_center is None:
                center = self.find_qte_center(frame_bgr)
                if center is None:
                    if self.debug:
                        cv2.imshow("Debug", frame_bgr)
                        cv2.waitKey(1)
                    time.sleep(0.01)
                    continue
                else:
                    self.lock_target(center[0], center[1])
                    print(f"Target Locked at {self.qte_center}")

            current_time = time.perf_counter()
            needle_angle, target_angle, polar_img = self.unroll_and_detect(frame_bgr)

            if needle_angle is not None and target_angle is not None:
                if self.last_needle_angle is not None and self.last_time is not None:
                    delta_angle = needle_angle - self.last_needle_angle

                    if delta_angle < -180:
                        delta_angle += 360
                    elif delta_angle > 180:
                        delta_angle -= 360

                    delta_time = current_time - self.last_time
                    if delta_time > 0:
                        speed = delta_angle / delta_time

                        if abs(speed) > 10 and abs(speed) < 2000:
                            self.needle_speed = speed

                self.last_needle_angle = needle_angle
                self.last_time = current_time

                if abs(self.needle_speed) > 0:
                    distance = target_angle - needle_angle
                    if distance < 0 and self.needle_speed > 0:
                        distance += 360
                    elif distance > 0 and self.needle_speed < 0:
                        distance -= 360

                    time_to_target = distance / self.needle_speed

                    if 0 < time_to_target < 0.1:
                        print(f"Hitting space! Speed: {self.needle_speed:.2f} deg/s, Time: {time_to_target:.4f}s")
                        self.precise_sleep(time_to_target)
                        keyboard.press_and_release('space')
                        self.unlock_target() # Reset after hit
            else:
                self.unlock_target()

            if self.debug:
                if polar_img is not None:
                    cv2.imshow("Debug - Unrolled", polar_img)
                cv2.imshow("Debug", frame_bgr)
                cv2.waitKey(1)

if __name__ == "__main__":
    bot = QTEBot()
    bot.run()
