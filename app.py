from flask import Flask, render_template, jsonify, request, Response, send_file, make_response, send_from_directory
import pandas as pd
import json
import os
import cv2
import datetime
import time
import numpy as np
import matplotlib
import csv
import io
import platform
import serial
import struct
import threading
import queue
from datetime import datetime as dt
from matplotlib import font_manager
matplotlib.use('Agg')  # ใช้ backend ที่ไม่ต้องการ GUI
import matplotlib.pyplot as plt
from werkzeug.utils import secure_filename
from positions_utils import (
    get_series_for_chart,
    pixel_to_mm,
    AVERAGE_SPEED_WINDOW,
    AVERAGE_SPEED_FPS,
    MOTION_MOVEMENT_THRESHOLD_PX,
)
from color_detection_red import detect_red_objects, calculate_speed_per_frame
from collections import deque

# GPIO ไม่ได้ใช้งานแล้ว - ตัด limit switch ออก

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

# สร้างโฟลเดอร์ที่จำเป็นสำหรับฟังก์ชันกล้อง/เฟรม
os.makedirs('uploads', exist_ok=True)
# ไม่สร้างโฟลเดอร์ frames แล้ว - ใช้เฉพาะ frames_round_N
# Motion trimming parameters
MOTION_HORIZONTAL_THRESHOLD_PX = 3.0
MOTION_MEDIAN_WINDOW = 3
MOTION_REQUIRED_STILL_FRAMES = 2
MOTION_KEEP_FRAMES_BEFORE_START = 1
# กำหนดฟังก์ชันเลือกฟอนต์ที่รองรับภาษาไทย
def configure_thai_font():
    """Attempt to configure a font that supports Thai characters; fall back to DejaVu Sans if unavailable"""
    plt.rcParams['axes.unicode_minus'] = False
    candidates = [
        ('Noto Sans Thai', None),
        ('Sarabun', None),
        ('TH Sarabun New', None),
        ('Tahoma', 'C\\Windows\\Fonts\\tahoma.ttf'),
        ('Angsana New', None),
    ]
    try:
        system_fonts = {f.name for f in font_manager.fontManager.ttflist}
        for name, path in candidates:
            if path and os.path.exists(path):
                try:
                    font_manager.fontManager.addfont(path)
                except Exception:
                    pass
                plt.rcParams['font.family'] = name
                return
            if name in system_fonts:
                plt.rcParams['font.family'] = name
                return
    except Exception:
        pass
    plt.rcParams['font.family'] = 'DejaVu Sans'

# อ่านข้อมูลจาก CSV
def load_data():
    df = pd.read_csv('infrared_speed_data.csv')

    # ลบแถวที่ไม่มีข้อมูล (NaN หรือ empty)
    df = df.dropna()
    df = df[df['Round'].notna()]

    # แปลงข้อมูล Round เป็น int และกรองข้อมูลที่ valid
    try:
        df['Round'] = df['Round'].astype(int)
    except:
        # หากไม่สามารถแปลงได้ ให้ส่งคืน dict ว่าง
        return {}

    # แยกข้อมูลแต่ละรอบ
    rounds_data = {}
    for _, row in df.iterrows():
        try:
            round_num = int(row['Round'])
            # ตรวจสอบว่าข้อมูลในแถวนั้นมีค่า valid หรือไม่
            if not pd.isna(row['Speed_S1-S2(cm/s)']) and not pd.isna(row['Speed_S1-S5(cm/s)']):
                rounds_data[round_num] = row.to_dict()
        except (ValueError, TypeError):
            continue

    # รวมข้อมูลจากไฟล์ retract.csv หากมีอยู่
    try:
        if os.path.exists('retract.csv'):
            rt_df = pd.read_csv('retract.csv')
            if 'Round' in rt_df.columns and 'Retract' in rt_df.columns:
                rt_df = rt_df.dropna()
                rt_df['Round'] = rt_df['Round'].astype(int)
                retract_map = {int(r): v for r, v in zip(rt_df['Round'], rt_df['Retract'])}
                for r in rounds_data.keys():
                    if r in retract_map:
                        rounds_data[r]['Retract'] = retract_map[r]
    except Exception:
        # ไม่ให้ API ล่ม หากอ่านไฟล์เสริมไม่ได้
        pass

    return rounds_data

@app.route('/')
def index():
    # เปลี่ยนหน้าแรกเป็นหน้ากล้อง
    return render_template('camera_base.html')

@app.route('/api/data')
def get_data():
    data = load_data()
    return jsonify(data)

@app.route('/speed_analysis')
def speed_analysis():
    return render_template('speed_analysis.html')

## ปิดใช้งานหน้า comparison และ heatmap ตามความต้องการล่าสุด

# ====================== Camera Module (Integrated) ======================

class CameraManager:
    def __init__(self):
        self.camera = None
        self.is_recording = False
        self.video_writer = None
        self.recording_start_time = None
        self.frame_count = 0
        self.latest_frame = None
        self.camera_active = False
        self.record_lock = threading.Lock()
        self.stop_worker = None
        self.frame_buffer = deque(maxlen=90)
        self.buffer_lock = threading.Lock()
        self.capture_thread = None
        self.capture_stop_event = None
        self.pre_roll_seconds = 0.5  # ระยะเวลาย้อนหลังที่อยากเก็บ (วินาที)

    def initialize_camera(self):
        try:
            if self.camera is not None:
                self.camera.release()
                self.camera = None
                time.sleep(0.1)

            # ตรวจสอบ OS และเลือก backend ที่เหมาะสม
            system = platform.system()
            if system == 'Windows':
                # Windows: ใช้ DirectShow
                backend = cv2.CAP_DSHOW
                print("Detected Windows - using DirectShow backend")
            elif system == 'Linux':
                # Linux/Raspberry Pi: ใช้ V4L2
                backend = cv2.CAP_V4L2
                print("Detected Linux/Raspberry Pi - using V4L2 backend")
            else:
                # macOS หรืออื่นๆ: ใช้ default
                backend = cv2.CAP_ANY
                print(f"Detected {system} - using default backend")

            for attempt in range(3):
                try:
                    self.camera = cv2.VideoCapture(0, backend)
                    if self.camera.isOpened():
                        print(f"Camera opened successfully on attempt {attempt + 1}")
                        break
                    else:
                        self.camera.release()
                        self.camera = None
                        if attempt < 2:
                            time.sleep(0.3)
                except Exception as e:
                    print(f"Attempt {attempt + 1} failed: {e}")
                    if self.camera:
                        self.camera.release()
                        self.camera = None
                    if attempt < 2:
                        time.sleep(0.3)

            if not self.camera or not self.camera.isOpened():
                print("Failed to open camera after all attempts")
                return False

            # ตั้งค่ากล้อง
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera.set(cv2.CAP_PROP_FPS, 30)  # ตั้งค่า 30 FPS เพื่อความเสถียร
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            print("Camera initialized successfully")
            self.camera_active = True
            self._start_capture_thread()
            return True
        except Exception as e:
            print(f"Error initializing camera: {e}")
            if self.camera:
                self.camera.release()
                self.camera = None
            return False

    def _start_capture_thread(self):
        if self.capture_thread and self.capture_thread.is_alive():
            return
        self.capture_stop_event = threading.Event()
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

    def _stop_capture_thread(self):
        if self.capture_thread and self.capture_thread.is_alive():
            if self.capture_stop_event:
                self.capture_stop_event.set()
            self.capture_thread.join(timeout=1.0)
        self.capture_thread = None
        self.capture_stop_event = None

    def _capture_loop(self):
        consecutive_errors = 0
        while self.camera_active and self.capture_stop_event and not self.capture_stop_event.is_set():
            if not self.camera or not self.camera.isOpened():
                time.sleep(0.02)
                continue

            ret, frame = self.camera.read()
            if not ret or frame is None:
                consecutive_errors += 1
                time.sleep(0.01)
                if consecutive_errors >= 5:
                    time.sleep(0.2)
                continue

            consecutive_errors = 0
            frame_copy = frame.copy()

            with self.buffer_lock:
                self.latest_frame = frame_copy
                self.frame_buffer.append(frame_copy)

            with self.record_lock:
                if self.is_recording and self.video_writer:
                    try:
                        self.video_writer.write(frame_copy)
                    except Exception as e:
                        print(f"⚠️ Video write error: {e}")
                        try:
                            self.video_writer.release()
                        except Exception:
                            pass
                        self.video_writer = None
                        self.is_recording = False

            time.sleep(0.001)

    def release_camera(self):
        """Release the camera and clean up resources"""
        self.camera_active = False
        
        # หยุดบันทึกก่อน (รอให้เสร็จ)
        self.stop_recording_background(wait=True)
        self._stop_capture_thread()
        
        # Release video writer ถ้ายังมี
        with self.record_lock:
            if self.video_writer:
                try:
                    self.video_writer.release()
                except:
                    pass
                finally:
                    self.video_writer = None
        
        # Release camera
        if self.camera:
            try:
                # ล้าง buffer ก่อน release
                for _ in range(3):
                    try:
                        self.camera.read()
                    except:
                        break
                self.camera.release()
                time.sleep(0.2)  # เพิ่มเวลาให้ camera release
            except Exception as e:
                print(f"⚠️ Camera release error: {e}")
            finally:
                self.camera = None
        
        print("✅ Camera released and resources cleaned up")
        self.latest_frame = None
        self.frame_count = 0
        with self.buffer_lock:
            self.frame_buffer.clear()


    def get_frame(self):
        """Read the latest frame from the camera (fetched from the capture thread)"""
        if not self.camera_active:
            return None

        with self.buffer_lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def reconnect_camera(self):
        """Reconnect the camera when the connection is lost"""
        try:
            print("🔄 Reconnecting camera...")
            self.camera_active = False
            self._stop_capture_thread()
            # Release camera เก่า
            if self.camera:
                try:
                    self.camera.release()
                except:
                    pass
                self.camera = None
            time.sleep(0.5)  # รอสักครู่ก่อน reconnect
            
            with self.buffer_lock:
                self.frame_buffer.clear()
                self.latest_frame = None
            
            # Initialize ใหม่
            if self.initialize_camera():
                print("✅ Camera reconnect successful")
                return True
            else:
                print("❌ Camera reconnect failed")
                return False
        except Exception as e:
            print(f"❌ Camera reconnect error: {e}")
            return False

    def start_recording(self):
        with self.record_lock:
            if self.is_recording:
                return False
        
        if not self.camera or not self.camera.isOpened():
            print("⚠️ Camera is not open - attempting to reconnect...")
            if not self.reconnect_camera():
                return False
        
        # รอให้มีเฟรมล่าสุดจาก capture thread
        frame_for_size = None
        wait_start = time.time()
        while time.time() - wait_start < 1.0:
            with self.buffer_lock:
                if self.latest_frame is not None:
                    frame_for_size = self.latest_frame.copy()
                    break
            time.sleep(0.01)
        if frame_for_size is None:
            print("❌ No camera frames available to start recording")
            return False
        
        height, width = frame_for_size.shape[:2]
        if width <= 0 or height <= 0:
            print("❌ Invalid frame size")
            return False
        
        recording_fps = 30
        video_filename = "seat_belt_test.mp4"
        
        with self.buffer_lock:
            pre_frames = list(self.frame_buffer)
        
        started = False
        try:
            with self.record_lock:
                if self.is_recording:
                    return False
                
                if self.video_writer:
                    try:
                        self.video_writer.release()
                    except:
                        pass
                    self.video_writer = None
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.video_writer = cv2.VideoWriter(video_filename, fourcc, recording_fps, (width, height))
                if self.video_writer and self.video_writer.isOpened():
                    max_pre_frames = int(self.pre_roll_seconds * recording_fps)
                    if pre_frames and max_pre_frames > 0:
                        frames_to_write = pre_frames[-max_pre_frames:]
                        if frames_to_write:
                            print(f"🎞️ Added {len(frames_to_write)} pre-roll frames before starting recording")
                            for frame in frames_to_write:
                                self.video_writer.write(frame)
                    self.is_recording = True
                    self.recording_start_time = datetime.datetime.now()
                    print(f"Recording started at {recording_fps} FPS")
                    started = True
                    # Auto-stop after 2 seconds to limit clip length
                    self.stop_recording_with_delay(delay_seconds=2.0)
                else:
                    self.video_writer = None
                    return False
        except Exception as e:
            print(f"Error starting recording: {e}")
            return False
        
        if not started:
            return False
        
        return True

    def stop_recording(self):
        """Stop video recording with improved stability and safety"""
        with self.record_lock:
            if not self.is_recording:
                return True  # ถ้ายังไม่ได้บันทึก ให้ return True

            self.is_recording = False
            writer = self.video_writer
            self.video_writer = None
            self.recording_start_time = None

        try:
            if writer:
                writer.release()
                print("✅ Video writer released successfully")
        except Exception as e:
            print(f"⚠️ Video writer release error: {e}")

        print("✅ Video recording stopped successfully")
        return True

    def stop_recording_background(self, wait=False):
        """Stop recording in a background thread to reduce UI waiting time"""
        with self.record_lock:
            if self.stop_worker and self.stop_worker.is_alive():
                worker = self.stop_worker
            else:
                if not self.is_recording:
                    return False

                def _worker():
                    try:
                        self.stop_recording()
                    finally:
                        with self.record_lock:
                            self.stop_worker = None

                worker = threading.Thread(target=_worker, daemon=True)
                self.stop_worker = worker
                worker.start()

        if wait and worker:
            worker.join()
        return True

    def stop_recording_with_delay(self, delay_seconds=0.0):
        """Stop recording after a short delay (post-roll)"""
        def _delayed_stop():
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            self.stop_recording()

        threading.Thread(target=_delayed_stop, daemon=True).start()
        return True

    def take_photo(self):
        if not self.latest_frame is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"photo_{timestamp}.jpg"
            success = cv2.imwrite(filename, self.latest_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            return filename if success else None
        return None


class VideoFrameCounter:
    def count_frames(self, video_path):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return {
                'total_frames': total_frames,
                'fps': fps,
                'duration': duration,
                'width': width,
                'height': height,
                'file_path': video_path,
                'file_size_mb': os.path.getsize(video_path) / (1024 * 1024)
            }
        finally:
            cap.release()

    def extract_frames_to_jpg(self, video_path, output_dir=None, quality=100):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if output_dir is None:
            raise ValueError("output_dir is required (the legacy 'frames' folder is deprecated; use frames_round_N instead)")
        os.makedirs(output_dir, exist_ok=True)
        for filename in os.listdir(output_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                try:
                    os.remove(os.path.join(output_dir, filename))
                except:
                    pass
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
        frame_count = 0
        saved_count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1
                frame_filename = f"frame_{frame_count:06d}.jpg"
                frame_path = os.path.join(output_dir, frame_filename)
                success = cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if success:
                    saved_count += 1
        finally:
            cap.release()
        return {
            'total_frames_processed': frame_count,
            'frames_saved': saved_count,
            'output_directory': output_dir,
            'success_rate': (saved_count / frame_count * 100) if frame_count > 0 else 0
        }


# ====================== Red Object Speed Analysis ======================
# ฟังก์ชันตรวจจับสีถูกย้ายไปยัง color_detection.py แล้ว
# Import จาก color_detection module


def _extract_centroids_from_frame_data(frame_data):
    centroids = []
    for idx, f in enumerate(frame_data):
        centroid = None
        if f.get('red_objects_count', 0) > 0 and f.get('red_objects'):
            center = f['red_objects'][0].get('center')
            if center and len(center) >= 2:
                centroid = (float(center[0]), float(center[1]))
        centroids.append({
            'index': idx,
            'frame_number': f['frame_number'],
            'filename': f.get('filename'),
            'centroid': centroid,
        })
    return centroids


def _apply_median_filter_to_centroids(centroids, window_size=MOTION_MEDIAN_WINDOW):
    filtered = []
    half = max(1, window_size) // 2
    for i, entry in enumerate(centroids):
        if entry['centroid'] is None:
            filtered.append(None)
            continue
        xs = []
        ys = []
        for j in range(max(0, i - half), min(len(centroids), i + half + 1)):
            c = centroids[j]['centroid']
            if c is not None:
                xs.append(c[0])
                ys.append(c[1])
        if xs and ys:
            filtered.append((float(np.median(xs)), float(np.median(ys))))
        else:
            filtered.append(entry['centroid'])
    return filtered


def _calculate_motion_samples(centroids, filtered_centroids):
    from math import hypot

    samples = []
    for idx in range(1, len(centroids)):
        prev = filtered_centroids[idx - 1]
        curr = filtered_centroids[idx]
        if prev is None or curr is None:
            samples.append({
                'frame_idx': idx,
                'filename': centroids[idx]['filename'],
                'dist': None,
                'dx': None,
                'dy': None,
            })
            continue
        dx = curr[0] - prev[0]
        dy = curr[1] - prev[1]
        dist = hypot(dx, dy)
        samples.append({
            'frame_idx': idx,
            'filename': centroids[idx]['filename'],
            'dist': dist,
            'dx': abs(dx),
            'dy': abs(dy),
        })
    return samples


def _find_motion_bounds(samples):
    if not samples:
        return None

    # หา start_idx โดยตรวจสอบว่ามีการเคลื่อนที่ต่อเนื่องกันอย่างน้อย 2 เฟรมติดกัน
    # เพื่อลดปัญหา false positive จาก noise หรือการตรวจจับผิดพลาด
    start_idx = None
    consecutive_moving = 0
    required_moving_frames = 2  # ต้องการการเคลื่อนที่ต่อเนื่องกัน 2 เฟรม
    
    for i, sample in enumerate(samples):
        if (
            sample['dist'] is not None
            and sample['dx'] is not None
            and sample['dist'] >= MOTION_MOVEMENT_THRESHOLD_PX
            and sample['dx'] >= MOTION_HORIZONTAL_THRESHOLD_PX
        ):
            consecutive_moving += 1
            if consecutive_moving >= required_moving_frames:
                # ย้อนกลับไปหาเฟรมแรกที่เริ่มเคลื่อนที่ (เฟรมก่อนหน้านี้ 1 เฟรม)
                start_idx = samples[max(0, i - required_moving_frames + 1)]['frame_idx']
                break
        else:
            # ถ้าไม่เคลื่อนที่ ให้ reset counter
            consecutive_moving = 0

    if start_idx is None:
        return None

    # หา end_idx โดยตรวจสอบว่าหยุดเคลื่อนที่ต่อเนื่องกันอย่างน้อย MOTION_REQUIRED_STILL_FRAMES เฟรม
    # และตรวจสอบว่าเคลื่อนที่ช้า (dx < threshold) ต่อเนื่องกันหลายเฟรม
    consecutive_still = 0
    last_moving_idx = start_idx
    end_idx = None
    
    # ใช้ threshold ที่ผ่อนคลายลงเล็กน้อยเพื่อหลีกเลี่ยงการตัดเฟรมที่ยังควรเก็บไว้
    # แต่ยังคงเข้มงวดพอที่จะรู้ว่าหยุดจริงๆ
    still_threshold_dx = MOTION_HORIZONTAL_THRESHOLD_PX * 0.8  # ผ่อนคลายลง 20%
    still_threshold_dist = MOTION_MOVEMENT_THRESHOLD_PX * 0.8  # ผ่อนคลายลง 20%

    start_search = max(0, start_idx - 1)
    for sample in samples[start_search:]:
        idx = sample['frame_idx']
        dist = sample['dist']
        dx = sample['dx']

        if dist is None or dx is None:
            # ถ้าไม่มีข้อมูล ไม่ควรตัดเฟรมออกทันที เพราะอาจเป็นการตรวจจับผิดพลาดชั่วคราว
            # ให้ข้ามไปก่อน แต่ไม่นับว่า "หยุด" จนกว่าจะมีข้อมูลชัดเจน
            continue

        # ตรวจสอบว่าหยุดจริงๆ โดยดูทั้ง dx และ dist
        # หยุดเมื่อ dx < threshold และ dist < threshold
        is_still = dx < still_threshold_dx and dist < still_threshold_dist

        if is_still:
            consecutive_still += 1
            if consecutive_still == 1:
                # บันทึกเฟรมสุดท้ายที่ยังเคลื่อนที่ (เฟรมก่อนหน้านี้ 1 เฟรม)
                # เพราะ sample[idx] = ระยะจาก idx-1 -> idx
                # ถ้า idx หยุด แสดงว่า idx-1 เป็นเฟรมสุดท้ายที่ยังเคลื่อนที่
                last_moving_idx = max(idx - 1, start_idx)
            if consecutive_still >= MOTION_REQUIRED_STILL_FRAMES:
                end_idx = last_moving_idx
                break
        else:
            # ถ้ายังเคลื่อนที่อยู่ ให้ reset counter และอัปเดต last_moving_idx
            consecutive_still = 0
            # อัปเดต last_moving_idx เป็นเฟรมปัจจุบัน เพราะยังเคลื่อนที่อยู่
            last_moving_idx = idx

    if end_idx is None:
        # ถ้ายังไม่พบการหยุด ให้ใช้เฟรมสุดท้าย (ไม่ตัดเฟรม)
        end_idx = samples[-1]['frame_idx']

    return start_idx, end_idx


def _delete_frames_not_in_set(frames_dir, keep_filenames):
    if not frames_dir or not keep_filenames:
        return
    try:
        for filename in os.listdir(frames_dir):
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            if filename not in keep_filenames:
                path = os.path.join(frames_dir, filename)
                try:
                    os.remove(path)
                except Exception as exc:
                    print(f"⚠️ Unable to delete frame {path}: {exc}")
    except Exception as exc:
        print(f"⚠️ Unable to clean frames for {frames_dir}: {exc}")


def _apply_motion_based_trimming(frame_data, all_speeds, frames_dir, trim_source_frames=False):
    centroids = _extract_centroids_from_frame_data(frame_data)
    if not centroids:
        return frame_data, all_speeds, None

    filtered_centroids = _apply_median_filter_to_centroids(centroids)
    samples = _calculate_motion_samples(centroids, filtered_centroids)
    bounds = _find_motion_bounds(samples)

    if not bounds:
        return frame_data, all_speeds, None

    start_idx, end_idx = bounds
    keep_start_idx = max(0, start_idx - MOTION_KEEP_FRAMES_BEFORE_START)
    min_required_end_idx = start_idx + AVERAGE_SPEED_WINDOW - 1
    
    # ปรับปรุงการตัดเฟรมให้เก็บเฟรมมากขึ้น เพื่อหลีกเลี่ยงการตัดเฟรมที่ยังควรเก็บไว้
    # ถ้าวัตถุหยุดจริงๆ (end_idx ถูกตรวจพบแล้วและไม่ใช่เฟรมสุดท้าย)
    # ให้เก็บเฟรมเพิ่มขึ้น 3 เฟรมหลังการหยุด เพื่อให้แน่ใจว่าไม่ตัดเฟรมที่สำคัญ
    if end_idx is not None and end_idx < len(frame_data) - 1:
        # วัตถุหยุดจริงๆ ให้เก็บเพิ่ม 3 เฟรมหลัง end_idx เพื่อให้ครอบคลุม
        # end_idx เป็นเฟรมสุดท้ายที่ยังเคลื่อนที่ ดังนั้นเก็บเพิ่ม 3 เฟรมเพื่อ buffer
        keep_end_idx = min(len(frame_data) - 1, end_idx + 3)
    else:
        # ถ้ายังไม่พบการหยุด (end_idx เป็นเฟรมสุดท้าย) ให้เก็บทุกเฟรม
        # หรืออย่างน้อยเก็บตาม min_required_end_idx
        keep_end_idx = min(
            len(frame_data) - 1,
            max(end_idx if end_idx is not None else len(frame_data) - 1, keep_start_idx, min_required_end_idx)
        )

    frames_to_keep_indices = set(range(keep_start_idx, keep_end_idx + 1))
    filtered_frames = [f for idx, f in enumerate(frame_data) if idx in frames_to_keep_indices]
    frame_numbers_to_keep = {f['frame_number'] for f in filtered_frames}
    filtered_speeds = [s for s in all_speeds if s['frame_number'] in frame_numbers_to_keep]

    if trim_source_frames:
        keep_filenames = {f['filename'] for f in filtered_frames if f.get('filename')}
        _delete_frames_not_in_set(frames_dir, keep_filenames)
        print(f"✂️  Trimmed {frames_dir} to frames {keep_start_idx + 1} - {keep_end_idx + 1}")

    motion_info = {
        'motion_start_frame_number': frame_data[start_idx]['frame_number'],
        'motion_end_frame_number': frame_data[end_idx]['frame_number'],
        'keep_start_idx': keep_start_idx,
        'keep_end_idx': keep_end_idx,
    }

    return filtered_frames, filtered_speeds, motion_info


def analyze_red_speed_and_create_graph(frames_dir="frames", csv_output=None, trim_source_frames=False):
    """Analyze the speed of red objects and generate graphs.

    Args:
        frames_dir: Directory containing frame images.
        csv_output: CSV file for storing results (defaults to frame_green_possition.csv when None).
        trim_source_frames: If True, remove frames outside the detected motion window from the source directory.
    """
    frame_data = []
    all_speeds = []
    frame_files = []
    
    # หาไฟล์เฟรมส์ทั้งหมด
    if not os.path.exists(frames_dir):
        return None, None, f"Folder not found: {frames_dir}"
    
    for filename in sorted(os.listdir(frames_dir)):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            frame_files.append(filename)
    
    if not frame_files:
        return None, None, f"No frame files found in {frames_dir}"
    
    prev_objects = None
    prev_position = None  # สำหรับ tracking
    
    # วิเคราะห์แต่ละเฟรม
    for i, filename in enumerate(frame_files):
        filepath = os.path.join(frames_dir, filename)
        
        try:
            img = cv2.imread(filepath)
            if img is None:
                continue
            
            height, width, channels = img.shape
            
            # ตรวจจับวัตถุสีแดงพร้อม tracking
            red_objects = detect_red_objects(img, prev_position)
            
            # ถ้าไม่พบ ให้ fallback ตรวจจับแบบไม่ใช้ prev_position
            # detect_red_objects จะตรวจสอบสีแดงให้แล้ว ไม่ต้อง validate เพิ่ม
            # ใช้ red_objects โดยตรงจาก detect_red_objects เพื่อให้ข้อมูลตรงกับ frames_with_ruler
            if not red_objects:
                red_objects = detect_red_objects(img, None)
            
            speeds = []
            if prev_objects is not None:
                speeds = calculate_speed_per_frame(prev_objects, red_objects)
            
            # เก็บข้อมูลเฟรม (แปลง numpy arrays เป็น list)
            red_objects_serializable = []
            for obj in red_objects:
                red_objects_serializable.append({
                    'center': obj['center'],
                    'area': float(obj['area']),
                    'bbox': obj['bbox']
                })
            
            speeds_serializable = []
            for speed in speeds:
                speeds_serializable.append({
                    'object_id': speed['object_id'],
                    'start_position': speed['start_position'],
                    'end_position': speed['end_position'],
                    'dx': float(speed['dx']),
                    'dy': float(speed['dy']),
                    'distance': float(speed['distance']),
                    'speed': float(speed['speed']),
                    'area_change': float(speed['area_change'])
                })
            
            frame_info = {
                'frame_number': i + 1,
                'filename': filename,
                'width': width,
                'height': height,
                'red_objects_count': len(red_objects),
                'red_objects': red_objects_serializable,
                'speeds': speeds_serializable,
                'total_speed': float(sum([s['speed'] for s in speeds])),
                'avg_speed': float(np.mean([s['speed'] for s in speeds])) if speeds else 0,
                'max_speed': float(max([s['speed'] for s in speeds])) if speeds else 0,
                'min_speed': float(min([s['speed'] for s in speeds])) if speeds else 0,
                'file_size': os.path.getsize(filepath)
            }
            
            frame_data.append(frame_info)
            
            # เก็บข้อมูลความเร็วทั้งหมด
            for speed in speeds:
                all_speeds.append({
                    'frame_number': i + 1,
                    'filename': filename,
                    'object_id': speed['object_id'],
                    'start_x': speed['start_position'][0],
                    'start_y': speed['start_position'][1],
                    'end_x': speed['end_position'][0],
                    'end_y': speed['end_position'][1],
                    'dx': float(speed['dx']),
                    'dy': float(speed['dy']),
                    'distance': float(speed['distance']),
                    'speed': float(speed['speed']),
                    'area_change': float(speed['area_change'])
                })
            
            # อัปเดตตำแหน่งสำหรับ tracking
            if red_objects:
                prev_position = red_objects[0]['center']
            elif prev_objects:
                prev_position = prev_objects[0]['center'] if prev_objects else None
            
            prev_objects = red_objects
                
        except Exception as e:
            continue
    
    motion_info = None
    if frame_data:
        frame_data, all_speeds, motion_info = _apply_motion_based_trimming(
            frame_data,
            all_speeds,
            frames_dir,
            trim_source_frames=trim_source_frames
        )

    # บันทึกข้อมูลตำแหน่งลง CSV
    if csv_output and frame_data:
        try:
            # ตรวจสอบว่ามีข้อมูล motion_info อยู่แล้วหรือไม่ (ถ้ามี ให้ใช้ค่าจาก CSV เก่า)
            motion_start_frame = None
            motion_end_frame = None
            if os.path.exists(csv_output):
                try:
                    df_existing = pd.read_csv(csv_output)
                    if 'motion_start_frame' in df_existing.columns and 'motion_end_frame' in df_existing.columns:
                        motion_start_frame = df_existing['motion_start_frame'].iloc[0] if len(df_existing) > 0 else None
                        motion_end_frame = df_existing['motion_end_frame'].iloc[0] if len(df_existing) > 0 else None
                        if pd.notna(motion_start_frame) and pd.notna(motion_end_frame):
                            print(f"📌 Using existing motion frames from CSV: {motion_start_frame} to {motion_end_frame}")
                except Exception as e:
                    print(f"⚠️ Error reading existing CSV: {e}")
            
            # ถ้าไม่มีข้อมูลใน CSV หรือ motion_info มีค่าใหม่ ให้ใช้ค่าจาก motion_info
            if motion_info and isinstance(motion_info, dict):
                new_motion_start = motion_info.get('motion_start_frame_number')
                new_motion_end = motion_info.get('motion_end_frame_number')
                if new_motion_start is not None and new_motion_end is not None:
                    # ใช้ค่าจาก motion_info (คำนวณใหม่)
                    motion_start_frame = new_motion_start
                    motion_end_frame = new_motion_end
                    print(f"📊 Calculated new motion frames: {motion_start_frame} to {motion_end_frame}")
            
            rows = []
            for idx, f in enumerate(frame_data, start=1):
                distance_from_right = 0.0
                if f.get('red_objects_count', 0) > 0 and f.get('red_objects'):
                    obj = f['red_objects'][0]
                    cx = obj['center'][0]
                    distance_pixel = f['width'] - cx
                    distance_from_right = pixel_to_mm(distance_pixel)
                row = {
                    'frame': idx,
                    'distance_from_right': distance_from_right
                }
                # เพิ่ม motion_start_frame และ motion_end_frame ในแถวแรกเท่านั้น
                if idx == 1:
                    if motion_start_frame is not None:
                        row['motion_start_frame'] = motion_start_frame
                    if motion_end_frame is not None:
                        row['motion_end_frame'] = motion_end_frame
                rows.append(row)
            
            if rows:
                df = pd.DataFrame(rows)
                df['distance_from_right'] = pd.to_numeric(df['distance_from_right'], errors='coerce').round(3)
                df['speed_mm_per_s'] = df['distance_from_right'].diff().fillna(0.0) * AVERAGE_SPEED_FPS
                df['speed_mm_per_s'] = df['speed_mm_per_s'].round(3)
                
                # เติม motion_start_frame และ motion_end_frame ให้ทุกแถว (ใช้ค่าจากแถวแรก)
                if 'motion_start_frame' in df.columns:
                    df['motion_start_frame'] = df['motion_start_frame'].ffill().bfill()
                if 'motion_end_frame' in df.columns:
                    df['motion_end_frame'] = df['motion_end_frame'].ffill().bfill()
                
                df.to_csv(csv_output, index=False)
                print(f"✅ Saved data to {csv_output} ({len(rows)} rows, พร้อมคอลัมน์ความเร็ว)")
        except Exception as e:
            print(f"⚠️ Unable to save CSV: {e}")
    
    return frame_data, all_speeds, motion_info

# สร้าง instance สำหรับใช้งานใน API
camera_manager = CameraManager()
frame_counter = VideoFrameCounter()

# Views
@app.route('/camera')
def camera_index():
    # ใช้เลย์เอาต์หลักของระบบ
    return render_template('camera_base.html')

@app.route('/camera/frames')
def camera_frames():
    # ใช้เลย์เอาต์หลักของระบบ
    return render_template('frames_base.html')

# Streaming
@app.route('/camera/video_feed')
def camera_video_feed():
    def generate():
        while camera_manager.camera_active:
            frame = camera_manager.get_frame()
            if frame is not None:
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.025)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Camera control APIs
@app.route('/camera/api/camera/start')
def start_camera():
    try:
        if camera_manager.camera_active:
            return jsonify({'success': True, 'message': 'กล้องเปิดอยู่แล้ว'})
        success = camera_manager.initialize_camera()
        if success:
            return jsonify({'success': True, 'message': 'เปิดกล้องสำเร็จ'})
        else:
            return jsonify({'success': False, 'error': 'ไม่สามารถเปิดกล้องได้ กรุณาตรวจสอบว่ากล้องไม่ได้ใช้งานโดยโปรแกรมอื่น'})
    except Exception as e:
        return jsonify({'success': False, 'error': f'ข้อผิดพลาด: {str(e)}'})

@app.route('/camera/api/camera/stop')
def stop_camera():
    try:
        camera_manager.release_camera()
        return jsonify({'success': True, 'message': 'ปิดกล้องแล้ว'})
    except Exception as e:
        return jsonify({'success': False, 'error': f'ข้อผิดพลาด: {str(e)}'})

@app.route('/camera/api/camera/status')
def camera_status():
    try:
        status = {
            'camera_active': camera_manager.camera_active,
            'is_recording': camera_manager.is_recording
        }
        return jsonify({'success': True, 'status': status})
    except Exception as e:
        return jsonify({'success': False, 'error': f'ข้อผิดพลาด: {str(e)}'})

@app.route('/camera/api/camera/photo')
def take_photo():
    filename = camera_manager.take_photo()
    return jsonify({'success': filename is not None, 'filename': filename})

@app.route('/camera/api/camera/recording/start')
def start_recording():
    try:
        # ตรวจสอบสถานะก่อนเริ่ม
        if camera_manager.is_recording:
            return jsonify({'success': False, 'error': 'Recording already in progress'}), 400
        
        success = camera_manager.start_recording()
        if success:
            return jsonify({'success': True, 'message': 'Recording started successfully'})
        else:
            return jsonify({'success': False, 'error': 'Unable to start recording'}), 500
    except Exception as e:
        print(f"❌ API start_recording error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'Error occurred: {str(e)}'}), 500

@app.route('/camera/api/camera/recording/status')
def recording_status():
    """Check recording status"""
    try:
        return jsonify({
            'success': True,
            'is_recording': camera_manager.is_recording,
            'recording_start_time': camera_manager.recording_start_time.isoformat() if camera_manager.recording_start_time else None
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/camera/api/camera/recording/stop')
def stop_recording():
    """Stop video recording with improved responsiveness"""
    try:
        started = camera_manager.stop_recording_background()
        if not started:
            return jsonify({'success': True, 'message': 'Not currently recording'})
        return jsonify({'success': True, 'message': 'Recording stopped successfully'})
        
    except Exception as e:
        print(f"❌ API stop_recording error: {e}")
        import traceback
        traceback.print_exc()
        # ยังคงพยายามหยุดบันทึกแม้เกิด error
        try:
            camera_manager.is_recording = False
            camera_manager.recording_start_time = None
            if camera_manager.video_writer:
                try:
                    camera_manager.video_writer.release()
                except:
                    pass
                camera_manager.video_writer = None
        except:
            pass
        # ยังคง return success เพื่อให้ UI รู้ว่าหยุดแล้ว
        return jsonify({'success': True, 'message': 'Recording stopped successfully (with errors)'})

# Limit Switch APIs
# Video analysis APIs
@app.route('/camera/api/video/analyze', methods=['POST'])
def analyze_video():
    try:
        if 'video' not in request.files:
            video_path = "seat_belt_test.mp4"
            if not os.path.exists(video_path):
                return jsonify({'success': False, 'error': 'Video file not found'})
        else:
            file = request.files['video']
            if file.filename == '':
                return jsonify({'success': False, 'error': 'No file selected'})
            filename = secure_filename(file.filename)
            video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(video_path)
        video_info = frame_counter.count_frames(video_path)
        return jsonify({'success': True, 'video_info': video_info})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/camera/api/video/extract_frames', methods=['POST'])
def extract_frames():
    try:
        data = request.get_json()
        video_path = data.get('video_path', 'seat_belt_test.mp4')
        quality = data.get('quality', 100)
        if not os.path.exists(video_path):
            return jsonify({'success': False, 'error': 'Video file not found'})
        
        # ใช้ increment_round() เพื่อให้รอบใหม่ต่อจากรอบล่าสุด (ไม่แทรกรอบที่ลบไป)
        next_round = increment_round()
        base_name = "frames_round_"
        output_dir = f"{base_name}{next_round}"
        
        result = frame_counter.extract_frames_to_jpg(video_path, output_dir, quality)
        result["output_dir"] = output_dir  # ส่งกลับชื่อโฟลเดอร์ที่สร้างใหม่ให้ frontend ทราบ
        
        # วิเคราะห์การเคลื่อนที่ของวัตถุสีแดง (ใช้หลักเดียวกับการตัดเฟรมตอน Start Analysis)
        motion_frames_count = 0
        motion_info = None
        try:
            # วิเคราะห์เฟรมเพื่อหาการเคลื่อนที่ (ไม่ต้อง trim_source_frames)
            frame_data, all_speeds, motion_info = analyze_red_speed_and_create_graph(
                frames_dir=output_dir,
                csv_output=None,  # ไม่ต้องบันทึก CSV ตอน extract
                trim_source_frames=False  # ไม่ต้องลบเฟรม
            )
            
            # คำนวณจำนวนเฟรมที่เคลื่อนที่
            if motion_info:
                # motion_info มี keep_start_idx และ keep_end_idx แต่เราต้องการจำนวนเฟรมที่เคลื่อนที่จริงๆ
                # ใช้ motion_start_frame_number และ motion_end_frame_number เพื่อคำนวณ
                motion_start = motion_info.get('motion_start_frame_number', 0)
                motion_end = motion_info.get('motion_end_frame_number', 0)
                if motion_start > 0 and motion_end > 0:
                    motion_frames_count = motion_end - motion_start + 1
                else:
                    motion_frames_count = 0
        except Exception as e:
            print(f"⚠️  Error analyzing motion during extract: {e}")
            import traceback
            traceback.print_exc()
        
        # ตรวจสอบจำนวนเฟรมที่เคลื่อนที่ว่าต่ำกว่า 16 frames หรือไม่
        min_motion_frames_required = 16
        is_missing_frames = motion_frames_count < min_motion_frames_required
        
        # ใช้ frames_saved หรือ total_frames_processed (ใช้ค่าที่มากกว่า) สำหรับข้อมูลเพิ่มเติม
        frames_saved = result.get('frames_saved', 0)
        total_frames = result.get('total_frames_processed', 0)
        actual_frame_count = max(frames_saved, total_frames)
        
        # ถ้ามีการเคลื่อนที่น้อยกว่า 16 frames ให้ลบโฟลเดอร์ที่สร้างไปแล้วและ return error
        if is_missing_frames:
            import shutil
            try:
                # ลบโฟลเดอร์ที่สร้างไปแล้ว
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                    print(f"🗑️  Deleted directory {output_dir} (insufficient motion frames: {motion_frames_count} < {min_motion_frames_required})")
                
                # ลบ round counter ที่เพิ่มไป (ย้อนกลับไปเป็นรอบเดิม)
                current_round = get_current_round()
                if current_round > 0:
                    # ถ้า round ปัจจุบันเท่ากับ next_round แสดงว่าเพิ่งเพิ่มไป ให้ลดกลับ
                    if current_round == next_round:
                        prev_round = current_round - 1
                        if prev_round > 0:
                            with open('position_round_counter.txt', 'w', encoding='utf-8') as f:
                                f.write(str(prev_round))
                            print(f"🔄 Reverted round counter to {prev_round}")
                        else:
                            # ถ้า prev_round <= 0 ให้ลบ counter file
                            if os.path.exists('position_round_counter.txt'):
                                os.remove('position_round_counter.txt')
                                print("🔄 Removed round counter file (reverted to initial state)")
            except Exception as e:
                print(f"⚠️  Error cleaning up after insufficient frames: {e}")
            
            return jsonify({
                'success': False,
                'error': 'Missing frames!! Please record again',
                'frame_count': actual_frame_count,
                'motion_frames_count': motion_frames_count,
                'min_motion_frames_required': min_motion_frames_required
            })
        
        return jsonify({
            'success': True, 
            'result': result,
            'frame_count': actual_frame_count,
            'is_missing_frames': False,
            'motion_frames_count': motion_frames_count,
            'min_motion_frames_required': min_motion_frames_required
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/camera/api/frames/dirs')
def list_frame_dirs():
    """Return available frame directories (only frames_round_*)"""
    try:
        import re

        numbered_dirs = []
        other_dirs = []
        pattern = re.compile(r'^frames_round_(\d+)$')

        for d in os.listdir('.'):
            if os.path.isdir(d) and d.startswith('frames_round_'):
                match = pattern.match(d)
                if match:
                    numbered_dirs.append((int(match.group(1)), d))
                else:
                    other_dirs.append(d)

        numbered_dirs.sort(key=lambda item: item[0])
        other_dirs.sort()

        dirs = [name for _, name in numbered_dirs] + other_dirs
        return jsonify({"success": True, "dirs": dirs})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/camera/api/frames/delete_dir/<path:dir_name>', methods=['DELETE'])
def delete_frame_dir(dir_name):
    """Delete a frames_round_N directory and all related files"""
    try:
        import shutil
        import re
        
        # ตรวจสอบชื่อโฟลเดอร์
        if not dir_name or '..' in dir_name:
            return jsonify({'success': False, 'error': 'Invalid folder name'})
        
        if not dir_name.startswith('frames_round_'):
            return jsonify({'success': False, 'error': 'Folder must follow the frames_round_* pattern'})
        
        # Extract round number จากชื่อโฟลเดอร์
        round_match = re.match(r'frames_round_(\d+)', dir_name)
        round_number = None
        if round_match:
            round_number = int(round_match.group(1))
        
        # ตรวจสอบว่าโฟลเดอร์มีอยู่จริง
        if not os.path.exists(dir_name):
            return jsonify({'success': False, 'error': f'Folder not found: {dir_name}'}), 404
        
        deleted_items = []
        
        # ลบโฟลเดอร์ frames_round_N
        try:
            shutil.rmtree(dir_name)
            deleted_items.append(f'Directory {dir_name}')
            print(f"✅ Deleted directory {dir_name}")
        except Exception as e:
            return jsonify({'success': False, 'error': f'Unable to delete directory {dir_name}: {str(e)}'}), 500
        
        # ลบไฟล์ CSV ที่เกี่ยวข้อง (ถ้ามี round number)
        if round_number is not None:
            csv_file = f'frame_green_possition_{round_number}.csv'
            if os.path.exists(csv_file):
                try:
                    os.remove(csv_file)
                    deleted_items.append(f'File {csv_file}')
                    print(f"✅ Deleted file {csv_file}")
                except Exception as e:
                    print(f"⚠️ Unable to delete file {csv_file}: {e}")
            
            # ลบข้อมูลรอบนั้นออกจาก motion_frames_count.csv
            motion_count_csv = 'motion_frames_count.csv'
            if os.path.exists(motion_count_csv):
                try:
                    df_motion = pd.read_csv(motion_count_csv)
                    if not df_motion.empty and 'round' in df_motion.columns:
                        # กรองเอารอบที่ต้องการลบออก
                        df_motion = df_motion[df_motion['round'] != round_number]
                        # บันทึกกลับไป
                        df_motion.to_csv(motion_count_csv, index=False)
                        deleted_items.append(f'Removed round {round_number} from {motion_count_csv}')
                        print(f"✅ Removed round {round_number} from {motion_count_csv}")
                except Exception as e:
                    print(f"⚠️ Error updating {motion_count_csv}: {e}")
            
            # ลบโฟลเดอร์ frames_with_ruler_N (ถ้ามี)
            ruler_dir = f'frames_with_ruler_{round_number}'
            if os.path.exists(ruler_dir):
                try:
                    shutil.rmtree(ruler_dir)
                    deleted_items.append(f'Directory {ruler_dir}')
                    print(f"✅ Deleted directory {ruler_dir}")
                except Exception as e:
                    print(f"⚠️ Unable to delete directory {ruler_dir}: {e}")
        
        return jsonify({
            'success': True,
            'message': f'Deleted directory {dir_name} and related files successfully',
            'deleted_items': deleted_items
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/camera/api/frames/list')
def list_frames():
    try:
        frames_dir = request.args.get('dir')
        if not frames_dir:
            return jsonify({'success': False, 'error': 'Please specify a folder'})
        if not frames_dir.startswith('frames_round_'):
            return jsonify({'success': False, 'error': 'Folder must follow the frames_round_* pattern'})
        if not os.path.exists(frames_dir):
            resp = jsonify({'success': False, 'error': f'Folder not found: {frames_dir}'})
        else:
            frame_files = []
            for filename in sorted(os.listdir(frames_dir)):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    # สร้าง path ที่รวมชื่อโฟลเดอร์ (ทุกโฟลเดอร์ใช้รูปแบบเดียวกัน)
                    frame_path = f'/camera/frames/{frames_dir}/{filename}'
                    frame_files.append({
                        'filename': filename, 
                        'dir': frames_dir,
                        'path': frame_path, 
                        'size': os.path.getsize(os.path.join(frames_dir, filename))
                    })
            resp = jsonify({'success': True, 'frames': frame_files, 'total_count': len(frame_files)})
        # no-cache headers
        resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        resp.headers['Pragma'] = 'no-cache'
        resp.headers['Expires'] = '0'
        return resp
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/camera/frames/<path:subpath>')
def serve_frame(subpath):
    """
    Serve frame files from various directories.
    Supports:
    - /camera/frames/frame_000001.jpg (legacy frames directory)
    - /camera/frames/frames_round_1/frame_000001.jpg (nested directory)
    """
    try:
        # แยก directory และ filename
        parts = subpath.split('/')
        if len(parts) == 1:
            # กรณี: /camera/frames/frame_000001.jpg (fallback - ไม่ควรเกิด)
            # แต่ถ้าไม่มีโฟลเดอร์ frames_round_* จะใช้ frames เป็น fallback
            directory = 'frames'
            filename = parts[0]
        else:
            # กรณี: /camera/frames/frames_round_1/frame_000001.jpg
            directory = parts[0]
            filename = '/'.join(parts[1:])
        
        file_path = os.path.join(directory, filename)
        
        if not os.path.exists(file_path):
            return f"File not found: {file_path}", 404
        
        response = make_response(send_file(file_path))
        # ป้องกัน cache ค้าง
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    except Exception as e:
        return f"Error: {str(e)}", 404

@app.route('/camera/api/frames/clear', methods=['POST'])
def clear_frames():
    """API disabled - the legacy 'frames' directory is no longer available"""
    return jsonify({'success': False, 'error': "This API is disabled because the 'frames' directory no longer exists (use frames_round_N)"})

@app.route('/camera/api/frames/delete/<filename>', methods=['DELETE'])
def delete_single_frame(filename):
    try:
        if not filename or '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({'success': False, 'error': 'Invalid filename'})
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            return jsonify({'success': False, 'error': 'Unsupported file type'})
        
        # รับโฟลเดอร์จาก query parameter
        frames_dir = request.args.get('dir')
        if not frames_dir:
            return jsonify({'success': False, 'error': 'Please specify a folder'})
        if not frames_dir.startswith('frames_round_'):
            return jsonify({'success': False, 'error': 'Folder must follow the frames_round_* pattern'})
        
        # ตรวจสอบว่าโฟลเดอร์มีอยู่จริง
        if not os.path.exists(frames_dir):
            return jsonify({'success': False, 'error': f'Folder not found: {frames_dir}'})
        
        file_path = os.path.join(frames_dir, filename)
        if not os.path.exists(file_path):
            return jsonify({'success': False, 'error': f'File {filename} not found in {frames_dir}'})
        
        os.remove(file_path)
        return jsonify({'success': True, 'message': f'Deleted {filename} from {frames_dir} successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/camera/api/frames/delete_bulk', methods=['POST'])
def delete_bulk_frames():
    try:
        data = request.get_json(silent=True) or {}
        filenames = data.get('filenames') or []
        if not isinstance(filenames, list) or not filenames:
            return jsonify({'success': False, 'error': 'Provide a list of filenames'}), 400
        
        # รับโฟลเดอร์จาก request body
        frames_dir = data.get('dir')
        if not frames_dir:
            return jsonify({'success': False, 'error': 'Please specify a folder'})
        if not frames_dir.startswith('frames_round_'):
            return jsonify({'success': False, 'error': 'Folder must follow the frames_round_* pattern'})
        
        # ตรวจสอบว่าโฟลเดอร์มีอยู่จริง
        if not os.path.exists(frames_dir):
            return jsonify({'success': False, 'error': f'Folder not found: {frames_dir}'})
        
        deleted = []
        errors = []
        for name in filenames:
            if not isinstance(name, str) or '..' in name or '/' in name or '\\' in name:
                errors.append(f'Invalid filename: {name}')
                continue
            if not name.lower().endswith(('.jpg', '.jpeg', '.png')):
                errors.append(f'Unsupported file type: {name}')
                continue
            path = os.path.join(frames_dir, name)
            if not os.path.exists(path):
                errors.append(f'File {name} not found in {frames_dir}')
                continue
            try:
                os.remove(path)
                deleted.append(name)
            except Exception as ex:
                errors.append(f'Unable to delete {name}: {str(ex)}')
        result = {'success': True, 'deleted': deleted, 'deleted_count': len(deleted)}
        if errors:
            result['errors'] = errors
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ====================== Speed Analysis APIs ======================

@app.route('/api/speed_analysis/analyze', methods=['POST'])
def analyze_speed():
    """Analyze red object speed for each frames_round_* directory"""
    try:
        # หาโฟลเดอร์ frames_round_* ทั้งหมด
        frame_round_dirs = []
        for d in sorted(os.listdir(".")):
            if os.path.isdir(d) and d.startswith("frames_round_"):
                frame_round_dirs.append(d)

        if not frame_round_dirs:
            return jsonify({'success': False, 'error': 'No frames_round_* directories found'})

        # วิเคราะห์เฉพาะรอบที่ยังไม่เคยประมวลผล (ไม่มีไฟล์ CSV อยู่แล้ว)
        processed_rounds = []
        skipped_rounds = []
        all_results = []

        for frames_dir in frame_round_dirs:
            # แยกเลข round จากชื่อโฟลเดอร์ (เช่น frames_round_1 -> 1)
            try:
                round_num = int(frames_dir.replace('frames_round_', ''))
            except Exception:
                continue

            csv_output_path = f'frame_green_possition_{round_num}.csv'
            if os.path.exists(csv_output_path):
                print(f"⏭️  Skipping {frames_dir} (round {round_num}) - {csv_output_path} already exists")
                skipped_rounds.append(round_num)
                continue

            print(f"🔄 Analyzing folder: {frames_dir} (round {round_num})")

            # วิเคราะห์เฟรม
            frame_data, all_speeds, motion_info = analyze_red_speed_and_create_graph(
                frames_dir=frames_dir,
                csv_output=csv_output_path,
                trim_source_frames=True
            )

            if isinstance(motion_info, str):
                # ถ้า motion_info เป็น string แสดงว่าเป็น error message
                print(f"⚠️  Error processing {frames_dir}: {motion_info}")
                continue

            if not frame_data:
                print(f"⚠️  No frame data found in {frames_dir}")
                continue

            processed_rounds.append(round_num)
            
            # อ่านจำนวนเฟรมที่เคลื่อนที่จาก motion_frames_count.csv ก่อน (ถ้ามี)
            motion_frames_count = 0
            motion_start_frame = 0
            motion_end_frame = 0
            
            # ตรวจสอบว่ามีข้อมูลใน motion_frames_count.csv อยู่แล้วหรือไม่
            motion_count_csv = 'motion_frames_count.csv'
            if os.path.exists(motion_count_csv):
                try:
                    df_motion = pd.read_csv(motion_count_csv)
                    if not df_motion.empty and 'round' in df_motion.columns and 'motion_frames_count' in df_motion.columns:
                        round_data = df_motion[df_motion['round'] == round_num]
                        if not round_data.empty:
                            existing_count = int(round_data['motion_frames_count'].iloc[0])
                            if existing_count > 0:
                                motion_frames_count = existing_count
                                print(f"📌 Using existing motion_frames_count from CSV: {motion_frames_count} for round {round_num}")
                except Exception as e:
                    print(f"⚠️  Error reading {motion_count_csv}: {e}")
            
            # ถ้าไม่มีข้อมูลใน CSV หรือ motion_info มีค่าใหม่ ให้คำนวณใหม่
            if motion_frames_count == 0 and motion_info and isinstance(motion_info, dict):
                motion_start_frame = motion_info.get('motion_start_frame_number', 0)
                motion_end_frame = motion_info.get('motion_end_frame_number', 0)
                if motion_start_frame > 0 and motion_end_frame > 0:
                    motion_frames_count = motion_end_frame - motion_start_frame + 1
                    print(f"📊 Calculated new motion_frames_count: {motion_frames_count} (frames {motion_start_frame} to {motion_end_frame})")

            # ถ้ายังต่ำกว่า 16 เฟรม ให้พยายามขยายให้ไม่น้อยกว่า 16 (ไม่เกินจำนวนเฟรมจริง)
            if motion_start_frame > 0 and motion_frames_count > 0 and motion_frames_count < 16:
                max_frame_number = frame_data[-1]['frame_number'] if frame_data else motion_end_frame
                desired_end = motion_start_frame + 16 - 1
                adjusted_end = min(desired_end, max_frame_number)
                if adjusted_end > motion_end_frame:
                    motion_end_frame = adjusted_end
                    motion_frames_count = motion_end_frame - motion_start_frame + 1
                    print(f"🔧 Adjusted motion_frames_count to {motion_frames_count} (frames {motion_start_frame} to {motion_end_frame})")
            
            # บันทึกจำนวนเฟรมที่เคลื่อนที่ลง CSV
            try:
                motion_count_csv = 'motion_frames_count.csv'
                # อ่านข้อมูลเก่า (ถ้ามี)
                motion_data = []
                if os.path.exists(motion_count_csv):
                    try:
                        df_motion = pd.read_csv(motion_count_csv)
                        motion_data = df_motion.to_dict('records')
                    except Exception as e:
                        print(f"⚠️  Error reading {motion_count_csv}: {e}")
                
                # ตรวจสอบว่ารอบนี้มีข้อมูลอยู่แล้วหรือไม่
                existing_round = None
                for idx, row in enumerate(motion_data):
                    if row.get('round') == round_num:
                        existing_round = idx
                        break
                
                # สร้างข้อมูลใหม่ (เฉพาะ round และ motion_frames_count)
                new_row = {
                    'round': round_num,
                    'motion_frames_count': motion_frames_count
                }
                
                # อัปเดตหรือเพิ่มข้อมูล
                if existing_round is not None:
                    motion_data[existing_round] = new_row
                else:
                    motion_data.append(new_row)
                
                # บันทึกลง CSV (เฉพาะคอลัมน์ round และ motion_frames_count)
                df_motion_new = pd.DataFrame(motion_data)
                df_motion_new = df_motion_new[['round', 'motion_frames_count']]  # เลือกเฉพาะคอลัมน์ที่ต้องการ
                df_motion_new = df_motion_new.sort_values('round')  # เรียงตามรอบ
                df_motion_new.to_csv(motion_count_csv, index=False)
                print(f"✅ Saved motion frames count to {motion_count_csv}: Round {round_num} = {motion_frames_count} frames")
            except Exception as e:
                print(f"⚠️  Error saving motion frames count: {e}")

            # คำนวณสถิติ
            frames_with_red = [f for f in frame_data if f['red_objects_count'] > 0]
            frames_with_speed = [f for f in frame_data if f['speeds']]
            total_red_objects = sum([f['red_objects_count'] for f in frame_data])
            total_speed = sum([f['total_speed'] for f in frame_data])
            all_speed_values = [s['speed'] for s in all_speeds] if all_speeds else []

            # คำนวณข้อมูลทิศทางการเคลื่อนไหว
            dx_values = [s['dx'] for s in all_speeds] if all_speeds else []
            dy_values = [s['dy'] for s in all_speeds] if all_speeds else []
            avg_dx = float(np.mean(dx_values)) if dx_values else 0
            avg_dy = float(np.mean(dy_values)) if dy_values else 0

            if abs(avg_dx) > abs(avg_dy):
                direction = "Horizontal (Right)" if avg_dx > 0 else "Horizontal (Left)"
            else:
                direction = "Vertical (Down)" if avg_dy > 0 else "Vertical (Up)"

            all_results.append({
                'folder': frames_dir,
                'round': round_num,
                'total_frames': len(frame_data),
                'frames_with_red_objects': len(frames_with_red),
                'frames_with_speed': len(frames_with_speed),
                'total_red_objects': total_red_objects,
                'total_speed': float(total_speed),
                'statistics': {
                    'speeds': {
                        'mean': float(np.mean(all_speed_values)) if all_speed_values else 0,
                        'max': float(np.max(all_speed_values)) if all_speed_values else 0,
                        'min': float(np.min(all_speed_values)) if all_speed_values else 0,
                        'std': float(np.std(all_speed_values)) if all_speed_values else 0
                    },
                    'direction': {
                        'avg_dx': avg_dx,
                        'avg_dy': avg_dy,
                        'main_direction': direction
                    }
                }
            })

            # สร้าง frames_with_ruler สำหรับโฟลเดอร์นี้ (เฉพาะรอบที่ประมวลผลใหม่)
            try:
                output_dir = f'frames_with_ruler_{round_num}'
                create_frames_with_ruler_internal(frames_dir, output_dir)
            except Exception as e:
                print(f"⚠️  Unable to generate frames_with_ruler for {frames_dir}: {e}")

        if not all_results and processed_rounds:
            # กรณีไม่มีข้อมูลสรุปแม้จะมี processed (ไม่น่าจะเกิด แต่อธิบายไว้)
            return jsonify({'success': False, 'error': 'Unable to summarize the analysis results'}), 500

        if not all_results and skipped_rounds:
            # ไม่มีรอบใหม่ แต่ถือว่าสำเร็จ เพราะมีข้อมูลอยู่แล้วทั้งหมด
            return jsonify({
                'success': True,
                'message': 'No new rounds to analyze - using existing data',
                'processed_rounds': processed_rounds,
                'skipped_rounds': skipped_rounds,
                'results': []
            })

        if not all_results:
            return jsonify({'success': False, 'error': 'ไม่สามารถวิเคราะห์โฟลเดอร์ใดๆ ได้'})

        return jsonify({
            'success': True,
            'message': f'การวิเคราะห์เสร็จสิ้น ({len(all_results)} โฟลเดอร์ใหม่)',
            'processed_rounds': processed_rounds,
            'skipped_rounds': skipped_rounds,
            'results': all_results
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/speed_analysis/data')
def get_speed_analysis_data():
    """Retrieve cached or freshly computed red object speed analysis data"""
    try:
        fresh = request.args.get('fresh', '0')
        if fresh == '1':
            # วิเคราะห์ใหม่สดๆ เพื่อหลีกเลี่ยงการอ่านข้อมูลค้าง
            frame_data, all_speeds, error = analyze_red_speed_and_create_graph('frames')
            if error:
                return jsonify({'success': False, 'error': error})
            frames_with_red = [f for f in frame_data if f['red_objects_count'] > 0]
            frames_with_speed = [f for f in frame_data if f['speeds']]
            total_red_objects = sum([f['red_objects_count'] for f in frame_data])
            total_speed = sum([f['total_speed'] for f in frame_data])
            all_speed_values = [s['speed'] for s in all_speeds]
            dx_values = [s['dx'] for s in all_speeds] if all_speeds else []
            dy_values = [s['dy'] for s in all_speeds] if all_speeds else []
            avg_dx = float(np.mean(dx_values)) if dx_values else 0
            avg_dy = float(np.mean(dy_values)) if dy_values else 0
            direction = "Horizontal (Right)" if abs(avg_dx) > abs(avg_dy) and avg_dx > 0 else (
                "Horizontal (Left)" if abs(avg_dx) > abs(avg_dy) else (
                "Vertical (Down)" if avg_dy > 0 else "Vertical (Up)"))
            analysis_data = {
                'analysis_time': datetime.datetime.now().isoformat(),
                'total_frames': len(frame_data),
                'frames_with_red_objects': len(frames_with_red),
                'frames_with_speed': len(frames_with_speed),
                'total_red_objects': total_red_objects,
                'total_speed': float(total_speed),
                'frame_data': frame_data,
                'all_speeds': all_speeds,
                'statistics': {
                    'speeds': {
                        'mean': float(np.mean(all_speed_values)) if all_speed_values else 0,
                        'max': float(np.max(all_speed_values)) if all_speed_values else 0,
                        'min': float(np.min(all_speed_values)) if all_speed_values else 0,
                        'std': float(np.std(all_speed_values)) if all_speed_values else 0
                    },
                    'direction': {
                        'avg_dx': avg_dx,
                        'avg_dy': avg_dy,
                        'main_direction': direction
                    }
                }
            }
            return jsonify({'success': True, 'data': analysis_data})

        # โหมดปกติ: อ่านจากไฟล์ (ถ้ามี)
        if os.path.exists('red_object_speed_analysis.json'):
            with open('red_object_speed_analysis.json', 'r', encoding='utf-8') as f:
                data = json.load(f)
            return jsonify({'success': True, 'data': data})
        else:
            return jsonify({'success': False, 'error': 'Analysis data not found'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

## ลบ API กราฟ PNG แบบเก่า (ไม่ใช้แล้ว)

@app.route('/api/position_graph')
def get_position_graph():
    """Generate distance-from-right graphs using frame_green_possition_N.csv files"""
    try:
        configure_thai_font()
        # หาไฟล์ frame_green_possition_N.csv ทั้งหมด
        csv_files = []
        for f in sorted(os.listdir(".")):
            if f.startswith("frame_green_possition_") and f.endswith(".csv"):
                try:
                    round_num = int(f.replace('frame_green_possition_', '').replace('.csv', ''))
                    csv_files.append((round_num, f))
                except:
                    continue
        
        if not csv_files:
            return jsonify({'success': False, 'error': 'No frame_green_possition_*.csv files found'}), 404
        
        from positions_utils import pixel_to_mm, get_pixel_to_mm_scale
        scale = get_pixel_to_mm_scale()
        
        # สร้างกราฟแต่ละไฟล์แยกกัน
        plt.rcParams['font.family'] = 'DejaVu Sans'
        # คำนวณจำนวนแถวและคอลัมน์สำหรับ subplot
        num_files = len(csv_files)
        cols = 2  # 2 คอลัมน์
        rows = (num_files + 1) // 2  # ปัดขึ้น
        
        fig, axes = plt.subplots(rows, cols, figsize=(16, 6 * rows))
        if num_files == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        colors = plt.cm.tab10(range(num_files))
        
        for idx, (round_num, csv_path) in enumerate(csv_files):
            try:
                df = pd.read_csv(csv_path)
                if 'frame' not in df.columns or 'distance_from_right' not in df.columns:
                    continue
                
                # แปลงชนิดข้อมูลให้เป็นตัวเลข
                df['frame'] = pd.to_numeric(df['frame'], errors='coerce')
                df['distance_from_right'] = pd.to_numeric(df['distance_from_right'], errors='coerce')
                df = df.dropna(subset=['frame', 'distance_from_right'])
                
                if df.empty:
                    continue
                
                # ถ้าข้อมูลเก่ายังเป็น pixel ให้แปลงเป็น mm
                if df['distance_from_right'].mean() > 100:
                    df['distance_from_right'] = df['distance_from_right'].apply(pixel_to_mm)
                
                frames = df['frame'].astype(int).tolist()
                distances = df['distance_from_right'].astype(float).tolist()
                
                # วาดกราฟใน subplot
                ax = axes[idx] if idx < len(axes) else axes[0]
                ax.plot(frames, distances, '-o', color=colors[idx], linewidth=2, markersize=4)
                ax.set_title(f'Round {round_num} - Distance from right by frame', fontsize=14, fontweight='bold')
                ax.set_xlabel('Frame #', fontsize=11)
                ax.set_ylabel('Distance from right (mm)', fontsize=11)
                ax.grid(True, alpha=0.3)
                if frames:
                    ax.set_xlim(min(frames), max(frames))
            except Exception as e:
                print(f"⚠️ Error reading {csv_path}: {e}")
                continue
        
        # ซ่อน subplot ที่ไม่ได้ใช้
        for idx in range(len(csv_files), len(axes)):
            axes[idx].axis('off')
        
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format='png', dpi=160, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        return send_file(buf, mimetype='image/png')
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/position_graph/data')
def get_position_graph_data():
    """Return distance-from-right graph data as JSON for Chart.js (via positions_utils.py)"""
    try:
        data = get_series_for_chart()
        return jsonify(data)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/metrics/aux')
def get_aux_metrics():
    """Retrieve auxiliary metrics (e.g., retract.csv) for the speed_analysis page"""
    try:
        result = {
            'retract': {
                'headers': [],
                'rows': []
            }
        }

        # retract.csv
        try:
            if os.path.exists('retract.csv'):
                df_r = pd.read_csv('retract.csv')
                result['retract']['headers'] = list(df_r.columns)
                result['retract']['rows'] = df_r.fillna('').values.tolist()
        except Exception:
            pass

        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

## ลบ API คอมมิตรอบแบบเก่า (ไม่ใช้แล้ว เพราะบันทึกลงไฟล์เดียวทันที)

@app.route('/api/position_graph/reset', methods=['POST'])
def reset_position_data():
    """Reset frame_green_possition_N.csv files and their round counters"""
    try:
        # ลบไฟล์ frame_green_possition_N.csv ทั้งหมด
        deleted_files = []
        for f in os.listdir("."):
            if f.startswith("frame_green_possition_") and f.endswith(".csv"):
                try:
                    os.remove(f)
                    deleted_files.append(f)
                except:
                    pass
        
        latest_path = 'frame_green_possition_latest.csv'
        counter_path = 'position_round_counter.txt'
        motion_count_csv = 'motion_frames_count.csv'
        
        # ลบไฟล์อื่นๆ (รวม motion_frames_count.csv ให้รีเซ็ตค่าการนับด้วย)
        if os.path.exists(latest_path):
            os.remove(latest_path)
        if os.path.exists(counter_path):
            os.remove(counter_path)
        if os.path.exists(motion_count_csv):
            try:
                os.remove(motion_count_csv)
                print(f"✅ Deleted {motion_count_csv}")
            except Exception as e:
                print(f"⚠️  Error deleting {motion_count_csv}: {e}")
        
        # ลบโฟลเดอร์ frames_with_ruler_N ทั้งหมด
        import shutil
        deleted_dirs = []
        for item in os.listdir("."):
            if os.path.isdir(item) and item.startswith("frames_with_ruler_"):
                try:
                    shutil.rmtree(item)
                    deleted_dirs.append(item)
                    print(f"✅ Deleted directory {item}")
                except Exception as e:
                    print(f"⚠️  Error deleting directory {item}: {e}")
        
        if deleted_files:
            print(f"✅ Deleted CSV files: {', '.join(deleted_files)}")
        if deleted_dirs:
            print(f"✅ Deleted directories: {', '.join(deleted_dirs)}")
        
        return jsonify({'success': True, 'message': 'All data reset successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/position_graph/delete_round/<int:round_number>', methods=['DELETE'])
def delete_round(round_number):
    """Delete the specified round by removing frame_green_possition_N.csv"""
    try:
        csv_path = f'frame_green_possition_{round_number}.csv'
        
        if not os.path.exists(csv_path):
            return jsonify({'success': False, 'error': f'File frame_green_possition_{round_number}.csv not found'}), 404
        
        # ลบไฟล์
        os.remove(csv_path)
        print(f"✅ Deleted file {csv_path}")
        
        # ลบข้อมูลรอบนั้นออกจาก motion_frames_count.csv
        motion_count_csv = 'motion_frames_count.csv'
        if os.path.exists(motion_count_csv):
            try:
                df_motion = pd.read_csv(motion_count_csv)
                if not df_motion.empty and 'round' in df_motion.columns:
                    # กรองเอารอบที่ต้องการลบออก
                    df_motion = df_motion[df_motion['round'] != round_number]
                    # บันทึกกลับไป
                    df_motion.to_csv(motion_count_csv, index=False)
                    print(f"✅ Removed round {round_number} from {motion_count_csv}")
            except Exception as e:
                print(f"⚠️  Error updating {motion_count_csv}: {e}")
        
        # อ่าน remaining rounds จากไฟล์ frame_green_possition_N.csv ที่เหลืออยู่
        remaining_rounds = []
        for f in os.listdir("."):
            if f.startswith("frame_green_possition_") and f.endswith(".csv"):
                try:
                    round_num = int(f.replace('frame_green_possition_', '').replace('.csv', ''))
                    remaining_rounds.append(round_num)
                except:
                    continue
        remaining_rounds = sorted(remaining_rounds)
        
        # อัปเดต counter file ให้เป็น max round ที่เหลืออยู่ (เพื่อให้รอบใหม่ต่อจากรอบล่าสุด)
        if remaining_rounds:
            max_remaining_round = max(remaining_rounds)
            with open('position_round_counter.txt', 'w', encoding='utf-8') as f:
                f.write(str(max_remaining_round))
            print(f"✅ Updated round counter to {max_remaining_round} (max remaining round)")
        else:
            # ถ้าไม่มีรอบเหลืออยู่เลย ให้ลบ counter file
            if os.path.exists('position_round_counter.txt'):
                os.remove('position_round_counter.txt')
                print("✅ Removed round counter file (no rounds remaining)")
        
        return jsonify({
            'success': True,
            'message': f'Round {round_number} deleted successfully',
            'deleted_round': round_number,
            'remaining_rounds': remaining_rounds
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

def _read_current_round_from_csv():
    """Read the current round from position_round_counter.txt or available frame_green_possition_N.csv files"""
    try:
        # อ่านจาก position_round_counter.txt
        if os.path.exists('position_round_counter.txt'):
            with open('position_round_counter.txt', 'r', encoding='utf-8') as f:
                round_str = f.read().strip()
                if round_str:
                    round_num = int(round_str)
                    if round_num > 0:
                        return round_num
        
        # ถ้าไม่มี counter file ให้อ่านจากไฟล์ frame_green_possition_N.csv ที่มีอยู่
        max_round = 0
        for f in os.listdir("."):
            if f.startswith("frame_green_possition_") and f.endswith(".csv"):
                try:
                    round_num = int(f.replace('frame_green_possition_', '').replace('.csv', ''))
                    if round_num > max_round:
                        max_round = round_num
                except:
                    continue
        if max_round > 0:
            return max_round
        
        # ถ้าไม่มี counter file และไม่มีข้อมูลใน CSV แสดงว่ารีเซ็ตแล้ว - ให้ return 0 เพื่อให้ increment_round() จะได้ return 1
        return 0
    except Exception as e:
        print(f"⚠️ Unable to read round information: {e}")
        import traceback
        traceback.print_exc()
        return 0


def draw_ruler_and_mark_object(frame, red_objects, frame_number):
    """Draw a horizontal ruler and mark red object positions"""
    annotated_frame = frame.copy()
    height, width = frame.shape[:2]
    
    # กำหนดตำแหน่งของไม้วัด (ด้านบน)
    ruler_y = 50
    ruler_start_x = 0
    ruler_end_x = width
    
    # วาดเส้นไม้วัดหลัก (แนวนอน)
    cv2.line(annotated_frame, (ruler_start_x, ruler_y), (ruler_end_x, ruler_y), 
             (0, 255, 0), 3)
    
    # วาดเครื่องหมายบนไม้วัดทุก 50 pixels (จากขวาไปซ้าย) - แสดงเป็น mm
    from positions_utils import pixel_to_mm
    tick_interval = 50
    for x in range(width, 0, -tick_interval):
        # เส้นขีดยาว
        cv2.line(annotated_frame, (x, ruler_y - 15), (x, ruler_y + 15), 
                 (0, 255, 0), 2)
        # แสดงตัวเลขระยะจากขวาเป็น mm (แปลงจาก pixel) - แสดง 1 ทศนิยมสำหรับเครื่องหมายใหญ่
        distance_pixel = width - x
        distance_from_right = pixel_to_mm(distance_pixel)
        cv2.putText(annotated_frame, f"{distance_from_right:.1f}", (x - 15, ruler_y - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # วาดเครื่องหมายเล็กทุก 10 pixels
    for x in range(width, 0, -10):
        if x % tick_interval != 0:  # ข้ามตำแหน่งที่มีเครื่องหมายใหญ่แล้ว
            cv2.line(annotated_frame, (x, ruler_y - 8), (x, ruler_y + 8), 
                     (0, 200, 0), 1)
    
    # ทำเครื่องหมายวัตถุสีแดง
    if red_objects:
        for i, obj in enumerate(red_objects):
            center = obj['center']
            bbox = obj['bbox']
            x, y, w, h = bbox
            
            # วาดกรอบรอบวัตถุให้หนาและชัดเจนขึ้น
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
            
            # วาดจุดศูนย์กลางให้เด่นขึ้น (มีเงาดำ + จุดสีฟ้า + crosshair)
            cv2.circle(annotated_frame, center, 9, (0, 0, 0), -1)  # เงาดำ
            cv2.circle(annotated_frame, center, 7, (0, 255, 255), -1)  # จุดสีเหลืองเด่น
            # crosshair ขนาดเล็ก
            ch = 12
            cv2.line(annotated_frame, (center[0] - ch, center[1]), (center[0] + ch, center[1]), (0, 0, 0), 3)
            cv2.line(annotated_frame, (center[0], center[1] - ch), (center[0], center[1] + ch), (0, 0, 0), 3)
            cv2.line(annotated_frame, (center[0] - ch, center[1]), (center[0] + ch, center[1]), (0, 255, 255), 2)
            cv2.line(annotated_frame, (center[0], center[1] - ch), (center[0], center[1] + ch), (0, 255, 255), 2)
            
            # วาดเส้นจากวัตถุไปยังไม้วัด
            cv2.line(annotated_frame, center, (center[0], ruler_y), 
                     (255, 0, 255), 2)
            
            # แสดงตำแหน่ง X บนไม้วัด
            cv2.circle(annotated_frame, (center[0], ruler_y), 10, (0, 0, 0), -1)
            cv2.circle(annotated_frame, (center[0], ruler_y), 8, (255, 0, 0), -1)
            
            # คำนวณระยะจากขวา (แปลงเป็น mm)
            from positions_utils import pixel_to_mm
            distance_pixel = width - center[0]
            distance_from_right = pixel_to_mm(distance_pixel)
            
            # แสดงข้อมูลตำแหน่ง - เพิ่มความแม่นยำเป็น 3 ทศนิยม
            info_text = f"Object {i+1}"
            pos_text = f"X: {center[0]} px"
            from_right_text = f"From Right: {distance_from_right:.3f} mm"  # แสดง 3 ทศนิยม
            area_text = f"Area: {obj['area']:.0f} px2"
            
            text_y = center[1] - 60
            cv2.putText(annotated_frame, info_text, (center[0] + 15, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(annotated_frame, pos_text, (center[0] + 15, text_y + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            cv2.putText(annotated_frame, from_right_text, (center[0] + 15, text_y + 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            cv2.putText(annotated_frame, area_text, (center[0] + 15, text_y + 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # แสดงตัวเลขที่จุดวัตถุ: ระยะจากขวา (ตัวเลขใหญ่ชัดเจน) - แสดงเป็น mm (2 ทศนิยม)
            label_text = f"{distance_from_right:.2f}"
            label_offset = (12, -12)  # ขยับให้ไม่ทับจุดศูนย์กลาง
            label_pos = (max(0, min(width - 1, center[0] + label_offset[0])), 
                         max(0, min(height - 1, center[1] + label_offset[1])))
            # ใส่เงาดำเพื่อให้อ่านได้ชัดบนทุกพื้นหลัง
            cv2.putText(annotated_frame, label_text, (label_pos[0] + 2, label_pos[1] + 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(annotated_frame, label_text, label_pos, 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    
    # แสดงข้อมูลเฟรม
    frame_text = f"Frame: {frame_number}"
    cv2.putText(annotated_frame, frame_text, (10, height - 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # แสดงข้อมูลความกว้างภาพ
    width_text = f"Width: {width} px"
    cv2.putText(annotated_frame, width_text, (10, height - 50), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return annotated_frame

def create_frames_with_ruler_internal(frames_dir, output_dir):
    """Generate frames annotated with a ruler and red object positions (internal function)"""
    # สร้างโฟลเดอร์สำหรับบันทึกเฟรม
    os.makedirs(output_dir, exist_ok=True)
    
    # ลบเฟรมเก่าในโฟลเดอร์ (ถ้ามี)
    if os.path.exists(output_dir):
        for filename in os.listdir(output_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                try:
                    os.remove(os.path.join(output_dir, filename))
                except:
                    pass
    
    # หาไฟล์เฟรมส์ทั้งหมด
    if not os.path.exists(frames_dir):
        raise FileNotFoundError(f'Folder not found: {frames_dir}')
    
    frame_files = []
    for filename in sorted(os.listdir(frames_dir)):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            frame_files.append(filename)
    
    if not frame_files:
        raise ValueError(f'No frame files found in {frames_dir}')
    
    saved_count = 0
    positions = []
    prev_position = None  # สำหรับ tracking
    
    # ตรวจสอบว่าเป็น Raspberry Pi หรือไม่ (ตรวจสอบครั้งเดียวต่อ request)
    is_raspberry_route = platform.system() == 'Linux' and os.path.exists('/proc/device-tree/model')
    if is_raspberry_route:
        try:
            with open('/proc/device-tree/model', 'r') as f:
                model = f.read().strip()
                if 'Raspberry Pi' in model:
                    is_raspberry_route = True
        except:
            is_raspberry_route = False
    
    # ประมวลผลแต่ละเฟรม
    for i, filename in enumerate(frame_files):
        filepath = os.path.join(frames_dir, filename)
        
        try:
            # อ่านเฟรม
            img = cv2.imread(filepath)
            if img is None:
                continue
            
            # ตรวจจับวัตถุสีแดงพร้อม tracking
            red_objects = detect_red_objects(img, prev_position)
            
            # ถ้าไม่พบ ให้ fallback ตรวจจับแบบไม่ใช้ prev_position
            # detect_red_objects จะตรวจสอบสีแดงให้แล้ว ไม่ต้อง validate เพิ่ม
            if not red_objects:
                red_objects = detect_red_objects(img, None)
            
            # ใช้ red_objects โดยตรงจาก detect_red_objects เพื่อให้ตำแหน่งตรงกับที่ตรวจจับได้จริง
            # ไม่ต้อง validate อีกครั้งเพราะ detect_red_objects ตรวจสอบสีแดงให้แล้ว
            validated_objects = red_objects if red_objects else []

            # วาดไม้วัดและทำเครื่องหมายวัตถุ (ใช้เฉพาะที่ผ่านการยืนยัน)
            annotated_frame = draw_ruler_and_mark_object(img, validated_objects, i + 1)
            
            # บันทึกเฟรม
            output_path = os.path.join(output_dir, filename)
            success = cv2.imwrite(output_path, annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            if success:
                saved_count += 1
                
                # อัปเดตตำแหน่งสำหรับ tracking
                if validated_objects:
                    prev_position = validated_objects[0]['center']
                
                # เก็บข้อมูลตำแหน่ง
                if validated_objects:
                    from positions_utils import pixel_to_mm
                    for obj in validated_objects:
                        center = obj['center']
                        distance_pixel = img.shape[1] - center[0]
                        distance_from_right = pixel_to_mm(distance_pixel)  # แปลงเป็น mm
                        confidence = obj.get('confidence', 1.0)
                        positions.append({
                            'frame': i + 1,
                            'filename': filename,
                            'x': center[0],
                            'distance_from_right': distance_from_right,
                            'area': obj['area'],
                            'confidence': confidence
                        })
        
        except Exception as e:
            continue
    
    return {
        'saved_count': saved_count,
        'total_frames': len(frame_files),
        'positions': positions
    }

@app.route('/api/frames/create_with_ruler', methods=['POST'])
def create_frames_with_ruler_api():
    """API disabled - use frames_with_ruler_N via /api/speed_analysis/analyze instead"""
    return jsonify({'success': False, 'error': 'This API is disabled; please use /api/speed_analysis/analyze instead'})

@app.route('/frames_with_ruler/<path:subpath>')
def serve_annotated_frame(subpath):
    """Serve annotated frames from frames_with_ruler_N directories"""
    try:
        # รองรับ frames_with_ruler_N/filename.jpg
        parts = subpath.split('/')
        if len(parts) == 1:
            # กรณี: /frames_with_ruler/filename.jpg (fallback - ไม่ควรเกิด)
            return "Error: The frames_with_ruler directory is deprecated. Please use frames_with_ruler_N", 404
        else:
            # กรณี: /frames_with_ruler/frames_with_ruler_N/filename.jpg
            directory = parts[0]
            filename = '/'.join(parts[1:])
            if not directory.startswith('frames_with_ruler_'):
                return "Error: Directory must follow the frames_with_ruler_N pattern", 404
            file_path = os.path.join(directory, filename)
            if not os.path.exists(file_path):
                return f"File not found: {file_path}", 404
            response = make_response(send_file(file_path))
            response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
            response.headers['Pragma'] = 'no-cache'
            response.headers['Expires'] = '0'
            return response
    except Exception as e:
        return f"Error: {str(e)}", 404

@app.route('/api/frames_with_ruler/list')
def list_frames_with_ruler():
    """List files available inside the frames_with_ruler directory"""
    try:
        output_dir = 'frames_with_ruler'
        if not os.path.exists(output_dir):
            return jsonify({'success': True, 'frames': [], 'total_count': 0})
        frame_files = []
        for filename in sorted(os.listdir(output_dir)):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                frame_files.append({'filename': filename, 'url': f'/frames_with_ruler/{filename}', 'size': os.path.getsize(os.path.join(output_dir, filename))})
        resp = jsonify({'success': True, 'frames': frame_files, 'total_count': len(frame_files)})
        resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        resp.headers['Pragma'] = 'no-cache'
        resp.headers['Expires'] = '0'
        return resp
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


def get_current_round():
    """Read the current round from position_round_counter.txt or available frame_green_possition_N.csv files
    
    ใช้ max(จาก counter file, จาก CSV files) เพื่อให้แน่ใจว่าได้รอบที่ถูกต้องแม้ลบรอบไปแล้ว
    """
    try:
        # อ่าน max round จากไฟล์ CSV ที่มีอยู่
        max_round_from_csv = 0
        for f in os.listdir("."):
            if f.startswith("frame_green_possition_") and f.endswith(".csv"):
                try:
                    round_num = int(f.replace('frame_green_possition_', '').replace('.csv', ''))
                    if round_num > max_round_from_csv:
                        max_round_from_csv = round_num
                except:
                    continue
        
        # อ่านจาก position_round_counter.txt
        max_round_from_counter = 0
        if os.path.exists('position_round_counter.txt'):
            try:
                with open('position_round_counter.txt', 'r', encoding='utf-8') as f:
                    round_str = f.read().strip()
                    if round_str:
                        max_round_from_counter = int(round_str)
            except:
                pass
        
        # ใช้ค่าที่มากที่สุดระหว่าง counter file และ CSV files
        max_round = max(max_round_from_csv, max_round_from_counter)
        
        if max_round > 0:
            return max_round
        
        # ถ้าไม่มี counter file และไม่มีข้อมูลใน CSV แสดงว่ารีเซ็ตแล้ว - ให้ return 0 เพื่อให้ increment_round() จะได้ return 1
        return 0
    except Exception as e:
        print(f"⚠️ Unable to read round information: {e}")
        import traceback
        traceback.print_exc()
    
    # ถ้าเกิด error ให้ return 0 เพื่อให้ increment_round() จะได้ return 1
    return 0

def increment_round():
    """Increment the frame round counter and persist it to position_round_counter.txt"""
    try:
        current_round = get_current_round()
        # ถ้า current_round เป็น 0 (รีเซ็ตแล้ว) ให้เริ่มที่ 1
        if current_round <= 0:
            next_round = 1
        else:
            next_round = current_round + 1
        
        # บันทึก round ใหม่ลง position_round_counter.txt
        with open('position_round_counter.txt', 'w', encoding='utf-8') as f:
            f.write(str(next_round))
        
        print(f"✅ Incremented frame round to {next_round}")
        return next_round
    except Exception as e:
        print(f"⚠️ Unable to increment round: {e}")
        # ถ้าไม่สามารถเพิ่มได้ ให้ return 1 (รอบแรก)
        return 1


if __name__ == '__main__':
    # รันเซิร์ฟเวอร์บน Raspberry Pi
    # สร้าง ThreadedWSGIServer สำหรับ production
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    # สำหรับ production mode บน Raspberry Pi
    if debug:
        app.run(host='0.0.0.0', port=port, debug=True, threaded=True)
    else:
        # Production mode - ปิด debug
        app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
