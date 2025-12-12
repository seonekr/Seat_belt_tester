import os
import csv
import json
from statistics import mean
from typing import Dict, Optional

import pandas as pd


# Centralized constants
HISTORY_CSV = 'frame_green_possition.csv'  # keep original filename to avoid breaking references
ROUND_COUNTER = 'position_round_counter.txt'
PIXEL_TO_MM_CONFIG = 'pixel_to_mm_config.json'
AVERAGE_SPEED_FPS = 30
# ใช้เฉพาะ 14 เฟรม (เริ่มจาก motion_start_frame) ตาม requirement ล่าสุด
AVERAGE_SPEED_WINDOW = 16
MOTION_MOVEMENT_THRESHOLD_PX = 3.0


def get_pixel_to_mm_scale() -> float:
    """อ่าน scale factor สำหรับแปลง pixel เป็น mm (default: 0.3 mm/pixel)"""
    try:
        if os.path.exists(PIXEL_TO_MM_CONFIG):
            with open(PIXEL_TO_MM_CONFIG, 'r', encoding='utf-8') as f:
                config = json.load(f)
                return float(config.get('pixel_to_mm', 0.3))
    except Exception:
        pass
    return 0.3  # default: 1 pixel = 0.3 mm


def pixel_to_mm(pixel_value: float) -> float:
    """แปลงค่า pixel เป็น mm (เพิ่มความแม่นยำเป็น 3 ทศนิยม)"""
    scale = get_pixel_to_mm_scale()
    # ใช้ความแม่นยำสูงขึ้น (3 ทศนิยม) และใช้ float precision ที่ดีกว่า
    result = float(pixel_value) * float(scale)
    return round(result, 3)  # เพิ่มความแม่นยำเป็น 3 ทศนิยม


def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def save_round_from_frame_data(frame_data: list) -> dict:
    """Append a new round computed from frame_data directly into HISTORY_CSV."""
    try:
        rows = []
        for f in frame_data:
            distance_from_right = 0.0
            if f.get('red_objects_count', 0) > 0 and f.get('red_objects'):
                obj = f['red_objects'][0]
                cx = obj['center'][0]
                distance_pixel = f['width'] - cx
                distance_from_right = pixel_to_mm(distance_pixel)  # แปลงเป็น mm
            rows.append((f['frame_number'], distance_from_right))

        df_hist = _read_csv(HISTORY_CSV)
        current_round = _read_round_counter()
        if not df_hist.empty and 'round' in df_hist.columns:
            try:
                current_round = max(current_round, int(pd.to_numeric(df_hist['round'], errors='coerce').max() or 0))
            except Exception:
                pass
        next_round = current_round + 1

        out = pd.DataFrame(rows, columns=['frame', 'distance_from_right'])
        out.insert(0, 'round', next_round)
        df_merged = pd.concat([df_hist, out], ignore_index=True) if not df_hist.empty else out
        df_merged.to_csv(HISTORY_CSV, index=False)
        _write_round_counter(next_round)
        return {'success': True, 'round': next_round}
    except Exception as e:
        return {'success': False, 'error': str(e)}


def get_series_for_chart() -> dict:
    """อ่านข้อมูลจากไฟล์ frame_green_possition_N.csv ทั้งหมดและส่งกลับเป็น series สำหรับกราฟ"""
    try:
        csv_files = []
        for f in sorted(os.listdir(".")):
            if f.startswith("frame_green_possition_") and f.endswith(".csv"):
                try:
                    round_num = int(f.replace('frame_green_possition_', '').replace('.csv', ''))
                    csv_files.append((round_num, f))
                except:
                    continue
        
        if not csv_files:
            return {'success': False, 'error': 'no_data'}
        
        def process_csv(path: str):
            df = _read_csv(path)
            if df.empty or 'frame' not in df.columns or 'distance_from_right' not in df.columns:
                return None
            df = df.copy()
            df['frame'] = pd.to_numeric(df['frame'], errors='coerce')
            df['distance_from_right'] = pd.to_numeric(df['distance_from_right'], errors='coerce')
            df = df.dropna(subset=['frame', 'distance_from_right'])
            if df.empty:
                return None
            # ข้อมูลในไฟล์ frame_green_possition_*.csv ถูกแปลงเป็น mm อยู่แล้ว
            # หลีกเลี่ยงการคูณซ้ำด้วย pixel_to_mm เพื่อไม่ให้ความเร็วเฉลี่ยต่ำเกินจริง
            frames = df['frame'].astype(int).tolist()
            distances = df['distance_from_right'].astype(float).tolist()
            return frames, distances, path
        
        processed = {}
        for round_num, csv_path in csv_files:
            try:
                result = process_csv(csv_path)
                if result is None:
                    continue
                processed[round_num] = result
            except Exception as e:
                print(f"⚠️  เกิดข้อผิดพลาดในการอ่าน {csv_path}: {e}")
                continue
        
        if not processed:
            return {'success': False, 'error': 'no_data'}
        
        # อ่านข้อมูล motion_frames_count จาก CSV
        motion_frames_map = {}
        try:
            motion_count_csv = 'motion_frames_count.csv'
            if os.path.exists(motion_count_csv):
                df_motion = _read_csv(motion_count_csv)
                if not df_motion.empty and 'round' in df_motion.columns and 'motion_frames_count' in df_motion.columns:
                    for _, row in df_motion.iterrows():
                        round_key = int(row['round']) if pd.notna(row['round']) else None
                        count = int(row['motion_frames_count']) if pd.notna(row['motion_frames_count']) else 0
                        if round_key is not None:
                            motion_frames_map[round_key] = count
        except Exception as e:
            print(f"⚠️  เกิดข้อผิดพลาดในการอ่าน motion_frames_count.csv: {e}")
        
        series = []
        for round_num in sorted(processed.keys()):
            frames, distances, csv_path = processed[round_num]
            frame_distance_map = {frame: value for frame, value in zip(frames, distances)}
            
            # อ่าน motion_start_frame และ motion_end_frame จาก CSV (ไม่ต้องคำนวณใหม่)
            motion_start_frame = None
            motion_end_frame = None
            try:
                df_meta = _read_csv(csv_path)
                if 'motion_start_frame' in df_meta.columns and 'motion_end_frame' in df_meta.columns:
                    # อ่านค่าจากแถวแรก (ทุกแถวมีค่าเดียวกัน)
                    motion_start_val = df_meta['motion_start_frame'].iloc[0] if len(df_meta) > 0 else None
                    motion_end_val = df_meta['motion_end_frame'].iloc[0] if len(df_meta) > 0 else None
                    if pd.notna(motion_start_val):
                        motion_start_frame = int(motion_start_val)
                    if pd.notna(motion_end_val):
                        motion_end_frame = int(motion_end_val)
            except Exception as e:
                print(f"⚠️  เกิดข้อผิดพลาดในการอ่าน motion frames จาก {csv_path}: {e}")
            
            # อ่านจำนวนเฟรมที่เคลื่อนที่จาก motion_frames_count.csv
            motion_frames_count = 0
            if round_num in motion_frames_map:
                motion_frames_count = motion_frames_map[round_num]
            elif motion_start_frame is not None and motion_end_frame is not None:
                # ถ้าไม่มีใน CSV ให้คำนวณจาก motion_start_frame และ motion_end_frame
                motion_frames_count = motion_end_frame - motion_start_frame + 1
            
            # เงื่อนไข Good: motion_frames_count อยู่ระหว่าง 16-19 (รวม 16 และ 19)
            # อื่นๆ = Bad
            within_baseline = (motion_frames_count >= 16 and motion_frames_count <= 19)
            
            speed_frames = []
            missing_frames = []
            baseline_frame_start = motion_start_frame
            baseline_frame_end = motion_end_frame

            if motion_start_frame is not None:
                speed_frames = [motion_start_frame + i for i in range(AVERAGE_SPEED_WINDOW)]
                if baseline_frame_end is None:
                    baseline_frame_end = speed_frames[-1] if speed_frames else None
                missing_frames = [frame for frame in speed_frames if frame not in frame_distance_map]

            speeds_per_frame = []
            avg_speed = None
            if speed_frames and len(speed_frames) >= 2:
                available_frames = [frame for frame in speed_frames if frame in frame_distance_map]
                for f0, f1 in zip(available_frames, available_frames[1:]):
                    delta = frame_distance_map[f1] - frame_distance_map[f0]
                    speeds_per_frame.append(delta * AVERAGE_SPEED_FPS)
                if speeds_per_frame:
                    avg_speed = mean(speeds_per_frame)

            series.append({
                'round': round_num,
                'frames': frames,
                'distances': distances,
                'is_within_baseline': within_baseline,
                'baseline_limit': baseline_frame_end,
                'baseline_frame_start': baseline_frame_start,
                'baseline_frame_end': baseline_frame_end,
                'baseline_min': 16,  # motion_frames_count > 15
                'baseline_max': 19,  # motion_frames_count <= 19
                'baseline_source': 'motion_frames_count_v1',
                'avg_speed_mm_per_s': avg_speed,
                'speed_missing_frames': missing_frames,
                'motion_start_frame': motion_start_frame,
                'motion_end_frame': motion_end_frame,
                'motion_frames_count': motion_frames_count,
                'speeds_mm_per_s': speeds_per_frame,
            })
        
        return {'success': True, 'series': series}
    except Exception as e:
        return {'success': False, 'error': str(e)}




def _read_round_counter() -> int:
    if not os.path.exists(ROUND_COUNTER):
        return 0
    try:
        with open(ROUND_COUNTER, 'r', encoding='utf-8') as f:
            return int(f.read().strip() or '0')
    except Exception:
        return 0


def _write_round_counter(value: int) -> None:
    try:
        with open(ROUND_COUNTER, 'w', encoding='utf-8') as f:
            f.write(str(value))
    except Exception:
        pass


def commit_round_from_latest() -> dict:
    """Append latest result as the next round to HISTORY_CSV, preserving old rounds."""
    LATEST_CSV = 'frame_green_possition_latest.csv'
    df_latest = _read_csv(LATEST_CSV)
    df_hist = _read_csv(HISTORY_CSV)

    if df_latest.empty and df_hist.empty:
        return {'success': False, 'error': 'no_latest'}

    # determine next round
    current_round = _read_round_counter()
    if not df_hist.empty and 'round' in df_hist.columns:
        try:
            current_round = max(current_round, int(pd.to_numeric(df_hist['round'], errors='coerce').max() or 0))
        except Exception:
            pass

    if not df_latest.empty and 'round' not in df_latest.columns and all(k in df_latest.columns for k in ['frame', 'distance_from_right']):
        next_round = current_round + 1
        df_out = df_latest.copy()
        df_out.insert(0, 'round', next_round)
        df_merged = pd.concat([df_hist, df_out], ignore_index=True) if not df_hist.empty else df_out
        df_merged.to_csv(HISTORY_CSV, index=False)
        _write_round_counter(next_round)
        return {'success': True, 'round': next_round}

    # If only history exists, duplicate latest round as new round to avoid blocking
    if not df_hist.empty and 'round' in df_hist.columns:
        try:
            latest_round = int(pd.to_numeric(df_hist['round'], errors='coerce').max())
        except Exception:
            latest_round = 0
        next_round = latest_round + 1
        part = df_hist[df_hist['round'] == latest_round].copy()
        part['round'] = next_round
        df_out = pd.concat([df_hist, part], ignore_index=True)
        df_out.to_csv(HISTORY_CSV, index=False)
        _write_round_counter(next_round)
        return {'success': True, 'round': next_round}

    return {'success': False, 'error': 'bad_structure'}


def reset_positions() -> dict:
    try:
        if os.path.exists(HISTORY_CSV):
            os.remove(HISTORY_CSV)
        if os.path.exists(ROUND_COUNTER):
            os.remove(ROUND_COUNTER)
        with open(HISTORY_CSV, 'w', encoding='utf-8') as f:
            f.write('frame,distance_from_right\n')
        return {'success': True}
    except Exception as e:
        return {'success': False, 'error': str(e)}


