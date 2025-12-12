"""
โมดูลสำหรับตรวจจับวัตถุสีเขียวในภาพ
แยกออกมาจาก app.py เพื่อให้โค้ดเป็นระเบียบและง่ายต่อการดูแล
"""
import cv2
import numpy as np
import platform
import os


def detect_green_objects(frame, prev_position=None):
    """
    ตรวจจับวัตถุสีเขียวในเฟรมภาพ
    
    Args:
        frame: ภาพที่ต้องการตรวจจับ (BGR format)
        prev_position: ตำแหน่งก่อนหน้า (x, y) สำหรับการกรองวัตถุ
        
    Returns:
        list: รายการวัตถุที่พบ แต่ละวัตถุมี keys: center, area, bbox, confidence
    """
    # ตรวจสอบว่าเป็น Raspberry Pi หรือไม่
    is_raspberry = platform.system() == 'Linux' and os.path.exists('/proc/device-tree/model')
    if is_raspberry:
        try:
            with open('/proc/device-tree/model', 'r') as f:
                model = f.read().strip()
                if 'Raspberry Pi' in model:
                    is_raspberry = True
        except:
            pass
    
    if is_raspberry:
        # Raspberry Pi: ใช้ Gaussian blur (เร็วกว่า bilateralFilter) + CLAHE
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)  # ลด noise แบบเบา
        hsv0 = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv0)
        # ใช้ CLAHE แบบเบา (tile เล็กกว่า) สำหรับ Raspberry Pi
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))  # tile เล็กกว่าที่ใช้ได้เร็วขึ้น
            v = clahe.apply(v)
        except Exception:
            pass
        hsv = cv2.merge([h, s, v])
    else:
        # Windows/Desktop: ใช้วิธีการประมวลผลเต็มรูปแบบ
        denoised = cv2.bilateralFilter(frame, 5, 50, 50)
        hsv0 = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv0)
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            v = clahe.apply(v)
        except Exception:
            pass
        hsv = cv2.merge([h, s, v])
    
    height, width = frame.shape[:2]

    def find_green_objects_multi_level():
        """Detect using multi-level thresholds (structure based on ap2.py)"""
        all_objects = []
        
        # ปรับเกณฑ์ตาม platform (ปรับให้เหมาะกับสีเขียวมากขึ้น)
        if is_raspberry:
            # Raspberry Pi: ใช้เกณฑ์ที่เข้มงวดขึ้นเพื่อลด false positives
            s_min = 50          # เพิ่มความเข้มงวด
            v_min = 40          # เพิ่มความเข้มงวด
            s_min_relaxed = 35  # ผ่อนคลายเล็กน้อย
            v_min_relaxed = 30  # ผ่อนคลายเล็กน้อย
        else:
            # Windows/Desktop: ใช้เกณฑ์มาตรฐาน
            s_min = 50
            v_min = 40
            s_min_relaxed = 35
            v_min_relaxed = 30

        # ระดับ 1: เกณฑ์มาตรฐาน (สำหรับวัตถุที่ชัดเจน) - สีเขียว
        # ปรับ range ให้แคบลงเพื่อความแม่นยำ
        lower_green1 = np.array([45, s_min, v_min])  # เริ่มจาก 45 แทน 40
        upper_green1 = np.array([75, 255, 255])      # ไปถึง 75 แทน 80
        
        mask1 = cv2.inRange(hsv, lower_green1, upper_green1)
        mask_level1 = mask1
        
        # ระดับ 2: เกณฑ์ผ่อนคลาย (สำหรับวัตถุที่เบลอหรือมืด) - สีเขียว
        lower_green1_relaxed = np.array([40, s_min_relaxed, v_min_relaxed])
        upper_green1_relaxed = np.array([80, 255, 255])
        
        mask1_relaxed = cv2.inRange(hsv, lower_green1_relaxed, upper_green1_relaxed)
        mask_level2 = mask1_relaxed
        
        # ใช้ morphological operations เพื่อปรับปรุงการตรวจจับ (ใช้แบบเดียวกับ ap2.py)
        if not is_raspberry:
            kernel_small = np.ones((3, 3), np.uint8)
            kernel_large = np.ones((5, 5), np.uint8)
            mask_level1 = cv2.morphologyEx(mask_level1, cv2.MORPH_OPEN, kernel_small)
            mask_level1 = cv2.morphologyEx(mask_level1, cv2.MORPH_CLOSE, kernel_large)
            mask_level2 = cv2.morphologyEx(mask_level2, cv2.MORPH_OPEN, kernel_small)
            mask_level2 = cv2.morphologyEx(mask_level2, cv2.MORPH_CLOSE, kernel_large)
        else:
            # Raspberry Pi: ใช้ operations เพื่อรวมวัตถุเบลอที่แยกกัน (ใช้แบบเดียวกับ ap2.py)
            kernel_tiny = np.ones((2, 2), np.uint8)
            kernel_close = np.ones((3, 3), np.uint8)  # close เพื่อรวมชิ้นส่วน
            mask_level1 = cv2.morphologyEx(mask_level1, cv2.MORPH_OPEN, kernel_tiny)
            mask_level1 = cv2.morphologyEx(mask_level1, cv2.MORPH_CLOSE, kernel_close)
            mask_level2 = cv2.morphologyEx(mask_level2, cv2.MORPH_OPEN, kernel_tiny)
            mask_level2 = cv2.morphologyEx(mask_level2, cv2.MORPH_CLOSE, kernel_close)
        
        # หา contours โดยเพิ่มขอบ 1px กันกรณีชิดขอบภาพ
        def find_contours_with_border(mask):
            padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
            contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            adjusted = []
            for c in contours:
                c = c - np.array([[[1, 1]]])  # เลื่อนพิกัดกลับ
                adjusted.append(c)
            return adjusted

        contours1 = find_contours_with_border(mask_level1)
        contours2 = find_contours_with_border(mask_level2)
        
        # รวม contours จากทั้งสองระดับ
        all_contours = contours1 + contours2
        
        # กรอง contours ที่ซ้อนทับกัน (โดยเฉพาะสำหรับ Raspberry Pi)
        if is_raspberry and len(all_contours) > 1:
            # เรียงตาม area จากมากไปน้อย
            all_contours.sort(key=cv2.contourArea, reverse=True)
            filtered_contours = []
            for c in all_contours:
                is_duplicate = False
                x_c, y_c, w_c, h_c = cv2.boundingRect(c)
                center_c = (x_c + w_c // 2, y_c + h_c // 2)
                
                for existing in filtered_contours:
                    x_e, y_e, w_e, h_e = cv2.boundingRect(existing)
                    center_e = (x_e + w_e // 2, y_e + h_e // 2)
                    # ตรวจสอบว่าซ้อนทับกันหรือใกล้กันมาก (ภายใน 40 pixels)
                    dist = np.sqrt((center_c[0] - center_e[0])**2 + (center_c[1] - center_e[1])**2)
                    if dist < 40:
                        # ถ้าซ้อนทับกัน ให้เลือกตัวที่ area ใหญ่กว่า
                        if cv2.contourArea(c) > cv2.contourArea(existing):
                            filtered_contours.remove(existing)
                            filtered_contours.append(c)
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    filtered_contours.append(c)
            
            contours = filtered_contours
        else:
            contours = all_contours
        
        # พื้นที่ขั้นต่ำ (ปรับให้เหมาะสม)
        if is_raspberry:
            min_area = 150  # เพิ่มขึ้นเพื่อลด false positives
        else:
            min_area = 150  # Desktop: มาตรฐาน
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                x, y, w, h = cv2.boundingRect(contour)
                
                # ตรวจสอบ aspect ratio (เข้มงวดขึ้น)
                if h > 0:
                    aspect_ratio = w / h
                    # ปรับให้เข้มงวดขึ้น: ยอมรับเฉพาะอัตราส่วนที่สมเหตุสมผล
                    if aspect_ratio <= 0.2 or aspect_ratio >= 5.0:
                        continue
                
                # ตรวจสอบ compactness (ปรับตาม platform - เข้มงวดขึ้น)
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    compactness = 4 * np.pi * area / (perimeter * perimeter)
                    compactness_threshold = 0.05 if is_raspberry else 0.06  # เพิ่มความเข้มงวด
                    if compactness < compactness_threshold:
                        continue
                
                # Fallback RGB ratio สำหรับกรณีสีเขียวอิ่มต่ำ (เข้มงวดขึ้น)
                roi = frame[max(0, y-2):min(height, y+h+2), max(0, x-2):min(width, x+w+2)]
                rgb_ok = True
                try:
                    r = roi[:, :, 2].astype(np.float32)
                    g = roi[:, :, 1].astype(np.float32)
                    b = roi[:, :, 0].astype(np.float32)
                    # ปรับ threshold ตาม platform (เข้มงวดขึ้น)
                    if is_raspberry:
                        # Raspberry Pi: เข้มงวดขึ้นเพื่อลด false positives
                        green_threshold = 1.30  # เพิ่มความเข้มงวด
                        diff_threshold = 22     # เพิ่มความเข้มงวด
                        rgb_ratio_min = 0.15    # เพิ่มความเข้มงวด
                    else:
                        green_threshold = 1.30
                        diff_threshold = 22
                        rgb_ratio_min = 0.15
                    
                    mask_rgb = (g > green_threshold * r) & (g > green_threshold * b) & ((g - np.maximum(r, b)) > diff_threshold)
                    rgb_ratio = float(np.count_nonzero(mask_rgb)) / float(mask_rgb.size) if mask_rgb.size else 0.0
                    rgb_ok = rgb_ratio >= rgb_ratio_min
                except Exception:
                    rgb_ok = True

                cx = x + w // 2
                cy = y + h // 2

                all_objects.append({
                    'center': (cx, cy),
                    'area': float(area),
                    'bbox': (x, y, w, h),
                    'confidence': 1.0 if area > 600 else (0.85 if rgb_ok else 0.6)
                })
        
        return all_objects
    
    objects = find_green_objects_multi_level()
    
    # กรองวัตถุที่อยู่ผิดตำแหน่ง (วัตถุควรเคลื่อนที่แนวนอนเท่านั้น) (ใช้แบบเดียวกับ ap2.py)
    filtered_objects = []
    frame_height = frame.shape[0]
    
    if prev_position:
        prev_y = prev_position[1]
        max_y_deviation = 20  # ลดเป็น 20 px
        max_y_down = 10  # ยอมให้เคลื่อนลงได้ไม่เกิน 10 px
        
        for obj in objects:
            center_y = obj['center'][1]
            y_diff = abs(center_y - prev_y)
            y_down = center_y - prev_y
            
            if y_diff < max_y_deviation and y_down < max_y_down:
                filtered_objects.append(obj)
    else:
        bottom_threshold = frame_height * 0.7
        for obj in objects:
            center_y = obj['center'][1]
            if center_y < bottom_threshold:
                filtered_objects.append(obj)
    
    objects = filtered_objects
    
    # ถ้าไม่พบวัตถุแต่มีตำแหน่งก่อนหน้า ให้ค้นหาในบริเวณใกล้เคียง (แนวนอนเท่านั้น)
    if not objects and prev_position is not None:
        px, py = prev_position
        search_radius_x = 150  # แนวนอนกว้าง
        search_radius_y = 30   # แนวตั้งแคบ
        
        x1 = max(0, px - search_radius_x)
        y1 = max(0, py - search_radius_y)
        x2 = min(width, px + search_radius_x)
        y2 = min(height, py + search_radius_y)
        
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # ใช้เกณฑ์ผ่อนคลายสำหรับ fallback search (สีเขียว)
            lower_green1 = np.array([30, 30, 20])
            upper_green1 = np.array([85, 255, 255])
            
            mask1 = cv2.inRange(hsv_roi, lower_green1, upper_green1)
            roi_mask = mask1
            
            contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                
                if area > 100:
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    
                    center_x = x1 + x + w // 2
                    center_y = y1 + y + h // 2
                    
                    # ตรวจสอบว่า Y ใกล้เคียงกับตำแหน่งก่อนหน้า
                    y_diff = abs(center_y - py)
                    if y_diff < 40:
                        objects.append({
                            'center': (center_x, center_y),
                            'area': float(area),
                            'bbox': (x1 + x, y1 + y, w, h),
                            'confidence': 0.5
                        })
    
        # ถ้ามีตำแหน่งก่อนหน้า ให้เลือกวัตถุที่ใกล้ที่สุดในแนวนอน และเคลื่อนที่ไม่เร็วเกินไป
        if prev_position and objects:
            px, py = prev_position
            
            # กรองวัตถุที่เคลื่อนที่เร็วผิดปกติ แต่ยอมรับกรณีหยุดนิ่ง/ขยับน้อย (เฟรมท้ายๆ)
            max_speed = 70
            valid_objects = []
            for obj in objects:
                ox, oy = obj['center']
                distance = np.sqrt((ox - px)**2 + (oy - py)**2)
                dx = ox - px  # การเปลี่ยนแปลงใน X (บวก = ขวา, ลบ = ซ้าย)
                
                # อนุโลมกรณีหยุดนิ่ง: หากระยะเคลื่อนที่รวมเล็กมาก ให้ผ่านแม้ dx ไม่เป็นลบ
                # ปกติยังคงต้องไปทางซ้าย แต่ถ้า |dx| <= 6 หรือ distance <= 8 ถือว่าเป็นเฟรมหยุด/ช้า
                if distance <= max_speed and (dx < -3 or abs(dx) <= 6 or distance <= 8):
                    valid_objects.append(obj)
            
            if valid_objects:
                objects = valid_objects
            else:
                # ถ้าไม่มีวัตถุที่ผ่านการกรอง ให้ใช้วัตถุที่ใกล้ที่สุด โดยให้ความสำคัญกับไปทางซ้ายก่อน
                if objects:
                    # กรองเฉพาะวัตถุที่เคลื่อนที่ไปทางซ้าย หากไม่มี ให้ใช้วัตถุที่ระยะสั้นที่สุด (หยุดนิ่ง)
                    left_objects = []
                    for obj in objects:
                        ox, oy = obj['center']
                        dx = ox - px
                        if dx < 0:  # เคลื่อนที่ไปทางซ้าย
                            left_objects.append(obj)
                    
                    if left_objects:
                        objects = left_objects
                    else:
                        # เลือกตัวที่ใกล้ที่สุดแทน (รองรับกรณีหยุดนิ่ง)
                        objects.sort(key=lambda o: np.hypot(o['center'][0]-px, o['center'][1]-py))
                        objects = [objects[0]] if objects else []
        
        if objects:
            def score_object(obj):
                ox, oy = obj['center']
                dx = abs(ox - px)
                dy = abs(oy - py)
                distance_score = (dx * 0.7 + dy * 0.3)
                confidence = obj.get('confidence', 1.0)
                area = obj['area']
                return distance_score - (confidence * 100) - (area * 0.1)
            
            objects.sort(key=score_object)
            objects = [objects[0]]
    else:
        # เรียงลำดับตาม confidence และ compactness (ให้ความสำคัญกับรูปร่างมากกว่าพื้นที่)
        def sort_key(obj):
            confidence = obj.get('confidence', 1.0)
            area = obj['area']
            bbox = obj['bbox']
            w, h = bbox[2], bbox[3]
            aspect_ratio = w / h if h > 0 else 0
            # คำนวณ compactness
            perimeter = 2 * (w + h)  # ประมาณการ
            compactness = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            return (confidence, compactness, area)
        
        objects.sort(key=sort_key, reverse=True)
        
        # กรองวัตถุที่ซ้อนทับกัน
        if len(objects) > 1:
            filtered = [objects[0]]
            for obj in objects[1:]:
                is_duplicate = False
                for existing in filtered:
                    dist = np.sqrt((obj['center'][0] - existing['center'][0])**2 + 
                                  (obj['center'][1] - existing['center'][1])**2)
                    if dist < 50:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    filtered.append(obj)
            objects = filtered[:1]
    
    return objects


def calculate_speed_per_frame(prev_objects, curr_objects):
    """
    คำนวณความเร็วของวัตถุในแต่ละเฟรม
    
    Args:
        prev_objects: รายการวัตถุจากเฟรมก่อนหน้า
        curr_objects: รายการวัตถุจากเฟรมปัจจุบัน
        
    Returns:
        list: รายการข้อมูลความเร็วของวัตถุแต่ละตัว
    """
    speeds = []
    
    if not prev_objects or not curr_objects:
        return speeds
    
    # ใช้ Hungarian algorithm สำหรับการจับคู่วัตถุที่ดีที่สุด
    def calculate_distance(obj1, obj2):
        center1 = obj1['center']
        center2 = obj2['center']
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    # สร้าง distance matrix
    distance_matrix = []
    for curr_obj in curr_objects:
        row = []
        for prev_obj in prev_objects:
            distance = calculate_distance(curr_obj, prev_obj)
            # เพิ่มการพิจารณาขนาดวัตถุด้วย
            area_ratio = abs(curr_obj['area'] - prev_obj['area']) / max(curr_obj['area'], prev_obj['area'])
            # ถ้าขนาดต่างกันมาก ให้เพิ่มค่า distance
            if area_ratio > 0.5:
                distance *= (1 + area_ratio)
            row.append(distance)
        distance_matrix.append(row)
    
    # จับคู่วัตถุแบบ greedy (เลือกคู่ที่ดีที่สุดก่อน)
    used_prev = set()
    used_curr = set()
    
    # สร้าง list ของ (distance, curr_idx, prev_idx)
    pairs = []
    for i, row in enumerate(distance_matrix):
        for j, dist in enumerate(row):
            pairs.append((dist, i, j))
    
    # เรียงตาม distance จากน้อยไปมาก
    pairs.sort()
    
    for dist, curr_idx, prev_idx in pairs:
        if curr_idx not in used_curr and prev_idx not in used_prev:
            # ตรวจสอบว่า distance ไม่เกินขีดจำกัด
            if dist < 150:  # เพิ่มขีดจำกัดจาก 100 เป็น 150
                curr_obj = curr_objects[curr_idx]
                prev_obj = prev_objects[prev_idx]
                
                # คำนวณความเร็วแบบปรับปรุง
                curr_center = curr_obj['center']
                prev_center = prev_obj['center']
                
                dx = curr_center[0] - prev_center[0]
                dy = curr_center[1] - prev_center[1]
                
                # ใช้ magnitude ของ vector เป็นความเร็ว
                speed = np.sqrt(dx**2 + dy**2)
                
                # ตรวจสอบทิศทางการเคลื่อนไหว (ถ้าเคลื่อนไหวในทิศทางเดียวกัน ให้ความเร็วเป็นบวก)
                if dx != 0 or dy != 0:
                    # คำนวณมุมการเคลื่อนไหว
                    angle = np.arctan2(dy, dx)
                    
                    speeds.append({
                        'object_id': len(speeds),
                        'start_position': prev_center,
                        'end_position': curr_center,
                        'dx': dx,
                        'dy': dy,
                        'distance': dist,
                        'speed': speed,
                        'angle': float(angle),
                        'area_change': curr_obj['area'] - prev_obj['area'],
                        'area_ratio': curr_obj['area'] / prev_obj['area'] if prev_obj['area'] > 0 else 1
                    })
                
                used_curr.add(curr_idx)
                used_prev.add(prev_idx)
    
    return speeds


# ฟังก์ชัน alias สำหรับความเข้ากันได้ย้อนหลัง (ชื่อเดิมใน app.py)
# detect_red_objects ใช้ตรวจจับสีเขียว (ชื่อฟังก์ชันผิด แต่ใช้เพื่อความเข้ากันได้)
detect_red_objects = detect_green_objects

