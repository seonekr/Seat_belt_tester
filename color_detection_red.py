"""
โมดูลสำหรับตรวจจับวัตถุสีแดงในภาพ
แยกออกมาจาก app.py เพื่อให้โค้ดเป็นระเบียบและง่ายต่อการดูแล
"""
import cv2
import numpy as np
import platform
import os


def detect_red_objects(frame, prev_position=None):
    """
    ตรวจจับวัตถุสีแดงในเฟรมภาพ
    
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
    
    # ใช้การประมวลผลเดียวกันทั้ง Raspberry Pi และ PC เพื่อให้ผลลัพธ์สอดคล้องกัน
    # Raspberry Pi อาจช้ากว่า แต่ต้องให้ผลลัพธ์เหมือนกัน
    if is_raspberry:
        # Raspberry Pi: ใช้ bilateralFilter เหมือน PC แต่ลดพารามิเตอร์เล็กน้อยเพื่อความเร็ว
        # แต่ถ้าช้าเกินไป อาจใช้ Gaussian blur แทน แต่ควรปรับให้ผลลัพธ์ใกล้เคียงกัน
        try:
            # ลองใช้ bilateralFilter แบบเบา (เหมือน PC) ก่อน
            denoised = cv2.bilateralFilter(frame, 5, 50, 50)
            hsv0 = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
        except Exception:
            # ถ้า bilateralFilter ช้าเกินไป ใช้ Gaussian blur แทน
            blurred = cv2.GaussianBlur(frame, (5, 5), 0)
            hsv0 = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        h, s, v = cv2.split(hsv0)
        # ใช้ CLAHE เหมือน PC (8x8) เพื่อให้ผลลัพธ์เหมือนกัน
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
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

    def find_red_objects_multi_level():
        """Detect using multi-level thresholds - สีแดง"""
        all_objects = []
        
        # Threshold หลักสำหรับสีแดง (ให้แม่นยำมากกว่าผ่อนคลาย)
        s_min = 50
        v_min = 40
        s_min_relaxed = 55
        v_min_relaxed = 50

        # สีแดงใน HSV มี 2 ช่วง: [0-10] และ [170-180]
        # ระดับ 1: เกณฑ์มาตรฐาน (สำหรับวัตถุที่ชัดเจน) - สีแดง
        # ช่วงที่ 1: [0-10]
        lower_red1_a = np.array([0, s_min, v_min])
        upper_red1_a = np.array([10, 255, 255])
        mask1_a = cv2.inRange(hsv, lower_red1_a, upper_red1_a)
        
        # ช่วงที่ 2: [170-180]
        lower_red1_b = np.array([170, s_min, v_min])
        upper_red1_b = np.array([180, 255, 255])
        mask1_b = cv2.inRange(hsv, lower_red1_b, upper_red1_b)
        
        # รวมทั้งสองช่วง
        mask1 = cv2.bitwise_or(mask1_a, mask1_b)
        mask_level1 = mask1
        
        # ระดับ 2: เกณฑ์ผ่อนคลาย (สำหรับวัตถุที่เบลอหรือมืด) - สีแดง
        # ช่วงที่ 1: [0-15] (ขยายออก)
        lower_red1_relaxed_a = np.array([0, s_min_relaxed, v_min_relaxed])
        upper_red1_relaxed_a = np.array([12, 255, 255])
        mask1_relaxed_a = cv2.inRange(hsv, lower_red1_relaxed_a, upper_red1_relaxed_a)
        
        # ช่วงที่ 2: [165-180] (ขยายออก)
        lower_red1_relaxed_b = np.array([168, s_min_relaxed, v_min_relaxed])
        upper_red1_relaxed_b = np.array([180, 255, 255])
        mask1_relaxed_b = cv2.inRange(hsv, lower_red1_relaxed_b, upper_red1_relaxed_b)
        
        # รวมทั้งสองช่วง
        mask1_relaxed = cv2.bitwise_or(mask1_relaxed_a, mask1_relaxed_b)
        mask_level2 = mask1_relaxed
        
        # ใช้ morphological operations เหมือนกันทั้ง Raspberry Pi และ PC
        # เพื่อให้ผลลัพธ์สอดคล้องกัน
        # kernel เล็กเพื่อไม่ให้ขยายบริเวณที่ไม่ใช่สีแดง
        kernel_open = np.ones((3, 3), np.uint8)
        kernel_close_level1 = np.ones((2, 2), np.uint8)
        kernel_close_level2 = np.ones((2, 2), np.uint8)
        
        # Open เพื่อลบ noise ขนาดเล็ก
        mask_level1 = cv2.morphologyEx(mask_level1, cv2.MORPH_OPEN, kernel_open)
        # Close เพื่อรวมชิ้นส่วนที่ใกล้กัน แต่ใช้ kernel เล็กกว่าเพื่อไม่ขยายมาก
        mask_level1 = cv2.morphologyEx(mask_level1, cv2.MORPH_CLOSE, kernel_close_level1)
        mask_level2 = cv2.morphologyEx(mask_level2, cv2.MORPH_OPEN, kernel_open)
        mask_level2 = cv2.morphologyEx(mask_level2, cv2.MORPH_CLOSE, kernel_close_level2)
        mask_level2 = cv2.erode(mask_level2, kernel_close_level2, iterations=1)
        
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
        
        # รวม contours จากทั้งสองระดับพร้อมเก็บข้อมูลว่าแต่ละ contour มาจาก level ไหน
        contour_sources = []
        for c in contours1:
            contour_sources.append((c, 1))  # 1 = level 1 (strict)
        for c in contours2:
            contour_sources.append((c, 2))  # 2 = level 2 (relaxed)
        
        # กรอง contours ที่ซ้อนทับกัน - ใช้เหมือนกันทั้ง Raspberry Pi และ PC
        if len(contour_sources) > 1:
            # เรียงตาม area จากมากไปน้อย
            contour_sources.sort(key=lambda x: cv2.contourArea(x[0]), reverse=True)
            filtered_contours = []
            for c, level in contour_sources:
                is_duplicate = False
                x_c, y_c, w_c, h_c = cv2.boundingRect(c)
                center_c = (x_c + w_c // 2, y_c + h_c // 2)
                
                for existing_c, existing_level in filtered_contours:
                    x_e, y_e, w_e, h_e = cv2.boundingRect(existing_c)
                    center_e = (x_e + w_e // 2, y_e + h_e // 2)
                    # ตรวจสอบว่าซ้อนทับกันหรือใกล้กันมาก (ภายใน 40 pixels)
                    dist = np.sqrt((center_c[0] - center_e[0])**2 + (center_c[1] - center_e[1])**2)
                    if dist < 40:
                        # ถ้าซ้อนทับกัน ให้เลือกตัวที่ area ใหญ่กว่า
                        if cv2.contourArea(c) > cv2.contourArea(existing_c):
                            filtered_contours.remove((existing_c, existing_level))
                            filtered_contours.append((c, level))
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    filtered_contours.append((c, level))
            
            contour_sources = filtered_contours
        
        # พื้นที่ขั้นต่ำ - ใช้ค่าเดียวกันทั้ง Raspberry Pi และ PC
        min_area = 140

        def process_contours(contours):
            objs = []
            for contour, level in contours:
                area = cv2.contourArea(contour)
                if area <= min_area:
                    continue

                x, y, w, h = cv2.boundingRect(contour)

                # aspect ratio
                if h > 0:
                    aspect_ratio = w / h
                    if aspect_ratio <= 0.2 or aspect_ratio >= 5.0:
                        continue

                # compactness
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    compactness = 4 * np.pi * area / (perimeter * perimeter)
                    if compactness < 0.08:
                        continue

                # fill ratio + red ratio in bbox
                bbox_area = w * h
                if bbox_area > 0:
                    fill_ratio = area / bbox_area
                    # เข้มขึ้นเพื่อตัด bbox บวม
                    if fill_ratio < 0.32:
                        continue

                    bbox_roi = frame[max(0, y):min(height, y+h), max(0, x):min(width, x+w)]
                    if bbox_roi.size > 0:
                        hsv_bbox = cv2.cvtColor(bbox_roi, cv2.COLOR_BGR2HSV)
                        lower_red1 = np.array([0, 35, 30])
                        upper_red1 = np.array([15, 255, 255])
                        lower_red2 = np.array([165, 35, 30])
                        upper_red2 = np.array([180, 255, 255])
                        mask1_bbox = cv2.inRange(hsv_bbox, lower_red1, upper_red1)
                        mask2_bbox = cv2.inRange(hsv_bbox, lower_red2, upper_red2)
                        red_mask_bbox = cv2.bitwise_or(mask1_bbox, mask2_bbox)
                        red_ratio_in_bbox = np.count_nonzero(red_mask_bbox) / red_mask_bbox.size if red_mask_bbox.size > 0 else 0
                        # เข้มขึ้นเพื่อตัด bbox ที่รวมพื้นหลัง
                        if red_ratio_in_bbox < 0.20:
                            continue

                # RGB fallback
                roi = frame[max(0, y-2):min(height, y+h+2), max(0, x-2):min(width, x+w+2)]
                rgb_ok = True
                try:
                    r = roi[:, :, 2].astype(np.float32)
                    g = roi[:, :, 1].astype(np.float32)
                    b = roi[:, :, 0].astype(np.float32)
                    red_threshold = 1.30
                    diff_threshold = 22
                    rgb_ratio_min = 0.15

                    mask_rgb = (r > red_threshold * g) & (r > red_threshold * b) & ((r - np.maximum(g, b)) > diff_threshold)
                    rgb_ratio = float(np.count_nonzero(mask_rgb)) / float(mask_rgb.size) if mask_rgb.size else 0.0
                    rgb_ok = rgb_ratio >= rgb_ratio_min
                except Exception:
                    rgb_ok = True

                # centroid จาก mask สีใน contour ก่อน แล้วค่อย fallback
                contour_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.drawContours(contour_mask, [contour], -1, 255, -1)
                mask_level_selected = mask_level1 if level == 1 else mask_level2
                red_mask_in_contour = cv2.bitwise_and(mask_level_selected, contour_mask)
                M_primary = cv2.moments(red_mask_in_contour, binaryImage=True)
                if M_primary["m00"] > 80:
                    cx = int(M_primary["m10"] / M_primary["m00"])
                    cy = int(M_primary["m01"] / M_primary["m00"])
                    objs.append({
                        'center': (cx, cy),
                        'area': float(area),
                        'bbox': (x, y, w, h),
                        'confidence': 1.0 if area > 600 else (0.85 if rgb_ok else 0.6)
                    })
                    continue

                # fallback centroid (คง logicเดิม)
                roi_x1 = max(0, x - 2)
                roi_y1 = max(0, y - 2)
                roi_x2 = min(width, x + w + 2)
                roi_y2 = min(height, y + h + 2)
                roi_bgr = frame[roi_y1:roi_y2, roi_x1:roi_x2]

                if roi_bgr.size == 0:
                    cx = x + w // 2
                    cy = y + h // 2
                else:
                    r_roi = roi_bgr[:, :, 2].astype(np.float32)
                    g_roi = roi_bgr[:, :, 1].astype(np.float32)
                    b_roi = roi_bgr[:, :, 0].astype(np.float32)

                    red_advantage = np.maximum(0, r_roi - np.maximum(g_roi, b_roi))
                    brightness = (r_roi + g_roi + b_roi) / 3.0

                    red_ratio_r = np.where(r_roi > 0, r_roi / (g_roi + b_roi + 1), 0)
                    red_ratio_g = np.where(g_roi > 0, r_roi / (g_roi + 1), 0)
                    red_ratio_b = np.where(b_roi > 0, r_roi / (b_roi + 1), 0)

                    red_threshold = 1.30
                    is_red = (red_ratio_r >= red_threshold) & (red_ratio_g >= red_threshold) & (red_ratio_b >= red_threshold)
                    is_bright_enough = r_roi > 50

                    red_mask = (is_red & is_bright_enough).astype(np.uint8) * 255

                    redness_score = red_advantage * np.where(brightness > 40, 1.0, brightness / 40.0)
                    redness_score = np.where(red_mask > 0, redness_score, 0)

                    valid_pixels = redness_score[redness_score > 0]
                    if len(valid_pixels) > 15:
                        h_roi, w_roi = redness_score.shape
                        y_coords, x_coords = np.mgrid[0:h_roi, 0:w_roi]

                        center_x_roi = w_roi / 2.0
                        center_y_roi = h_roi / 2.0
                        dist_from_center = np.sqrt((x_coords - center_x_roi)**2 + (y_coords - center_y_roi)**2)
                        max_dist = np.sqrt(center_x_roi**2 + center_y_roi**2)
                        center_weight = np.maximum(0, 1.0 - (dist_from_center / max_dist) * 0.4)

                        total_weight = np.sum(redness_score)
                        if total_weight > 0:
                            weighted_score = (redness_score ** 2) * (1.0 + center_weight * 0.20)
                            total_weighted = np.sum(weighted_score)

                            if total_weighted > 0:
                                cx_roi = np.sum(x_coords * weighted_score) / total_weighted
                                cy_roi = np.sum(y_coords * weighted_score) / total_weighted
                                cx = int(roi_x1 + cx_roi)
                                cy = int(roi_y1 + cy_roi)
                            else:
                                M_all = cv2.moments(red_mask, binaryImage=True)
                                if M_all["m00"] > 30:
                                    cx_roi = M_all["m10"] / M_all["m00"]
                                    cy_roi = M_all["m01"] / M_all["m00"]
                                    cx = int(roi_x1 + cx_roi)
                                    cy = int(roi_y1 + cy_roi)
                                else:
                                    cx = x + w // 2
                                    cy = y + int(h * 0.35)
                        else:
                            M_all = cv2.moments(red_mask, binaryImage=True)
                            if M_all["m00"] > 30:
                                cx_roi = M_all["m10"] / M_all["m00"]
                                cy_roi = M_all["m01"] / M_all["m00"]
                                cx = int(roi_x1 + cx_roi)
                                cy = int(roi_y1 + cy_roi)
                            else:
                                cx = x + w // 2
                                cy = y + int(h * 0.35)
                    else:
                        y_cutoff = y + int(h * 0.5)
                        contour_mask[y_cutoff:, :] = 0

                        if level == 1:
                            red_mask_in_contour = cv2.bitwise_and(mask_level1, contour_mask)
                        else:
                            red_mask_in_contour = cv2.bitwise_and(mask_level2, contour_mask)

                        M_contour = cv2.moments(red_mask_in_contour, binaryImage=True)
                        if M_contour["m00"] > 0:
                            cx = int(M_contour["m10"] / M_contour["m00"])
                            cy = int(M_contour["m01"] / M_contour["m00"])
                        else:
                            cx = x + w // 2
                            cy = y + int(h * 0.35)

                objs.append({
                    'center': (cx, cy),
                    'area': float(area),
                    'bbox': (x, y, w, h),
                    'confidence': 1.0 if area > 600 else (0.85 if rgb_ok else 0.6)
                })
            return objs

        # ประมวลผล level 1 ก่อน หากไม่มีจึงลอง level 2
        objects = process_contours([c for c in contour_sources if c[1] == 1])
        if not objects:
            objects = process_contours([c for c in contour_sources if c[1] == 2])

        return objects
    
    objects = find_red_objects_multi_level()
    
    # กรองวัตถุที่อยู่ผิดตำแหน่ง (วัตถุควรเคลื่อนที่แนวนอนเท่านั้น)
    filtered_objects = []
    frame_height = frame.shape[0]
    
    if prev_position:
        prev_y = prev_position[1]
        # เพิ่มความยืดหยุ่นในการกรองตำแหน่ง Y เพื่อรองรับการเคลื่อนที่ที่มากกว่า
        max_y_deviation = 40  # เพิ่มจาก 20 เป็น 40 px
        max_y_down = 20  # เพิ่มจาก 10 เป็น 20 px
        
        for obj in objects:
            center_y = obj['center'][1]
            y_diff = abs(center_y - prev_y)
            y_down = center_y - prev_y
            
            if y_diff < max_y_deviation and y_down < max_y_down:
                filtered_objects.append(obj)
    else:
        # สำหรับเฟรมแรก ให้ยอมรับวัตถุที่อยู่ด้านบน 70% ของภาพ
        # และรองรับวัตถุที่เริ่มต้นจากด้านขวา (X > width/2) สำหรับกรณี Round 3
        bottom_threshold = frame_height * 0.7
        right_threshold = width * 0.5  # กลางภาพ (ด้านขวา)
        
        for obj in objects:
            center_y = obj['center'][1]
            center_x = obj['center'][0]
            # ยอมรับวัตถุที่อยู่ด้านบน 70% ของภาพ
            # หรือวัตถุที่อยู่ด้านขวาของภาพ (สำหรับกรณีที่วัตถุเริ่มจากด้านขวา)
            if center_y < bottom_threshold or center_x > right_threshold:
                filtered_objects.append(obj)
    
    objects = filtered_objects
    
    # ถ้าไม่พบวัตถุแต่มีตำแหน่งก่อนหน้า ให้ค้นหาในบริเวณใกล้เคียง (แนวนอนเท่านั้น)
    if not objects and prev_position is not None:
        px, py = prev_position
        # เพิ่ม search radius เพื่อรองรับการเคลื่อนที่ครั้งใหญ่
        search_radius_x = 200  # เพิ่มจาก 150 เป็น 200 px (แนวนอนกว้างขึ้น)
        search_radius_y = 50   # เพิ่มจาก 30 เป็น 50 px (แนวตั้งกว้างขึ้น)
        
        x1 = max(0, px - search_radius_x)
        y1 = max(0, py - search_radius_y)
        x2 = min(width, px + search_radius_x)
        y2 = min(height, py + search_radius_y)
        
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # ใช้เกณฑ์ผ่อนคลายสำหรับ fallback search (สีแดง)
            # ช่วงที่ 1: [0-20]
            lower_red1_a = np.array([0, 30, 20])
            upper_red1_a = np.array([20, 255, 255])
            mask1_a = cv2.inRange(hsv_roi, lower_red1_a, upper_red1_a)
            
            # ช่วงที่ 2: [160-180]
            lower_red1_b = np.array([160, 30, 20])
            upper_red1_b = np.array([180, 255, 255])
            mask1_b = cv2.inRange(hsv_roi, lower_red1_b, upper_red1_b)
            
            mask1 = cv2.bitwise_or(mask1_a, mask1_b)
            roi_mask = mask1
            
            contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                
                if area > 100:
                    # ใช้ moments เพื่อคำนวณ centroid ที่แท้จริง
                    # moments ให้พิกัดที่สัมพันธ์กับ contour ที่อยู่ใน ROI
                    M = cv2.moments(largest_contour)
                    if M["m00"] > 0:
                        # คำนวณ centroid ในพิกัดของ ROI (contour ใน ROI มีพิกัดเริ่มจาก (0,0))
                        cx_roi = M["m10"] / M["m00"]
                        cy_roi = M["m01"] / M["m00"]
                        # แปลงเป็นพิกัดของภาพเต็ม โดยบวก offset ของ ROI
                        center_x = int(x1 + cx_roi)
                        center_y = int(y1 + cy_roi)
                    else:
                        # Fallback to bounding box center if moments calculation fails
                        x, y, w, h = cv2.boundingRect(largest_contour)
                        center_x = x1 + x + w // 2
                        center_y = y1 + y + h // 2
                    
                    # ตรวจสอบว่า Y ใกล้เคียงกับตำแหน่งก่อนหน้า (เพิ่ม tolerance)
                    y_diff = abs(center_y - py)
                    if y_diff < 60:  # เพิ่มจาก 40 เป็น 60 px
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
            # เพิ่มความยืดหยุ่นเพื่อรองรับการเคลื่อนที่ครั้งใหญ่ไปทางซ้าย (เช่น Round 3)
            max_speed = 70
            max_speed_large_movement = 150  # สำหรับการเคลื่อนที่ครั้งใหญ่ไปทางซ้าย
            valid_objects = []
            for obj in objects:
                ox, oy = obj['center']
                distance = np.sqrt((ox - px)**2 + (oy - py)**2)
                dx = ox - px  # การเปลี่ยนแปลงใน X (บวก = ขวา, ลบ = ซ้าย)
                
                # อนุโลมกรณีหยุดนิ่ง: หากระยะเคลื่อนที่รวมเล็กมาก ให้ผ่านแม้ dx ไม่เป็นลบ
                # ปกติยังคงต้องไปทางซ้าย แต่ถ้า |dx| <= 6 หรือ distance <= 8 ถือว่าเป็นเฟรมหยุด/ช้า
                # เพิ่มเงื่อนไข: ถ้าเคลื่อนที่ไปทางซ้าย (dx < 0) และระยะทางไม่เกิน max_speed_large_movement
                # ให้ยอมรับเพื่อรองรับกรณี Round 3 ที่วัตถุเคลื่อนที่จากด้านขวาไปซ้าย
                if (distance <= max_speed and (dx < -3 or abs(dx) <= 6 or distance <= 8)) or \
                   (distance <= max_speed_large_movement and dx < 0 and abs(dx) > 50):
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
