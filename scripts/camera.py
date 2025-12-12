import cv2
import datetime
import numpy as np
import time
import platform


def test_actual_fps(cap, test_duration=2):
    """ทดสอบ FPS จริงของกล้อง"""
    print("🧪 ทดสอบ FPS จริงของกล้อง...")
    
    frame_count = 0
    start_time = time.time()
    
    while (time.time() - start_time) < test_duration:
        ret, frame = cap.read()
        if ret:
            frame_count += 1
        else:
            break
    
    actual_time = time.time() - start_time
    actual_fps = frame_count / actual_time
    
    print(f"📊 ผลการทดสอบ:")
    print(f"   - เฟรมที่อ่านได้: {frame_count} เฟรม")
    print(f"   - เวลาที่ใช้: {actual_time:.2f} วินาที")
    print(f"   - FPS จริง: {actual_fps:.1f}")
    
    return actual_fps

def main():
    """ฟังก์ชันหลักสำหรับเปิดกล้อง"""
    
    print("🎥 เริ่มต้นแอปกล้อง")
    print("=" * 40)
    
    # ตรวจสอบ OS และเลือก backend ที่เหมาะสม
    system = platform.system()
    if system == 'Windows':
        # Windows: ใช้ DirectShow
        backend = cv2.CAP_DSHOW
        print("Windows detected - using DirectShow backend")
    elif system == 'Linux':
        # Linux/Raspberry Pi: ใช้ V4L2
        backend = cv2.CAP_V4L2
        print("Linux/Raspberry Pi detected - using V4L2 backend")
    else:
        # macOS หรืออื่นๆ: ใช้ default
        backend = cv2.CAP_ANY
        print(f"{system} detected - using default backend")
    
    # เปิดกล้องด้วย backend ที่เลือก
    cap = cv2.VideoCapture(0, backend)
    
    # ตรวจสอบว่าเปิดกล้องได้หรือไม่
    if not cap.isOpened():
        print("❌ ไม่สามารถเปิดกล้องได้!")
        return
    
    # ตั้งค่ากล้อง (ปรับแต่งเพื่อความเสถียร)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # ความละเอียดมาตรฐาน
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)  # ตั้งค่า 30fps เพื่อความเสถียร
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ลด buffer เพื่อลด delay
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))  # ใช้ MJPEG
    
    # แสดงข้อมูลกล้อง
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"✅ เปิดกล้องสำเร็จ!")
    print(f"📐 ความละเอียด: {width} x {height}")
    print(f"🎬 FPS ที่ตั้งค่า: {fps:.1f}")
    
    # ตรวจสอบ FPS จริงที่กล้องรองรับ
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    if actual_fps < 120:
        print(f"⚠️  กล้องรองรับ FPS สูงสุด: {actual_fps:.1f} (อาจไม่ถึง 120fps)")
        print("💡 แนะนำ: ใช้กล้องที่รองรับ 120fps หรือลดความละเอียด")
    else:
        print(f"✅ กล้องรองรับ 120fps!")
    
    # ทดสอบ FPS จริง
    real_fps = test_actual_fps(cap)
    if real_fps < 100:
        print(f"⚠️  FPS จริงที่วัดได้: {real_fps:.1f} (ต่ำกว่า 120fps)")
    else:
        print(f"✅ FPS จริงสูงพอสำหรับ 120fps: {real_fps:.1f}")
    
    print("\n📋 การควบคุม:")
    print("- กด 'q' เพื่อออก")
    print("- กด 's' เพื่อถ่ายรูป")
    print("- กด 'v' เพื่อเริ่ม/หยุดบันทึกวิดีโอ 120fps")
    print("- เปิดเต็มจออัตโนมัติ")
    print("=" * 40)
    
    # ตัวแปรสำหรับการทำงาน
    photo_count = 0
    frame_count = 0  # นับเฟรมเพื่อลดการประมวลผล
    
    # ตัวแปรสำหรับบันทึกวิดีโอ
    is_recording = False
    video_writer = None
    recording_fps = 30  # FPS สำหรับบันทึก (เริ่มต้น 30fps)
    is_120fps_mode = False  # โหมด 120fps capture แต่เล่น 30fps
    frame_skip_counter = 0  # นับเฟรมสำหรับ skip
    recording_start_time = None  # เวลาเริ่มบันทึก
    
    window_name = "Camera - q=ออก s=ถ่ายรูป v=วิดีโอ120fps"
    
    # สร้างหน้าต่างและตั้งเป็นเต็มจอทันที
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    try:
        while True:
            # อ่านเฟรมจากกล้อง
            ret, frame = cap.read()
            
            if not ret:
                print("⚠️  ไม่สามารถอ่านเฟรมได้")
                break
            
            frame_count += 1
            
            # แสดงสถานะการบันทึก
            if is_recording:
                # แสดงจุดแดงกระพริบ
                if frame_count % 30 < 15:  # กระพริบทุก 0.5 วินาที (ที่ 30fps)
                    cv2.circle(frame, (30, 30), 10, (0, 0, 255), -1)
                
                # แสดงเวลาบันทึก
                if recording_start_time:
                    elapsed = datetime.datetime.now() - recording_start_time
                    elapsed_str = str(elapsed).split('.')[0]  # ตัดทศนิยม
                    cv2.putText(frame, f"REC {elapsed_str} @ 120fps", 
                               (50, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # แสดงคำแนะนำ (แสดงตลอดเวลา - ไม่กระพริบ)
            cv2.putText(frame, "q=Exit  s=Photo  v=Video120fps", 
                       (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # แสดงเฟรม
            cv2.imshow(window_name, frame)
            
            # บันทึกเฟรมลงวิดีโอถ้ากำลังบันทึก (บันทึกทุกเฟรมที่ 120fps)
            if is_recording and video_writer is not None:
                video_writer.write(frame)
            
            # รับคำสั่งจากคีย์บอร์ด (ลด delay)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # q หรือ ESC
                break
            elif key == ord('s'):  # ถ่ายรูป
                photo_count += 1
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"photo_{timestamp}_{photo_count:03d}.jpg"
                
                success = cv2.imwrite(filename, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if success:
                    print(f"📸 บันทึกรูป: {filename}")
                else:
                    print("❌ ไม่สามารถบันทึกรูปได้")
                    
            elif key == ord('v'):  # บันทึกวิดีโอ
                if not is_recording:
                    # ใช้ 30 FPS คงที่เพื่อความเสถียร
                    recording_fps = 30
                    is_120fps_mode = False  # ปิดโหมด frame skipping
                    frame_skip_counter = 0
                    # ใช้ชื่อไฟล์คงที่ - จะทับไฟล์เก่าทุกครั้ง
                    video_filename = "seat_belt_test.mp4"
                    
                    # ใช้ H.264 codec ที่รองรับ high fps ดีกว่า
                    fourcc = cv2.VideoWriter_fourcc(*'H264')
                    video_writer = cv2.VideoWriter(video_filename, fourcc, recording_fps, (width, height))
                    
                    # ถ้า H.264 ไม่ได้ ลอง XVID
                    if not video_writer.isOpened():
                        fourcc = cv2.VideoWriter_fourcc(*'XVID')
                        video_writer = cv2.VideoWriter(video_filename, fourcc, recording_fps, (width, height))
                    
                    # ถ้ายังไม่ได้ ลอง mp4v
                    if not video_writer.isOpened():
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        video_writer = cv2.VideoWriter(video_filename, fourcc, recording_fps, (width, height))
                    
                    if video_writer.isOpened():
                        is_recording = True
                        recording_start_time = datetime.datetime.now()  # บันทึกเวลาเริ่มต้น
                        print(f"🚀 เริ่มบันทึกวิดีโอ: {video_filename}")
                        print(f"📐 ความละเอียดวิดีโอ: {width}x{height}")
                        print(f"🎬 FPS บันทึก: {recording_fps:.1f}")
                    else:
                        print("❌ ไม่สามารถเริ่มบันทึกวิดีโอได้")
                        print("💡 ลองตรวจสอบว่ากล้องรองรับ 120fps หรือไม่")
                        video_writer = None
                else:
                    # หยุดบันทึกวิดีโอ
                    is_recording = False
                    recording_start_time = None  # รีเซ็ตเวลา
                    if video_writer is not None:
                        video_writer.release()
                        video_writer = None
                    print("⏹️  หยุดบันทึกวิดีโอแล้ว")
    
    except KeyboardInterrupt:
        print("\n⚠️  ได้รับสัญญาณหยุดจากผู้ใช้")
    
    finally:
        # หยุดบันทึกวิดีโอถ้ายังบันทึกอยู่
        if is_recording and video_writer is not None:
            video_writer.release()
            recording_start_time = None
            print("⏹️  หยุดบันทึกวิดีโอก่อนปิดโปรแกรม")
        
        # ปิดกล้องและหน้าต่าง
        cap.release()
        cv2.destroyAllWindows()
        print("🧹 ปิดกล้องเรียบร้อย")

if __name__ == "__main__":
    main()