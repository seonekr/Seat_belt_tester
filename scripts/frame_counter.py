import cv2
import os
import sys

class VideoFrameCounter:
    """คลาสสำหรับนับจำนวน frames ในไฟล์วิดีโอ"""
    
    def __init__(self):
        self.total_frames = 0
        self.fps = 0
        self.duration = 0
        
    def count_frames(self, video_path):
        """
        นับจำนวน frames จากไฟล์วิดีโอ
        
        Args:
            video_path (str): เส้นทางไปยังไฟล์วิดีโอ
            
        Returns:
            dict: ข้อมูลเกี่ยวกับวิดีโอ
        """
        # ตรวจสอบว่าไฟล์มีอยู่จริงหรือไม่
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"ไม่พบไฟล์วิดีโอ: {video_path}")
        
        # เปิดไฟล์วิดีโอ
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"ไม่สามารถเปิดไฟล์วิดีโอได้: {video_path}")
        
        try:
            # ดึงข้อมูลพื้นฐานของวิดีโอ
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = cap.get(cv2.CAP_PROP_FPS)
            
            # คำนวณระยะเวลาของวิดีโอ (วินาที)
            if self.fps > 0:
                self.duration = self.total_frames / self.fps
            else:
                self.duration = 0
            
            # ดึงข้อมูลเพิ่มเติม
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            return {
                'total_frames': self.total_frames,
                'fps': self.fps,
                'duration': self.duration,
                'width': width,
                'height': height,
                'file_path': video_path,
                'file_size_mb': os.path.getsize(video_path) / (1024 * 1024)
            }
            
        finally:
            cap.release()
    
    def count_frames_manually(self, video_path):
        """
        นับ frames โดยการวนลูปผ่านทุก frame (สำหรับกรณีที่วิธีแรกไม่ทำงาน)
        
        Args:
            video_path (str): เส้นทางไปยังไฟล์วิดีโอ
            
        Returns:
            int: จำนวน frames
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"ไม่สามารถเปิดไฟล์วิดีโอได้: {video_path}")
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_count += 1
                
                # แสดงความคืบหน้า
                if frame_count % 1000 == 0:
                    print(f"กำลังนับ frames... {frame_count}")
                    
        finally:
            cap.release()
        
        return frame_count
    
    def extract_frames_to_jpg(self, video_path, output_dir=None, quality=100):
        """
        แยกทุก frame ออกมาเป็นไฟล์ JPG
        
        Args:
            video_path (str): เส้นทางไปยังไฟล์วิดีโอ
            output_dir (str): โฟลเดอร์สำหรับเก็บไฟล์รูปภาพ (ถ้าไม่ระบุจะสร้างตามชื่อไฟล์วิดีโอ)
            quality (int): คุณภาพ JPG (0-100, ค่าเริ่มต้น 100)
            
        Returns:
            dict: ข้อมูลการแยก frames
        """
        # ตรวจสอบว่าไฟล์มีอยู่จริงหรือไม่
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"ไม่พบไฟล์วิดีโอ: {video_path}")
        
        # กำหนดโฟลเดอร์สำหรับเก็บไฟล์รูปภาพ
        if output_dir is None:
            output_dir = "frames"
        
        # สร้างโฟลเดอร์ถ้ายังไม่มี
        os.makedirs(output_dir, exist_ok=True)
        
        # ลบไฟล์ frames เก่าทั้งหมดในโฟลเดอร์
        print(f"🧹 ลบ frames เก่าในโฟลเดอร์: {output_dir}")
        for filename in os.listdir(output_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_path = os.path.join(output_dir, filename)
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(f"⚠️  ไม่สามารถลบไฟล์ {filename}: {e}")
        
        print("✅ ลบ frames เก่าเรียบร้อย")
        
        # เปิดไฟล์วิดีโอ
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"ไม่สามารถเปิดไฟล์วิดีโอได้: {video_path}")
        
        frame_count = 0
        saved_count = 0
        
        try:
            print(f"เริ่มแยก frames จาก: {video_path}")
            print(f"บันทึกลงในโฟลเดอร์: {output_dir}")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # สร้างชื่อไฟล์ JPG
                frame_filename = f"frame_{frame_count:06d}.jpg"
                frame_path = os.path.join(output_dir, frame_filename)
                
                # บันทึก frame เป็น JPG
                success = cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                
                if success:
                    saved_count += 1
                else:
                    print(f"ไม่สามารถบันทึก frame {frame_count} ได้")
                
                # แสดงความคืบหน้า
                if frame_count % 100 == 0:
                    print(f"กำลังประมวลผล frame {frame_count:,}...")
                    
        finally:
            cap.release()
        
        return {
            'total_frames_processed': frame_count,
            'frames_saved': saved_count,
            'output_directory': output_dir,
            'success_rate': (saved_count / frame_count * 100) if frame_count > 0 else 0
        }
    
    def display_video_info(self, video_info):
        """
        แสดงข้อมูลของวิดีโอ
        
        Args:
            video_info (dict): ข้อมูลวิดีโอ
        """
        print("=" * 50)
        print("ข้อมูลไฟล์วิดีโอ")
        print("=" * 50)
        print(f"ชื่อไฟล์: {os.path.basename(video_info['file_path'])}")
        print(f"เส้นทาง: {video_info['file_path']}")
        print(f"ขนาดไฟล์: {video_info['file_size_mb']:.2f} MB")
        print(f"ความละเอียด: {video_info['width']} x {video_info['height']}")
        print(f"จำนวน frames ทั้งหมด: {video_info['total_frames']:,}")
        print(f"อัตรา frame rate (FPS): {video_info['fps']:.2f}")
        print(f"ระยะเวลา: {video_info['duration']:.2f} วินาที")
        print(f"ระยะเวลา: {int(video_info['duration']//60)}:{int(video_info['duration']%60):02d} นาที")
        print("=" * 50)

def main():
    """ฟังก์ชันหลักสำหรับรันโปรแกรม"""
    
    # สร้าง object สำหรับนับ frames
    counter = VideoFrameCounter()
    
    # ตรวจสอบ arguments
    if len(sys.argv) < 2:
        print("การใช้งาน: python frame_counter.py <เส้นทางไฟล์วิดีโอ>")
        print("ตัวอย่าง: python frame_counter.py video.mp4")
        print("\nฟีเจอร์:")
        print("- แสดงข้อมูลวิดีโอ (จำนวน frames, FPS, ระยะเวลา)")
        print("- บันทึกข้อมูลเป็นไฟล์ .txt")
        print("- แยกทุก frame เป็นไฟล์ JPG")
        
        # ถ้าไม่มี arguments ให้ถามจากผู้ใช้
        video_path = input("\nกรุณาใส่เส้นทางไฟล์วิดีโอ: ").strip().strip('"')
    else:
        video_path = sys.argv[1].strip().strip('"')
    
    try:
        print(f"กำลังประมวลผลไฟล์: {video_path}")
        print("กรุณารอสักครู่...")
        
        # นับ frames
        video_info = counter.count_frames(video_path)
        
        # แสดงผลลัพธ์
        counter.display_video_info(video_info)
        
        # บันทึกผลลัพธ์เป็นไฟล์ .txt โดยอัตโนมัติ
        output_file = "video_info.txt"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("ข้อมูลไฟล์วิดีโอ\n")
            f.write("=" * 50 + "\n")
            f.write(f"ชื่อไฟล์: {os.path.basename(video_info['file_path'])}\n")
            f.write(f"เส้นทาง: {video_info['file_path']}\n")
            f.write(f"ขนาดไฟล์: {video_info['file_size_mb']:.2f} MB\n")
            f.write(f"ความละเอียด: {video_info['width']} x {video_info['height']}\n")
            f.write(f"จำนวน frames ทั้งหมด: {video_info['total_frames']:,}\n")
            f.write(f"อัตรา frame rate (FPS): {video_info['fps']:.2f}\n")
            f.write(f"ระยะเวลา: {video_info['duration']:.2f} วินาที\n")
            f.write(f"ระยะเวลา: {int(video_info['duration']//60)}:{int(video_info['duration']%60):02d} นาที\n")
            f.write("=" * 50 + "\n")
        
        print(f"บันทึกผลลัพธ์ลงไฟล์: {output_file}")
        
        # แยกทุก frame เป็น JPG โดยอัตโนมัติ (คุณภาพ 100)
        print(f"\nวิดีโอนี้มี {video_info['total_frames']:,} frames")
        print("กำลังเริ่มแยกทุก frame เป็นไฟล์ JPG (คุณภาพ 100)...")
        
        try:
            extract_result = counter.extract_frames_to_jpg(video_path, None, 100)
            
            print("\n" + "=" * 50)
            print("ผลการแยก frames")
            print("=" * 50)
            print(f"จำนวน frames ทั้งหมด: {extract_result['total_frames_processed']:,}")
            print(f"บันทึกสำเร็จ: {extract_result['frames_saved']:,}")
            print(f"อัตราความสำเร็จ: {extract_result['success_rate']:.1f}%")
            print(f"โฟลเดอร์ปลายทาง: {extract_result['output_directory']}")
            print("=" * 50)
            
        except Exception as e:
            print(f"เกิดข้อผิดพลาดในการแยก frames: {e}")
        
    except FileNotFoundError as e:
        print(f"ข้อผิดพลาด: {e}")
    except ValueError as e:
        print(f"ข้อผิดพลาด: {e}")
    except Exception as e:
        print(f"เกิดข้อผิดพลาดที่ไม่คาดคิด: {e}")
        
        # ลองใช้วิธีนับแบบ manual
        print("\nกำลังลองใช้วิธีนับ frames แบบอื่น...")
        try:
            manual_count = counter.count_frames_manually(video_path)
            print(f"จำนวน frames ที่นับได้ (วิธี manual): {manual_count:,}")
        except Exception as e2:
            print(f"ไม่สามารถนับ frames ได้: {e2}")

if __name__ == "__main__":
    main()
