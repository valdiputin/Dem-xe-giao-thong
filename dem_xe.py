import time
import numpy as np

class VehicleCounter:
    def __init__(self, diem_a, diem_b, fps):
        # Định nghĩa vạch kẻ đường bằng 2 điểm (A và B)
        self.diem_a = diem_a
        self.diem_b = diem_b
        self.fps = fps
        
        self.danh_sach_id_da_dem = set()
        
        # Chỉ giữ lại thống kê 1 chiều (Đi thẳng/Đi lên)
        self.thong_ke = {
            "bus_up": 0, "car_up": 0, "motorcycle_up": 0
        }
        
        # Sổ lưu vận tốc TỨC THỜI lúc xe chạm vạch (KM/H)
        self.toc_do_da_luu = {}
        self.du_lieu_bao_cao = []

    def _vi_tri_so_voi_vach(self, diem):
        """
        Dùng tích có hướng (Cross Product) để xác định điểm đang nằm ở phía nào của đường thẳng AB.
        - Trả về số dương: Điểm nằm ở một phía.
        - Trả về số âm: Điểm nằm ở phía đối diện.
        """
        x, y = diem
        x1, y1 = self.diem_a
        x2, y2 = self.diem_b
        return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)

    def kiem_tra_cat_vach_va_tinh_toc_do(self, id_xe, ten_xe, lich_su_di_chuyen):
        # Nếu đã đếm xe này rồi, không xử lý lại nữa, trả về vận tốc cũ
        if id_xe in self.danh_sach_id_da_dem:
            return self.toc_do_da_luu.get(id_xe, 0)

        # Cần ít nhất 5 frame stabilized để xét đà di chuyển chính xác
        if len(lich_su_di_chuyen) >= 5:
            p_qua_khu = lich_su_di_chuyen[-5]
            p_hien_tai = lich_su_di_chuyen[-1]

            vi_tri_qua_khu = self._vi_tri_so_voi_vach(p_qua_khu)
            vi_tri_hien_tai = self._vi_tri_so_voi_vach(p_hien_tai)

            # Nếu 2 vị trí nhân với nhau trái dấu -> XE VỪA CẮT QUA VẠCH!
            if vi_tri_qua_khu * vi_tri_hien_tai < 0:
                
                # CHỐNG LỖI ĐẾM SAI: Phải chắc chắn xe đang đi từ DƯỚI lên TRÊN (Tọa độ Y giảm)
                if p_hien_tai[1] < p_qua_khu[1]:
                    
                    self.danh_sach_id_da_dem.add(id_xe)
                    
                    # --- CHỈ TÍNH TOÁN VẬN TỐC TỨC THỜI 1 LẦN DUY NHẤT LÚC QUA VẠCH ---
                    khoang_cach_pixel = np.sqrt((p_hien_tai[0] - p_qua_khu[0])**2 + (p_hien_tai[1] - p_qua_khu[1])**2)
                    # Quãng đường mét = pixel * 0.05. Thời gian giay = 5 frames / fps
                    thoi_gian_giay = 5 / self.fps
                    
                    # Vận tốc (km/h) = (Quãng đường / Thời gian) * 3.6
                    toc_do_kmh = round((khoang_cach_pixel * 0.05 / thoi_gian_giay) * 3.6, 1)
                    
                    self.toc_do_da_luu[id_xe] = toc_do_kmh

                    # Cập nhật số liệu thống kê
                    if f"{ten_xe}_up" in self.thong_ke:
                        self.thong_ke[f"{ten_xe}_up"] += 1
                        
                    # Đưa vào file báo cáo
                    self.du_lieu_bao_cao.append([time.strftime("%H:%M:%S"), ten_xe, "DI THANG", toc_do_kmh])
                    
                    return toc_do_kmh

        return 0 # Chưa qua vạch, vận tốc = 0

    def la_xe_on_dinh(self, lich_su_di_chuyen):
        """Kiểm tra xe đã tồn tại đủ lâu (ví dụ 3 frames) để ổn định hình ảnh, 
        giúp chống nhiễu không vẽ box bậy bạ lên xe vừa vào camera."""
        return len(lich_su_di_chuyen) >= 3

    def kiem_tra_dang_den_gan_vach(self, diem):
        """Hàm kiểm tra xem điểm hiện tại đang nằm ở phía 'Gần Camera' (Dưới vạch chéo)
        hay phía 'Xa Camera' (Đã qua vạch)."""
        # Với toán học cross product ở góc chéo video của bạn, 
        # Số âm thường là phía gần camera.
        return self._vi_tri_so_voi_vach(diem) < 0

    def la_xe_da_dem(self, id_xe):
        return id_xe in self.danh_sach_id_da_dem