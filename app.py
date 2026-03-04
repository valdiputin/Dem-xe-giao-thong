import streamlit as st
import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import os

from theo_vet import CentroidTracker
from dem_xe import VehicleCounter

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# =====================================================================
# KHỞI TẠO HỆ THỐNG
# =====================================================================
mo_hinh = YOLO("best.pt")
ten_cac_loai_xe = mo_hinh.names
bo_theo_doi = CentroidTracker(khoang_cach_toi_da=150)
lich_su_di_chuyen = defaultdict(list)

st.set_page_config(layout="wide")
st.title("🚦 HỆ THỐNG GIÁM SÁT GIAO THÔNG (VẠCH ĐẾM TÙY CHỈNH)")

file_tai_len = st.file_uploader("Tải video giao thông lên (.mp4)", type=["mp4"])

if file_tai_len is not None:
    with open("video_tam_thoi.mp4", "wb") as f:
        f.write(file_tai_len.read())

    video = cv2.VideoCapture("video_tam_thoi.mp4")
    fps = video.get(cv2.CAP_PROP_FPS)

    # ĐỊNH NGHĨA VẠCH KẺ ĐƯỜNG CHÉO (Tùy chỉnh để khớp với video)
    DIEM_A = (1, 380)   # Điểm bên trái 
    DIEM_B = (1000, 420)  # Điểm bên phải 
    
    # Sử dụng Class đã nâng cấp Toán Vector
    bo_dem_xe = VehicleCounter(diem_a=DIEM_A, diem_b=DIEM_B, fps=fps)
    lich_su_di_chuyen = defaultdict(list)
    lich_su_nhan_xe = defaultdict(list)
    cot_video, cot_thong_ke = st.columns([3, 1])
    khung_hien_thi_video = cot_video.empty()
    bang_thong_ke = cot_thong_ke.empty()

    while video.isOpened():
        thanh_cong, khung_hinh = video.read()
        if not thanh_cong: break

        # Vẽ vạch đếm xe
        cv2.line(khung_hinh, DIEM_A, DIEM_B, (255, 255, 255), 3)

        ket_qua = mo_hinh.predict(khung_hinh, conf=0.4, verbose=False)
        cac_hop_box_xe = []
        ban_do_nhan_xe = {} 
        ban_do_hop_xe = {} 

        if len(ket_qua[0].boxes) > 0:
            boxes = ket_qua[0].boxes.xyxy.cpu().numpy()
            classes = ket_qua[0].boxes.cls.cpu().numpy()

            for box, cls in zip(boxes, classes):
                x1, y1, x2, y2 = box.astype("int")
                if (x2 - x1) * (y2 - y1) < 500: continue 

                cac_hop_box_xe.append([x1, y1, x2, y2])
                tam_x, tam_y = int((x1 + x2) / 2.0), int((y1 + y2) / 2.0)
                
                ban_do_nhan_xe[(tam_x, tam_y)] = int(cls)
                ban_do_hop_xe[(tam_x, tam_y)] = (x1, y1, x2, y2)

        danh_sach_xe_da_gan_id = bo_theo_doi.cap_nhat(cac_hop_box_xe)

        for id_xe, toa_do_tam in danh_sach_xe_da_gan_id.items():
            tam_x, tam_y = int(toa_do_tam[0]), int(toa_do_tam[1])
            toa_do_tuple = (tam_x, tam_y)
            
            if toa_do_tuple in ban_do_nhan_xe:
                nhan_tam_thoi = ten_cac_loai_xe[ban_do_nhan_xe[toa_do_tuple]]
            else:
                continue 

            lich_su_nhan_xe[id_xe].append(nhan_tam_thoi)
            ten_xe = max(set(lich_su_nhan_xe[id_xe]), key=lich_su_nhan_xe[id_xe].count)

            lich_su_di_chuyen[id_xe].append((tam_x, tam_y))
            if len(lich_su_di_chuyen[id_xe]) > 30: 
                lich_su_di_chuyen[id_xe].pop(0)

            
            toc_do_kmh = bo_dem_xe.kiem_tra_cat_vach_va_tinh_toc_do(id_xe, ten_xe, lich_su_di_chuyen[id_xe])

            
            cv2.circle(khung_hinh, (tam_x, tam_y), 5, (0, 0, 255), -1)

            if not bo_dem_xe.la_xe_da_dem(id_xe):
                
                if toa_do_tuple in ban_do_hop_xe and bo_dem_xe.kiem_tra_dang_den_gan_vach(toa_do_tuple):
                    hx1, hy1, hx2, hy2 = ban_do_hop_xe[toa_do_tuple]
                    cv2.rectangle(khung_hinh, (hx1, hy1), (hx2, hy2), (0, 255, 0), 2)
                
                chuoi_hien_thi = f"{ten_xe}"
                mau_chu = (0, 255, 0)
                
            else:
                chuoi_hien_thi = f"{ten_xe} | ID:{id_xe} | {toc_do_kmh}km/h"
                mau_chu = (0, 165, 255)
                
            cv2.putText(khung_hinh, chuoi_hien_thi, (tam_x - 20, tam_y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mau_chu, 2)

        tk = bo_dem_xe.thong_ke
        tong_xe = sum(v for k, v in tk.items())
        
        # --- FIX LỖI "UNHASHABLE": CÁCH TÍNH MỚI SIÊU GỌN ---
        # Trích xuất thẳng tốc độ từ mảng dữ liệu báo cáo (chỉ lấy xe có chữ "car")
        van_toc_oto = [row[3] for row in bo_dem_xe.du_lieu_bao_cao if row[1] == "car"]
        
        # Nếu mảng có dữ liệu thì tính trung bình, không thì bằng 0
        toc_do_tb_car = round(np.mean(van_toc_oto), 1) if van_toc_oto else 0

        bang_thong_ke.markdown(f"""
        ### 📊 THỐNG KÊ GIAO THÔNG
        **⬆ TỔNG XE QUA VẠCH:** {tong_xe} chiếc  
        ---
        **🚌 Xe Buýt:** {tk.get('bus_up',0)} chiếc  
        **🚗 Ô tô:** {tk.get('car_up',0)} chiếc (Tốc độ TB: {toc_do_tb_car} km/h)  
        **🏍 Xe máy:** {tk.get('motorcycle_up',0)} chiếc  
        """)

        khung_hien_thi_video.image(khung_hinh, channels="BGR")
    video.release()
    bang_du_lieu = pd.DataFrame(bo_dem_xe.du_lieu_bao_cao, columns=["Thời gian", "Loại xe", "Hướng đi", "Vận tốc (km/h)"])
    bang_du_lieu.to_csv("bao_cao_giao_thong_hoan_thien.csv", index=False, encoding='utf-8-sig')
    st.success("✅ Đã xuất file: `bao_cao_giao_thong_hoan_thien.csv`")