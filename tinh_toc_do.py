import numpy as np

class SpeedCalculator:
    def __init__(self, fps, he_so_met_tren_pixel=0.05):
        self.fps = fps
        self.he_so_met_tren_pixel = he_so_met_tren_pixel
        self.toc_do_hien_tai = {}

    def tinh_toc_do(self, id_xe, lich_su_di_chuyen):
        # Cần ít nhất 2 điểm để tính quãng đường Pytago
        if len(lich_su_di_chuyen) >= 2:
            x_truoc, y_truoc = lich_su_di_chuyen[-2]
            x_hien_tai, y_hien_tai = lich_su_di_chuyen[-1]

            khoang_cach_pixel = np.sqrt((x_hien_tai - x_truoc)**2 + (y_hien_tai - y_truoc)**2)
            toc_do_kmh = round(khoang_cach_pixel * self.he_so_met_tren_pixel * self.fps * 3.6, 1)
            
            self.toc_do_hien_tai[id_xe] = toc_do_kmh
            return toc_do_kmh
        
        return self.toc_do_hien_tai.get(id_xe, 0)