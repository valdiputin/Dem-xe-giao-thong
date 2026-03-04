import numpy as np
from scipy.spatial import distance as dist
from collections import OrderedDict

class CentroidTracker:
    def __init__(self, khoang_cach_toi_da=50):
        self.id_ke_tiep = 0
        self.danh_sach_xe = OrderedDict()
        self.khoang_cach_toi_da = khoang_cach_toi_da

    def dang_ky_xe_moi(self, tam_xe):
        self.danh_sach_xe[self.id_ke_tiep] = tam_xe
        self.id_ke_tiep += 1

    def cap_nhat(self, cac_hop_box_hien_tai):
        if len(cac_hop_box_hien_tai) == 0:
            return self.danh_sach_xe

        tam_xe_hien_tai = np.zeros((len(cac_hop_box_hien_tai), 2), dtype="int")
        for i, (x1, y1, x2, y2) in enumerate(cac_hop_box_hien_tai):
            tam_x = int((x1 + x2) / 2.0)
            tam_y = int((y1 + y2) / 2.0)
            tam_xe_hien_tai[i] = (tam_x, tam_y)

        if len(self.danh_sach_xe) == 0:
            for i in range(0, len(tam_xe_hien_tai)):
                self.dang_ky_xe_moi(tam_xe_hien_tai[i])
        else:
            danh_sach_id_cu = list(self.danh_sach_xe.keys())
            tam_xe_cu = list(self.danh_sach_xe.values())

            ma_tran_khoang_cach = dist.cdist(np.array(tam_xe_cu), tam_xe_hien_tai)

            hang = ma_tran_khoang_cach.min(axis=1).argsort()
            cot = ma_tran_khoang_cach.argmin(axis=1)[hang]

            da_xu_ly_hang = set()
            da_xu_ly_cot = set()

            for h, c in zip(hang, cot):
                if h in da_xu_ly_hang or c in da_xu_ly_cot: 
                    continue
                if ma_tran_khoang_cach[h, c] > self.khoang_cach_toi_da: 
                    continue

                id_xe = danh_sach_id_cu[h]
                self.danh_sach_xe[id_xe] = tam_xe_hien_tai[c]
                da_xu_ly_hang.add(h)
                da_xu_ly_cot.add(c)

            chua_xu_ly_cot = set(range(0, ma_tran_khoang_cach.shape[1])).difference(da_xu_ly_cot)
            for c in chua_xu_ly_cot:
                self.dang_ky_xe_moi(tam_xe_hien_tai[c])

        return self.danh_sach_xe