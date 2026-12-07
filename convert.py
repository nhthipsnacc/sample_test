import pandas as pd
import os

INPUT_FILE = 'data_phuong_xa.xlsx' 
OUTPUT_FILE = 'data_phuong_xa.csv' 

def convert_excel_to_csv():
    if not os.path.exists(INPUT_FILE):
        print(f"Lỗi: Không tìm thấy file '{INPUT_FILE}'")
        print("Vui lòng đảm bảo file Excel nằm cùng thư mục với file code này.")
        return
    print(f"Đang đọc file '{INPUT_FILE}'...")
    try:
        df = pd.read_excel(INPUT_FILE, header=0, engine='openpyxl')
        if len(df.columns) >= 2:
            # Lấy tên 2 cột đầu
            col_tinh = df.columns[0]
            col_xa = df.columns[1]
            print(f"--> Phát hiện cột Tỉnh: '{col_tinh}'")
            print(f"--> Phát hiện cột Xã: '{col_xa}'")
            df_clean = df[[col_tinh, col_xa]]
            df_clean = df_clean.dropna()
            df_clean[col_tinh] = df_clean[col_tinh].astype(str).str.strip()
            df_clean[col_xa] = df_clean[col_xa].astype(str).str.strip()
            df_clean.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
            
            print("-" * 30)
            print(f"✅ THÀNH CÔNG! Đã tạo file '{OUTPUT_FILE}'")
            print(f"📂 Tổng số dòng dữ liệu: {len(df_clean)}")
            print("-" * 30)
            print("👉 Bây giờ bạn hãy chạy lại 'app.py'.")
            print("⚠️ LƯU Ý: Trong app.py, hãy nhớ sửa lại 'header=0' trong hàm load_address_data() nhé!")
            
        else:
            print("Lỗi: File Excel cần có ít nhất 2 cột dữ liệu.")

    except Exception as e:
        print(f"❌ Có lỗi xảy ra: {e}")
        print("Gợi ý: Hãy thử cài lại thư viện bằng lệnh: pip install openpyxl pandas")

if __name__ == "__main__":
    convert_excel_to_csv()