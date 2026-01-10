import polars as pl
import matplotlib.pyplot as plt

# Cấu hình đường dẫn
DATA_PATH = './data/train.parquet' # Hoặc test.parquet

def analyze_sessions():
    print(f"Loading data from {DATA_PATH}...")
    # Dùng scan_parquet (Lazy mode) để tối ưu bộ nhớ
    q = pl.scan_parquet(DATA_PATH)
    
    # --- BƯỚC 1: TÍNH TOÁN CÁC CHỈ SỐ CỐT LÕI ---
    # Group theo session và tính các đặc trưng
    session_stats = q.group_by("session").agg([
        pl.count("aid").alias("event_count"),              # Tổng số hành động
        pl.col("ts").min().alias("start_ts"),              # Thời gian bắt đầu
        pl.col("ts").max().alias("end_ts"),                # Thời gian kết thúc
        pl.n_unique("aid").alias("unique_items"),          # Số mặt hàng khác nhau đã xem
    ]).with_columns([
        # Tính độ dài session (Duration) ra Giờ (Hours)
        # ts trong Otto là miliseconds. Chia 1000 ra giây, chia 3600 ra giờ
        ((pl.col("end_ts") - pl.col("start_ts")) / 1000 / 3600).alias("duration_hours"),
        
        # Tính duration ra Ngày để dễ hình dung
        ((pl.col("end_ts") - pl.col("start_ts")) / 1000 / 3600 / 24).alias("duration_days")
    ]).collect() # Thực thi lệnh (Action)
    
    print(f"Analyzed {session_stats.height} unique sessions.")
    
    # --- BƯỚC 2: THỐNG KÊ MÔ TẢ (DESCRIPTIVE STATISTICS) ---
    print("\n" + "="*40)
    print("1. THỐNG KÊ ĐỘ DÀI SESSION (DURATION)")
    print("="*40)
    # Lấy các phân vị (Quantiles) để xem phân phối
    desc_duration = session_stats.select(
        pl.col("duration_hours").min().alias("Min (h)"),
        pl.col("duration_hours").quantile(0.25).alias("25% (h)"),
        pl.col("duration_hours").quantile(0.50).alias("Median (h)"),
        pl.col("duration_hours").quantile(0.75).alias("75% (h)"),
        pl.col("duration_hours").quantile(0.90).alias("90% (h)"),
        pl.col("duration_hours").quantile(0.99).alias("99% (h)"),
        pl.col("duration_hours").max().alias("Max (h)"),
        pl.col("duration_days").max().alias("Max (Days)")
    )
    print(desc_duration)

    print("\n" + "="*40)
    print("2. THỐNG KÊ SỐ LƯỢNG SỰ KIỆN (EVENT COUNT)")
    print("="*40)
    desc_events = session_stats.select(
        pl.col("event_count").min().alias("Min Events"),
        pl.col("event_count").quantile(0.50).alias("Median Events"),
        pl.col("event_count").quantile(0.90).alias("90% Events"),
        pl.col("event_count").quantile(0.99).alias("99% Events"),
        pl.col("event_count").max().alias("Max Events"),
    )
    print(desc_events)
    
    # --- BƯỚC 3: KIỂM TRA GIẢ THUYẾT "NGẮT QUÃNG" (GAP ANALYSIS) ---
    # Đây là bước quan trọng nhất để biết 1 session có phải 1 lần login hay không.
    # Ta sẽ lấy 1 mẫu nhỏ để kiểm tra khoảng cách giữa các click.
    print("\n" + "="*40)
    print("3. PHÂN TÍCH KHOẢNG CÁCH GIỮA CÁC HÀNH ĐỘNG (INTER-EVENT TIME)")
    print("="*40)
    
    # Lấy mẫu 100,000 session để tính cho nhanh
    sample_events = q.head(1000000).collect().sort(["session", "ts"])
    
    # Tính khoảng cách thời gian giữa 2 hành động liên tiếp của cùng 1 session
    sample_events = sample_events.with_columns([
        (pl.col("ts").diff().over("session") / 1000 / 60).alias("time_gap_minutes")
    ])
    
    # Lọc bỏ giá trị null (hành động đầu tiên) và tính thống kê gap
    gap_stats = sample_events.filter(pl.col("time_gap_minutes").is_not_null())
    
    # Đếm số lượng gap lớn hơn 30 phút (Tiêu chuẩn ngắt session thông thường)
    big_gaps = gap_stats.filter(pl.col("time_gap_minutes") > 30).height
    total_gaps = gap_stats.height
    
    print(f"Trong mẫu kiểm tra:")
    print(f"- Tổng số khoảng nghỉ (gaps): {total_gaps}")
    print(f"- Số khoảng nghỉ > 30 phút: {big_gaps} ({big_gaps/total_gaps*100:.2f}%)")
    print(f"- Max gap tìm thấy: {gap_stats['time_gap_minutes'].max() / 60 :.2f} giờ")

    # --- BƯỚC 4: VẼ BIỂU ĐỒ (OPTIONAL) ---
    # Nếu bạn chạy trên môi trường có hỗ trợ hiển thị ảnh
    try:
        # Histogram độ dài session (Log scale vì dữ liệu thường bị lệch)
        durations = session_stats["duration_hours"].to_numpy()
        plt.figure(figsize=(10, 5))
        plt.hist(durations, bins=50, log=True, color='skyblue', edgecolor='black')
        plt.title("Phân phối độ dài Session (Log Scale)")
        plt.xlabel("Giờ (Hours)")
        plt.ylabel("Số lượng Session (Log)")
        plt.show()
        print("\nĐã vẽ biểu đồ phân phối.")
    except Exception as e:
        print("\nKhông thể vẽ biểu đồ (có thể do thiếu thư viện hoặc môi trường không hỗ trợ).")

if __name__ == "__main__":
    analyze_sessions()