import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import google.generativeai as genai
from dotenv import load_dotenv

# 1. LOAD KONFIGURASI
load_dotenv() 

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

genai.configure(api_key=GEMINI_KEY)

# Koneksi Database
# Sesuaikan driver: mysql+pymysql atau postgresql+psycopg2
DATABASE_URL = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(DATABASE_URL)

app = FastAPI(title="GardaWara AI Service")

# --- FUNGSI BANTUAN: AMBIL DATA DARI DB (SUDAH DIPERBAIKI) ---
def get_data_from_db():
    try:
        # Ambil kolom tanggal dan nilai uang
        query = "SELECT tanggal, total_bayar FROM transaksi ORDER BY tanggal ASC"
        df = pd.read_sql(query, engine)
        
        df['tanggal'] = pd.to_datetime(df['tanggal'])
        
        # --- PERBAIKAN DI SINI ---
        # Menggunakan Named Aggregation agar hitungannya tidak tertimpa
        df_weekly = df.set_index('tanggal').resample('W-MON').agg(
            Revenue=('total_bayar', 'sum'),        # Hitung Total Uang
            Transaction_Count=('total_bayar', 'count') # Hitung Jumlah Baris (Pasien)
        )
        
        return df_weekly.fillna(0)
    except Exception as e:
        print(f"Error Database: {e}")
        return None

# --- ENDPOINT 1: PREDIKSI (FR-28) ---
@app.get("/predict")
def predict_performance():
    df = get_data_from_db()
    
    if df is None or len(df) < 2:
        return {"status": "error", "message": "Data belum cukup"}

    try:
        # 1. PREDIKSI OMZET (KEUANGAN)
        model_rev = ExponentialSmoothing(
            df['Revenue'], trend='add', damped_trend=True
        ).fit()
        pred_rev = model_rev.forecast(4)
        
        # 2. PREDIKSI PASIEN (KUNJUNGAN) - JANGAN LUPA INI!
        # Kita gunakan metode yang sama (Exponential Smoothing) untuk jumlah orang
        model_tx = ExponentialSmoothing(
            df['Transaction_Count'], trend='add'
        ).fit()
        pred_tx = model_tx.forecast(4)
        
        # 3. GABUNGKAN HASIL
        results = []
        for date, rev, tx in zip(pred_rev.index, pred_rev, pred_tx):
            results.append({
                "date": date.strftime('%Y-%m-%d'),
                "revenue": round(rev),           # Prediksi Uang
                "patients": int(round(tx))       # Prediksi Orang
            })
            
        return {"status": "success", "data": results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- ENDPOINT 2: CHATBOT (FR-27) ---
class ChatInput(BaseModel):
    message: str
    user_name: str = "User"

@app.post("/chat")
def chat_with_tika(item: ChatInput):
    df = get_data_from_db()
    
    context_data = "Belum ada data."
    if df is not None:
        # Tika membaca data Omzet DAN Pasien terakhir
        context_data = df.tail(5).to_string()
    
    try:
        system_prompt = f"""
        Peran: Kamu adalah Tika Assistant, asisten manajer klinik gigi.
        
        DATA KINERJA TERKINI (5 MINGGU TERAKHIR):
        {context_data}
        
        Tugas: Jawab pertanyaan user berdasarkan data di atas.
        - Fokus pada kolom 'Revenue' untuk keuangan.
        - Fokus pada kolom 'Transaction_Count' untuk jumlah pasien.
        """
        
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content(f"{system_prompt}\nUser ({item.user_name}): {item.message}")
        
        return {"status": "success", "reply": response.text}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=10000)