import os
import re
import urllib.request
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timezone
from google import genai
from google.genai import types

# ==========================================
# 1. 환경변수(GitHub Secrets)에서 키 로드
# ==========================================
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

# Finviz 스크리너 자동 추출 실패 시 사용할 예비 주도주 리스트
FALLBACK_WATCHLIST = ["AVGO", "NVDA", "TSM", "MRVL", "ARM", "MSFT", "META", "AMZN"]
# ==========================================

client = genai.Client(api_key=GEMINI_API_KEY)

def get_finviz_candidates(limit: int = 10) -> list[str]:
    """[1번 봇] Finviz 스크리너에서 실시간 수급 주도주 티커 자동 수집"""
    # 조건: 평균거래량 2M 이상, RVOL 1.5 이상, 주가 $20 이상, 20·50일선 위, 주간 상승, 거래량 순 정렬
    url = (
        "https://finviz.com/screener.ashx?v=111"
        "&f=sh_avgvol_o2000,sh_price_o20,sh_relvol_o1.5,ta_perf_1wup,ta_sma20_pa,ta_sma50_pa"
        "&o=-volume"
    )
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="ignore")
        # Finviz 테이블 내 티커 링크 추출
        tickers = re.findall(r'quote\.ashx\?t=([A-Z]{1,5})&', html)
        unique_tickers = list(dict.fromkeys(tickers))
        if unique_tickers:
            print(f"[Finviz 자동 스캔 완료] 상위 후보군: {unique_tickers[:limit]}")
            return unique_tickers[:limit]
    except Exception as e:
        print(f"Finviz 스크래핑 일시 오류 (예비 리스트 사용): {e}")
    return FALLBACK_WATCHLIST

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        print(f"텔레그램 전송 오류: {e}")

def check_technical_setup(ticker: str) -> dict | None:
    """[2번 봇] 수급(RVOL) + 10 EMA 눌림목 및 1시간봉 지지 반등 검증"""
    try:
        stock = yf.Ticker(ticker)
        df_daily = stock.history(period="60d", interval="1d")
        if len(df_daily) < 50:
            return None

        df_daily["SMA20"] = df_daily["Close"].rolling(20).mean()
        df_daily["SMA50"] = df_daily["Close"].rolling(50).mean()
        df_daily["EMA10"] = df_daily["Close"].ewm(span=10, adjust=False).mean()

        latest = df_daily.iloc[-1]
        avg_vol_20 = df_daily["Volume"].iloc[-21:-1].mean()
        if avg_vol_20 <= 0:
            return None

        # [조건 1] 상승 정배열 (현재가 > 20SMA > 50SMA)
        if not (latest["Close"] > latest["SMA20"] > latest["SMA50"]):
            return None

        # [조건 2] 최근 3일 내 RVOL 1.4 이상 수급 유입 이력
        recent_max_rvol = (df_daily["Volume"].iloc[-4:-1] / avg_vol_20).max()
        if recent_max_rvol < 1.4:
            return None

        # [조건 3] 현재가가 10 EMA 부근(-0.8% ~ +1.5%) 눌림목 구간 진입
        ema10 = latest["EMA10"]
        distance_pct = ((latest["Close"] - ema10) / ema10) * 100

        if -0.8 <= distance_pct <= 1.5:
            df_1h = stock.history(period="5d", interval="1h")
            last_1h = df_1h.iloc[-1]
            if last_1h["Close"] >= last_1h["Open"]:
                return {
                    "ticker": ticker,
                    "price": round(latest["Close"], 2),
                    "ema10": round(ema10, 2),
                    "dist_pct": round(distance_pct, 2),
                    "max_rvol": round(recent_max_rvol, 2),
                    "stop_loss": round(latest["Close"] * 0.97, 2),
                    "tp1": round(latest["Close"] * 1.055, 2),
                    "tp2": round(latest["Close"] * 1.095, 2),
                }
        return None
    except Exception as e:
        print(f"[{ticker}] 데이터 조회 오류: {e}")
        return None

def check_event_risk_with_llm(ticker: str) -> tuple[bool, str]:
    """[3번 봇] 제미나이 API + 실시간 구글 검색으로 향후 5일 내 이벤트 리스크 검증"""
    prompt = f"""
    당신은 미국 주식 단기 스윙 트레이딩 리스크 매니저입니다.
    오늘 날짜 기준으로 향후 5거래일 이내에 '{ticker}' 종목에 영향을 줄 아래 리스크가 있는지 실시간 검색으로 확인하세요:
    1. 해당 기업의 실적 발표(Earnings) 일정
    2. 미 의회 청문회, 반독점·수출 규제 조사, 대형 소송 등 돌발 악재
    3. FOMC 금리 결정, CPI(소비자물가지수), 비농업고용(NFP) 등 대형 매크로 지표 발표

    판정 규칙:
    - 위 3가지 중 하나라도 5거래일 이내에 걸려 있다면 첫 줄에 반드시 'REJECT'라고 적고 둘째 줄에 이유를 한 줄로 요약하세요.
    - 5거래일 이내에 큰 일정이 없어 깨끗하다면 첫 줄에 반드시 'PASS'라고 적고 둘째 줄에 '이벤트 클린 (특이사항 없음)'이라고 적으세요.
    """
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                temperature=0.1,
            ),
        )
        text = response.text.strip()
        lines = text.split("\n")
        verdict = "PASS" in lines[0].upper()
        reason = lines[1].strip() if len(lines) > 1 else text
        return verdict, reason
    except Exception as e:
        return False, f"LLM 검증 오류: {e}"

def main():
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}] 자동 스크리닝 & 스캔 시작")
    watchlist = get_finviz_candidates(limit=10)

    for ticker in watchlist:
        setup = check_technical_setup(ticker)
        if setup:
            print(f"[{ticker}] 10 EMA 눌림목 포착 -> 이벤트 리스크 검증 중...")
            is_clean, reason = check_event_risk_with_llm(ticker)
            if is_clean:
                msg = (
                    f"🚨 *[A+ 눌림목 타점 승인]* `{ticker}`\n\n"
                    f"• *현재가:* `${setup['price']}` (10 EMA `${setup['ema10']}` 대비 `{setup['dist_pct']}%`)\n"
                    f"• *선행 수급(최대 RVOL):* `{setup['max_rvol']}배`\n"
                    f"• *이벤트 검증:* {reason}\n\n"
                    f"🎯 *토스증권 소수점 실행 가이드*\n"
                    f"• *1차 익절(50%):* `${setup['tp1']}` (+5.5%)\n"
                    f"• *2차 익절(50%):* `${setup['tp2']}` (+9.5%)\n"
                    f"• *손절 기준선:* `${setup['stop_loss']}` (-3.0%)"
                )
                send_telegram(msg)
                print(f"[{ticker}] 텔레그램 알람 발송 완료")
            else:
                print(f"[{ticker}] 이벤트 리스크 탈락: {reason}")
    print("스캔 종료")

if __name__ == "__main__":
    main()
