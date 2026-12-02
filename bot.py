import os
import time
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timezone
from google import genai
from google.genai import types

# ==========================================
# 1. 환경변수 및 초공격형 양방향 레버리지 설정
# ==========================================
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

RISK_PER_TRADE_PCT = 4.0        # 1회 매매당 총 시드 대비 최대 손실 (초소액 공격형)
MAX_POSITION_PCT = 50.0         # 단일 종목 최대 투입 비중 상한 (동시 최대 2종목 집중)
MAX_GAP_UP_PCT = 0.05           # 레버리지 당일 시초가 +5.0% 이상 갭상승 추격 금지

# 상승·바닥전환장(BULL): 지수·섹터 3배 롱 14종목 (단일종목 예탁금 규제 제외)
BULL_UNIVERSE = [
    "TQQQ",  # 나스닥 100 (3배)
    "SOXL",  # 반도체 (3배)
    "UPRO",  # S&P 500 (3배)
    "TECL",  # 테크놀로지 (3배)
    "TNA",   # 러셀 2000 중소형주 (3배)
    "FAS",   # 금융 (3배)
    "LABU",  # 바이오 (3배)
    "GDXU",  # 금광 (3배)
    "DFEN",  # 항공·방산 (3배)
    "NAIL",  # 주택건설 (3배)
    "DPST",  # 지역은행 (3배)
    "CURE",  # 헬스케어 (3배)
    "WEBL",  # 인터넷 (3배)
    "YINN",  # 중국 대형주 (3배)
]

# 하락장(BEAR): 지수·섹터 3배 인버스 7종목
BEAR_UNIVERSE = [
    "SQQQ",  # 나스닥 100 인버스 (3배)
    "SOXS",  # 반도체 인버스 (3배)
    "SPXU",  # S&P 500 인버스 (3배)
    "TZA",   # 러셀 2000 인버스 (3배)
    "TECS",  # 테크놀로지 인버스 (3배)
    "LABD",  # 바이오 인버스 (3배)
    "FAZ",   # 금융 인버스 (3배)
]

client = genai.Client(api_key=GEMINI_API_KEY)

def check_market_regime() -> tuple[str, str]:
    """[0번 봇] 1순위: 상승·바닥전환(BULL) / 2순위: 하락장(BEAR) / 3순위: 횡보·혼조장(CASH)"""
    try:
        spy = yf.Ticker("SPY").history(period="60d", interval="1d")
        qqq = yf.Ticker("QQQ").history(period="60d", interval="1d")
        vix_df = yf.Ticker("^VIX").history(period="30d", interval="1d")

        spy_c, spy_20, spy_50 = spy["Close"].iloc[-1], spy["Close"].rolling(20).mean().iloc[-1], spy["Close"].rolling(50).mean().iloc[-1]
        qqq_c, qqq_20, qqq_50 = qqq["Close"].iloc[-1], qqq["Close"].rolling(20).mean().iloc[-1], qqq["Close"].rolling(50).mean().iloc[-1]

        vix_c = round(vix_df["Close"].iloc[-1], 2)
        vix_20 = round(vix_df["Close"].rolling(20).mean().iloc[-1], 2)
        vix_expanding = vix_c > vix_20

        info = f"SPY({'20↑' if spy_c > spy_20 else '20↓'}) / QQQ({'20↑' if qqq_c > qqq_20 else '20↓'}) / VIX:{vix_c}({'확대' if vix_expanding else '진정'})"

        # 1순위: 상승장 및 대바닥 전환 초입 -> 3배 롱 가동
        if (spy_c > spy_20 or qqq_c > qqq_20) and not vix_expanding:
            return "BULL", f"상승·바닥전환장 ({info})"

        # 2순위: 본격 하락장 (50일선 동반 이탈) -> 3배 인버스 가동
        if spy_c < spy_50 and qqq_c < qqq_50:
            return "BEAR", f"하락 추세장 ({info})"

        # 3순위: 횡보·혼조장 -> 양방향 털림 및 음의 복리 방지를 위해 무조건 휴식
        return "CASH", f"횡보·혼조장 휴식 ({info})"
    except Exception as e:
        print(f"시장 레짐 확인 오류: {e}")
        return "CASH", "레짐 확인 불가 (안전 차단)"

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}
    try:
        res = requests.post(url, json=payload, timeout=10)
        if res.status_code != 200:
            print(f"텔레그램 전송 실패 응답: {res.text}")
    except Exception as e:
        print(f"텔레그램 전송 오류: {e}")

def check_leveraged_setup(ticker: str, mode: str, is_manual: bool = False) -> dict | None:
    """[1+2번 통합 봇] 20일선 우상향(바닥전환 포착) + 10 EMA 눌림목 + 1시간봉 반등 + ATR 사이징"""
    try:
        stock = yf.Ticker(ticker)
        df_daily = stock.history(period="90d", interval="1d")
        if len(df_daily) < 30:
            return None

        # 전일 마감 봉 기준 ATR14 계산 (장중 미완성 봉 왜곡 차단)
        df_comp = df_daily.iloc[:-1]
        high_low = df_comp["High"] - df_comp["Low"]
        high_close = (df_comp["High"] - df_comp["Close"].shift()).abs()
        low_close = (df_comp["Low"] - df_comp["Close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        if pd.isna(atr) or atr <= 0:
            return None

        df_daily["SMA20"] = df_daily["Close"].rolling(20).mean()
        df_daily["EMA10"] = df_daily["Close"].ewm(span=10, adjust=False).mean()

        latest = df_daily.iloc[-1]
        prev_close = df_daily["Close"].iloc[-2]
        price = latest["Close"]

        sma20_now = df_daily["SMA20"].iloc[-1]
        sma20_3d_ago = df_daily["SMA20"].iloc[-4]
        if pd.isna(sma20_now) or pd.isna(sma20_3d_ago):
            return None

        # 1. 바닥 전환 초입 포착: 현재가 > 20일선 AND 20일선 우상향 (3일 전 대비 상승)
        if not (price > sma20_now and sma20_now > sma20_3d_ago):
            return None

        # 2. 당일 시초가 +5.0% 이상 갭상승 추격 금지
        gap_pct = (latest["Open"] - prev_close) / prev_close
        if gap_pct >= MAX_GAP_UP_PCT:
            return None

        # 3. 10 EMA 눌림목 구간 (-0.5 ATR ~ +0.8 ATR)
        ema10 = latest["EMA10"]
        dist_atr = (price - ema10) / atr
        if not (-0.5 <= dist_atr <= 0.8):
            return None

        # 4. 최근 4거래일 내 수급 유입 양봉(RVOL >= 1.2배) 확인
        avg_vol_20 = df_daily["Volume"].iloc[-21:-1].mean()
        if avg_vol_20 <= 0:
            return None
        recent_max_rvol = (df_daily["Volume"].iloc[-4:] / avg_vol_20).max()
        if recent_max_rvol < 1.2:
            return None

        # 5. 마감된 1시간봉(-2) 강한 양봉 반등 방아쇠
        df_1h = stock.history(period="5d", interval="1h")
        if len(df_1h) < 3:
            return None
        closed_1h = df_1h.iloc[-2]

        if not is_manual:
            bar_start_utc = closed_1h.name.tz_convert("UTC")
            elapsed_min = (datetime.now(timezone.utc) - bar_start_utc).total_seconds() / 60.0
            if not (30.0 <= elapsed_min < 85.0):
                return None

        c_range = closed_1h["High"] - closed_1h["Low"]
        if c_range <= 0:
            return None
        c_pos = (closed_1h["Close"] - closed_1h["Low"]) / c_range
        if not (closed_1h["Close"] > closed_1h["Open"] and c_pos >= 0.6):
            return None

        # 6. 손절(1.5 ATR) 및 익절(롱 2.0R / 인버스 1.5R) + 포지션 사이징
        risk = 1.5 * atr
        stop_loss = price - risk
        stop_pct = ((stop_loss - price) / price) * 100
        abs_stop_pct = abs(stop_pct)
        pos_size_pct = min(RISK_PER_TRADE_PCT / abs_stop_pct, MAX_POSITION_PCT) if abs_stop_pct > 0 else MAX_POSITION_PCT

        tp1_r = 2.0 if mode == "BULL" else 1.5
        tp1 = price + (tp1_r * risk)
        mom_20d = ((price - df_daily["Close"].iloc[-21]) / df_daily["Close"].iloc[-21]) * 100

        return {
            "mode": mode,
            "ticker": ticker,
            "price": round(price, 2),
            "ema10": round(ema10, 2),
            "ema_diff_pct": round(((price - ema10) / ema10) * 100, 2),
            "mom_20d": round(mom_20d, 1),
            "rvol": round(recent_max_rvol, 2),
            "atr_pct": round((atr / price) * 100, 2),
            "pos_size_pct": round(pos_size_pct, 1),
            "stop_loss": round(stop_loss, 2),
            "stop_pct": round(stop_pct, 2),
            "tp1_r": tp1_r,
            "tp1": round(tp1, 2),
            "tp1_pct": round(((tp1 - price) / price) * 100, 2),
        }
    except Exception:
        return None

def check_leveraged_risk_with_llm(ticker: str, mode: str) -> tuple[bool, str]:
    """[3번 봇] 3배 레버리지 전용: 향후 2거래일 이내 초대형 매크로(FOMC·CPI·PCE·NFP) 및 섹터 대형 이벤트 차단"""
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    direction = "3배 롱(상승 베팅)" if mode == "BULL" else "3배 인버스(하락 베팅)"
    prompt = f"""
    당신은 미국 3배 레버리지 ETF 단기 스윙 전문 리스크 매니저입니다.
    오늘 날짜({today_str}) 기준으로 '{ticker}' ({direction}) 진입 시 치명적인 갭 손실을 유발할 대형 일정을 실시간 구글 검색으로 검증하세요.

    [탈락(REJECT) 대상]
    1. 향후 2거래일 이내에 미국 FOMC 금리 결정, CPI(소비자물가지수), PCE, 비농업고용(NFP) 발표가 예정된 경우.
    2. 해당 섹터 대표주(예: SOXL/SOXS -> 엔비디아·TSMC 실적, XBI/LABU/LABD -> 대형 바이오 이벤트, YINN -> 중국 양회·부양책 발표)의 초대형 이벤트가 향후 2거래일 내 예정된 경우.

    [출력 규칙]
    - 탈락 시: 첫 줄에 반드시 'REJECT'만 적고, 둘째 줄에 구체적인 날짜와 사유를 한 줄로 요약하세요.
    - 통과 시: 첫 줄에 반드시 'PASS'만 적고, 둘째 줄에 '레버리지 진입 클린 (2거래일 내 대형 매크로·섹터 이벤트 없음)'이라고 적으세요.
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
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        verdict = "PASS" in lines[0].upper()
        reason = lines[1] if len(lines) > 1 else text
        return verdict, reason
    except Exception as e:
        return False, f"LLM 검증 오류: {e}"

def main():
    now_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    is_manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    print(f"[{now_str}] 양방향 3배 레버리지 봇 가동 (수동 실행: {is_manual})")

    mode, regime_msg = check_market_regime()
    print(f"[시장 국면] {mode} - {regime_msg}")

    if mode == "CASH":
        if is_manual:
            send_telegram(f"🛡️ *[횡보·혼조장 휴식 모드]*\n`{regime_msg}`\n양방향 털림 및 음의 복리 방어를 위해 매매를 쉽니다.")
        return

    universe = BULL_UNIVERSE if mode == "BULL" else BEAR_UNIVERSE

    if is_manual:
        mode_desc = f"상승·바닥전환장 — 3배 롱 {len(BULL_UNIVERSE)}종목" if mode == "BULL" else f"하락장 — 3배 인버스 {len(BEAR_UNIVERSE)}종목"
        send_telegram(
            f"🔥 *[양방향 3배 레버리지 봇 정상 가동]*\n"
            f"• 현재 국면: `{regime_msg}`\n"
            f"• 가동 모드: *{mode_desc}*\n"
            f"• 리스크 세팅: 1회 `{RISK_PER_TRADE_PCT}%` / 최대 비중 `{MAX_POSITION_PCT}%`"
        )

    found_count = 0
    for ticker in universe:
        setup = check_leveraged_setup(ticker, mode=mode, is_manual=is_manual)
        if setup:
            found_count += 1
            print(f"[{ticker}] {mode} 타점 포착 -> 매크로·섹터 리스크 검증 중...")
            is_clean, reason = check_leveraged_risk_with_llm(ticker, mode=mode)
            time.sleep(2.5)
            if is_clean:
                if mode == "BULL":
                    header = f"🔥 *[상승·전환장 3배 롱 승인]* `{ticker}`"
                else:
                    header = f"📉 *[하락장 3배 인버스 승인]* `{ticker}`"

                msg = (
                    f"{header}\n\n"
                    f"• *현재가:* `${setup['price']}` (10 EMA `${setup['ema10']}` 대비 `{setup['ema_diff_pct']}%`)\n"
                    f"• *추세·수급:* 20일선 우상향 | 20일 수익률 `{setup['mom_20d']}%` | RVOL `{setup['rvol']}배` | ATR `{setup['atr_pct']}%`\n"
                    f"• *리스크 검증:* {reason}\n\n"
                    f"🎯 *초공격형 포지션 사이징 (1회 리스크 {RISK_PER_TRADE_PCT}%)*\n"
                    f"• *권장 투입 비중:* 총 시드의 **`{setup['pos_size_pct']}%`** (최대 2종목 동시 보유)\n"
                    f"• *손절 기준선 (1.5 ATR):* `${setup['stop_loss']}` (`{setup['stop_pct']}%`) → 진입 직후 자동매도 필수\n"
                    f"• *1차 익절 (50%, {setup['tp1_r']}R):* `${setup['tp1']}` (`+{setup['tp1_pct']}%`) → 도달 시 본전 손절 이동\n"
                    f"• *2차 익절 (잔여 50%):* 일봉 10 EMA 종가 이탈 시 전량 청산"
                )
                send_telegram(msg)
                print(f"[{ticker}] 텔레그램 알람 발송 완료")
            else:
                print(f"[{ticker}] 이벤트 리스크 탈락: {reason}")

    print(f"스캔 종료 (타점 포착 종목 수: {found_count}개)")

if __name__ == "__main__":
    main()
