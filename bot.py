import os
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

client = genai.Client(api_key=GEMINI_API_KEY)

def get_dynamic_universe() -> list[str]:
    """[영구기관 엔진] 위키피디아에서 S&P 500 + 나스닥 100 전체 티커 자동 수집"""
    tickers = set()
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        # S&P 500 구성종목 수집
        res_sp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=10)
        sp_df = pd.read_html(res_sp.text)[0]
        tickers.update(sp_df["Symbol"].str.replace(".", "-", regex=False).tolist())

        # 나스닥 100 구성종목 수집
        res_ndx = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=10)
        for table in pd.read_html(res_ndx.text):
            if "Ticker" in table.columns:
                tickers.update(table["Ticker"].str.replace(".", "-", regex=False).tolist())
                break
            elif "Symbol" in table.columns:
                tickers.update(table["Symbol"].str.replace(".", "-", regex=False).tolist())
                break
    except Exception as e:
        print(f"지수 티커 수집 일시 오류: {e}")

    # 수집 실패 시 최소 안전망
    if not tickers:
        return ["NVDA", "AVGO", "TSM", "AMD", "MRVL", "ARM", "MSFT", "META", "AMZN", "PLTR", "VST", "TSLA"]
    return sorted(list(tickers))

def filter_hot_stocks(universe: list[str], top_n: int = 15) -> list[str]:
    """[1번 봇] 500여 개 종목을 5초 만에 일괄 스캔해 최근 수급 폭발(RVOL) 상위 종목만 추출"""
    try:
        data = yf.download(universe, period="25d", interval="1d", group_by="ticker", progress=False, threads=True)
        hot_list = []
        for ticker in universe:
            try:
                df = data[ticker].dropna()
                if len(df) < 21:
                    continue
                avg_vol_20 = df["Volume"].iloc[-21:-1].mean()
                if avg_vol_20 <= 0:
                    continue
                # 최근 3일 내 최대 상대거래량(RVOL) 계산
                recent_max_rvol = (df["Volume"].iloc[-4:] / avg_vol_20).max()
                if recent_max_rvol >= 1.4:
                    hot_list.append((ticker, recent_max_rvol))
            except Exception:
                continue

        hot_list.sort(key=lambda x: x[1], reverse=True)
        selected = [t[0] for t in hot_list[:top_n]]
        print(f"[1차 수급 필터 완료] 전체 {len(universe)}종목 중 RVOL 상위 {len(selected)}개 추출: {selected}")
        return selected
    except Exception as e:
        print(f"일괄 다운로드 오류: {e}")
        return universe[:15]

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}
    try:
        res = requests.post(url, json=payload, timeout=10)
        if res.status_code != 200:
            print(f"텔레그램 전송 실패 응답: {res.text}")
    except Exception as e:
        print(f"텔레그램 전송 오류: {e}")

def check_technical_setup(ticker: str) -> dict | None:
    """[2번 봇] 추려진 수급 주도주의 정배열 + 10 EMA 눌림목 + 1시간봉 반등 정밀 검증"""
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
        recent_max_rvol = (df_daily["Volume"].iloc[-4:] / avg_vol_20).max()

        # [조건 1] 상승 정배열 (현재가 > 20SMA > 50SMA)
        if not (latest["Close"] > latest["SMA20"] > latest["SMA50"]):
            return None

        # [조건 2] 현재가가 10 EMA 부근(-0.8% ~ +1.5%) 눌림목 구간 진입
        ema10 = latest["EMA10"]
        distance_pct = ((latest["Close"] - ema10) / ema10) * 100

        if -0.8 <= distance_pct <= 1.5:
            df_1h = stock.history(period="5d", interval="1h")
            last_1h = df_1h.iloc[-1]
            # 1시간봉 기준 지지 반등 양봉 확인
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
    except Exception:
        return None

def check_event_risk_with_llm(ticker: str) -> tuple[bool, str]:
    """[3번 봇] 전 섹터 범용 갭하락·변동성 리스크 정밀 검증"""
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prompt = f"""
    당신은 미국 주식 단기 스윙 트레이딩(-3.0% 손절 기준) 전문 리스크 매니저입니다.
    오늘 날짜({today_str}) 기준으로 향후 5거래일 이내에 '{ticker}' 종목에 비대칭 갭하락이나 극단적 변동성을 유발할 공식 이벤트가 있는지 실시간 구글 검색으로 검증하세요.

    [검증 대상 5대 리스크 카테고리]
    1. 실적 및 가이던스: 분기 실적 발표(Earnings), 인베스터 데이(Investor Day), 주요 매출/수주 가이던스 발표 일정
    2. 자본 및 지배구조: 유상증자·주식 공모(Secondary Offering), 전환사채 발행 등 지분 희석 공시, M&A·합병 승인 표결, 주요 경영진(CEO·CFO) 사임 및 회계 부정 조사
    3. 규제·법적·임상 리스크: 미 의회 청문회, 규제 당국(DOJ·FTC·SEC) 반독점·불공정 조사, 수출 규제, 대형 집단소송 판결, 바이오·헬스케어 섹터의 경우 FDA 승인 결정(PDUFA) 및 핵심 임상 데이터 발표
    4. 수급·배당 이벤트: 대규모 배당락일(Ex-dividend date, 배당수익률 1% 이상으로 시초가 갭하락이 발생하는 경우), 주요 지수 편출입 리밸런싱
    5. 거시경제 지표: FOMC 금리 결정, CPI(소비자물가지수), PCE, 비농업고용(NFP) 등 시장 전체에 ±2% 이상 갭을 유발하는 대형 매크로 발표

    [판정 및 출력 규칙]
    - 단순 애널리스트 투자의견 변경이나 일반 시황 뉴스는 무시하고, 위 5가지 공식 일정·중대 악재 중 하나라도 5거래일 이내에 해당할 때만 탈락시키세요.
    - 탈락 시: 첫 줄에 반드시 'REJECT'만 적고, 둘째 줄에 구체적인 날짜와 사유를 한 줄로 요약하세요.
    - 통과 시: 첫 줄에 반드시 'PASS'만 적고, 둘째 줄에 '이벤트 클린 (향후 5거래일 내 중대 일정 없음)'이라고 적으세요.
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
    print(f"[{now_str}] 무인 영구기관 스캐너 가동 시작")

    universe = get_dynamic_universe()
    hot_candidates = filter_hot_stocks(universe, top_n=15)

    # 수동 실행(workflow_dispatch)일 경우 텔레그램으로 생존 신고 발송
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        send_telegram(
            f"✅ *[영구기관 봇 정상 가동]*\n"
            f"• 전체 스캔 모수: `{len(universe)}종목` (S&P500 + 나스닥100)\n"
            f"• 오늘 수급 상위 추출: `{', '.join(hot_candidates[:8])}...`"
        )

    found_count = 0
    for ticker in hot_candidates:
        setup = check_technical_setup(ticker)
        if setup:
            found_count += 1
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

    print(f"스캔 종료 (타점 포착 종목 수: {found_count}개)")

if __name__ == "__main__":
    main()
