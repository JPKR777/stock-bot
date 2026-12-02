import io
import os
import time
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timezone
from google import genai
from google.genai import types

# ==========================================
# 1. 환경변수(GitHub Secrets) 및 리스크·필터 설정
# ==========================================
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

RISK_PER_TRADE_PCT = 1.5        # 1회 매매당 총 시드 대비 최대 손실 허용치 (%)
MAX_POSITION_PCT = 30.0         # 단일 종목 최대 투입 비중 상한 (%)
MIN_ATR_PCT = 3.5               # 최소 일일 변동성 (ATR%) — 3.5% 미만 저변동성 배제
MIN_AVG_DOLLAR_VOL = 50_000_000 # 최소 일평균 거래대금 (5,000만 달러 이상)

client = genai.Client(api_key=GEMINI_API_KEY)

def check_market_regime() -> tuple[str, str]:
    """[0번 봇] 1순위: 강세·바닥전환(20일선+VIX진정) / 2순위: 하락장 방어(50일선 동반 이탈) / 3순위: 횡보장"""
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

        # 1순위: 상승장 및 대바닥 강세 전환 초입 (50일선 아래라도 20일선 돌파 + 공포 진정 시 즉시 가동)
        if (spy_c > spy_20 or qqq_c > qqq_20) and not vix_expanding:
            return "TREND", f"상승·전환장 ({info})"

        # 2순위: 계단식 하락장·공포장 차단 (20일선 못 넘고 50일선 동반 이탈)
        if spy_c < spy_50 and qqq_c < qqq_50:
            return "CASH", f"하락장 방어 ({info})"

        # 3순위: 횡보·혼조장 (과매도 평균 회귀 모드)
        return "RANGE", f"횡보·혼조장 ({info})"
    except Exception as e:
        print(f"시장 레짐 확인 오류: {e}")
        return "TREND", "레짐 확인 불가 (기본 추세 모드)"

def fetch_wiki_tickers(url: str, col_candidates: tuple[str, ...]) -> list[str]:
    headers = {"User-Agent": "Mozilla/5.0"}
    res = requests.get(url, headers=headers, timeout=15)
    res.raise_for_status()
    tables = pd.read_html(io.StringIO(res.text))
    for tbl in tables:
        for col in col_candidates:
            if col in tbl.columns:
                raw = tbl[col].astype(str).str.strip().str.replace(".", "-", regex=False)
                tickers = [t for t in raw.dropna().unique().tolist() if 1 <= len(t) <= 6 and t.replace("-", "").isalpha()]
                if len(tickers) >= 50:
                    return tickers
    return []

def get_dynamic_universe() -> list[str]:
    """[영구기관 엔진] S&P 500 + 나스닥 100 + S&P 400(중형주) 자동 수집 (~900종목)"""
    combined = set()
    try:
        df_sp500 = pd.read_csv("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv")
        combined.update(df_sp500["Symbol"].str.replace(".", "-", regex=False).dropna().unique().tolist())
    except Exception as e:
        print(f"S&P 500 로드 오류: {e}")

    try:
        combined.update(fetch_wiki_tickers("https://en.wikipedia.org/wiki/Nasdaq-100", ("Ticker", "Symbol")))
    except Exception as e:
        print(f"나스닥 100 로드 오류: {e}")

    try:
        combined.update(fetch_wiki_tickers("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", ("Symbol", "Ticker")))
    except Exception as e:
        print(f"S&P 400 로드 오류: {e}")

    universe = sorted(combined)
    print(f"[유니버스 로드 완료] 총 {len(universe)}종목 (S&P 500 + 나스닥 100 + S&P 400)")
    return universe

def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """표준 Wilder's EMA 기반 RSI 계산"""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))

def filter_candidates(universe: list[str], mode: str, top_n: int = 25) -> list[str]:
    """[1번 봇] 250종목씩 분할 다운로드(차단 방지) + 유동성/변동성/M&A·과열 제외 + 모멘텀 정렬"""
    candidates = []
    chunk_size = 250

    for i in range(0, len(universe), chunk_size):
        chunk = universe[i:i + chunk_size]
        try:
            data = yf.download(chunk, period="35d", interval="1d", group_by="ticker", progress=False, threads=True)
        except Exception as e:
            print(f"청크 다운로드 오류 ({i}~{i+len(chunk)}): {e}")
            continue

        for ticker in chunk:
            try:
                df = data[ticker].dropna() if len(chunk) > 1 else data.dropna()
                if len(df) < 22:
                    continue

                # [공통 1] 유동성: 최근 20일 평균 거래대금 5,000만 달러 이상
                avg_dollar_vol = (df["Close"].iloc[-21:-1] * df["Volume"].iloc[-21:-1]).mean()
                if pd.isna(avg_dollar_vol) or avg_dollar_vol < MIN_AVG_DOLLAR_VOL:
                    continue

                # [공통 2] 변동성: 전일 마감 봉 기준 ATR14 >= 3.5% (장중 미완성 봉 왜곡 차단)
                df_comp = df.iloc[:-1]
                high_low = df_comp["High"] - df_comp["Low"]
                high_close = (df_comp["High"] - df_comp["Close"].shift()).abs()
                low_close = (df_comp["Low"] - df_comp["Close"].shift()).abs()
                tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
                atr14 = tr.rolling(14).mean().iloc[-1]
                close = df["Close"].iloc[-1]
                if pd.isna(atr14) or close <= 0 or (atr14 / close) * 100 < MIN_ATR_PCT:
                    continue

                # [공통 3] M&A 가격 고정주 제외 (최근 3일 평균 일중 변동폭 0.5% 미만 제외)
                avg_3d_range = ((df["High"].iloc[-3:] - df["Low"].iloc[-3:]) / df["Close"].iloc[-3:]).mean()
                if pd.isna(avg_3d_range) or avg_3d_range < 0.005:
                    continue

                sma20 = df["Close"].rolling(20).mean().iloc[-1]

                if mode == "TREND":
                    if close <= sma20:
                        continue
                    mom_20d = (close - df["Close"].iloc[-21]) / df["Close"].iloc[-21]
                    # 20일간 +50% 초과 폭등한 단기 클라이맥스 과열주 제외
                    if mom_20d > 0.50:
                        continue

                    avg_vol_20 = df["Volume"].iloc[-21:-1].mean()
                    if avg_vol_20 <= 0:
                        continue
                    recent = df.iloc[-4:]
                    has_bull_rvol = False
                    for _, row in recent.iterrows():
                        rvol = row["Volume"] / avg_vol_20
                        c_range = row["High"] - row["Low"]
                        if c_range <= 0 or row["Open"] <= 0:
                            continue
                        c_pos = (row["Close"] - row["Low"]) / c_range
                        body_gain = (row["Close"] - row["Open"]) / row["Open"]
                        if rvol >= 1.4 and body_gain >= 0.015 and c_pos >= 0.5:
                            has_bull_rvol = True
                            break
                    if has_bull_rvol:
                        candidates.append((ticker, mom_20d))

                elif mode == "RANGE":
                    rsi = calc_rsi(df["Close"], 14).iloc[-1]
                    std20 = df["Close"].rolling(20).std().iloc[-1]
                    bb_lower = sma20 - (2 * std20)
                    if not pd.isna(rsi) and rsi <= 38 and close <= bb_lower * 1.01:
                        candidates.append((ticker, rsi))
            except Exception:
                continue

        if i + chunk_size < len(universe):
            time.sleep(1.5)  # 야후 파이낸스 Rate Limit 방지

    candidates.sort(key=lambda x: x[1], reverse=(mode == "TREND"))
    selected = [t[0] for t in candidates[:top_n]]
    print(f"[1차 정예 필터 완료 - {mode}] 전체 {len(universe)}종목 중 상위 {len(selected)}개 추출: {selected}")
    return selected

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}
    try:
        res = requests.post(url, json=payload, timeout=10)
        if res.status_code != 200:
            print(f"텔레그램 전송 실패 응답: {res.text}")
    except Exception as e:
        print(f"텔레그램 전송 오류: {e}")

def check_technical_setup(ticker: str, mode: str, is_manual: bool = False) -> dict | None:
    """[2번 봇] 200일선 장기추세 + 갭상승 추격 금지 + 마감 1시간봉 반등 + ATR 사이징"""
    try:
        stock = yf.Ticker(ticker)
        df_daily = stock.history(period="1y", interval="1d")
        if len(df_daily) < 200:
            return None

        # 전일 마감 봉 기준 ATR14 계산 (장중 왜곡 방지)
        df_comp = df_daily.iloc[:-1]
        high_low = df_comp["High"] - df_comp["Low"]
        high_close = (df_comp["High"] - df_comp["Close"].shift()).abs()
        low_close = (df_comp["Low"] - df_comp["Close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        if pd.isna(atr) or atr <= 0:
            return None

        df_daily["SMA20"] = df_daily["Close"].rolling(20).mean()
        df_daily["SMA50"] = df_daily["Close"].rolling(50).mean()
        df_daily["SMA200"] = df_daily["Close"].rolling(200).mean()
        latest = df_daily.iloc[-1]
        prev_close = df_daily["Close"].iloc[-2]
        price = latest["Close"]

        # 공통 장기 추세 필터: 200일선 위 (데드캣 바운스 차단)
        if not (price > latest["SMA200"]):
            return None

        # 공통 방아쇠: 직전 마감된 1시간봉(-2)의 강한 양봉 반등 확인
        df_1h = stock.history(period="5d", interval="1h")
        if len(df_1h) < 3:
            return None
        closed_1h = df_1h.iloc[-2]

        # 자동 실행 시 1시간 주기 크론(지연 감안 85분 창) 이내의 신선한 마감봉만 통과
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

        # 손절(1.5 ATR) 및 시드 투입 비중 계산
        risk = 1.5 * atr
        stop_loss = price - risk
        stop_pct = ((stop_loss - price) / price) * 100
        abs_stop_pct = abs(stop_pct)
        pos_size_pct = min(RISK_PER_TRADE_PCT / abs_stop_pct, MAX_POSITION_PCT) if abs_stop_pct > 0 else MAX_POSITION_PCT

        if mode == "TREND":
            # 당일 시초가 +2.5% 이상 갭상승 추격 매수 차단
            gap_pct = (latest["Open"] - prev_close) / prev_close
            if gap_pct >= 0.025:
                return None

            df_daily["EMA10"] = df_daily["Close"].ewm(span=10, adjust=False).mean()
            latest = df_daily.iloc[-1]

            if not (price > latest["SMA20"] > latest["SMA50"]):
                return None

            ema10 = latest["EMA10"]
            dist_atr = (price - ema10) / atr
            if not (-0.5 <= dist_atr <= 0.8):
                return None

            avg_vol_20 = df_daily["Volume"].iloc[-21:-1].mean()
            recent_max_rvol = (df_daily["Volume"].iloc[-4:] / avg_vol_20).max()
            tp1 = price + (2.0 * risk)

            return {
                "mode": "TREND",
                "ticker": ticker,
                "price": round(price, 2),
                "ref_label": f"10 EMA `${round(ema10, 2)}` 대비 `{round(((price - ema10)/ema10)*100, 2)}%`",
                "metric_label": f"선행 양봉 매집 RVOL `{round(recent_max_rvol, 2)}배`",
                "atr_pct": round((atr / price) * 100, 2),
                "pos_size_pct": round(pos_size_pct, 1),
                "stop_loss": round(stop_loss, 2),
                "stop_pct": round(stop_pct, 2),
                "tp1": round(tp1, 2),
                "tp1_pct": round(((tp1 - price) / price) * 100, 2),
            }

        elif mode == "RANGE":
            rsi = calc_rsi(df_daily["Close"], 14).iloc[-1]
            sma20 = latest["SMA20"]
            reward_r = (sma20 - price) / risk
            if reward_r < 1.2:
                return None

            return {
                "mode": "RANGE",
                "ticker": ticker,
                "price": round(price, 2),
                "ref_label": f"200 SMA(`${round(latest['SMA200'], 2)}`) 위 장기 우상향 유지",
                "metric_label": f"과매도 RSI(14) `{round(rsi, 1)}` | 기대 손익비 `1 : {round(reward_r, 1)}`",
                "atr_pct": round((atr / price) * 100, 2),
                "pos_size_pct": round(pos_size_pct, 1),
                "stop_loss": round(stop_loss, 2),
                "stop_pct": round(stop_pct, 2),
                "tp1": round(sma20, 2),
                "tp1_pct": round(((sma20 - price) / price) * 100, 2),
            }
        return None
    except Exception:
        return None

def check_event_risk_with_llm(ticker: str) -> tuple[bool, str]:
    """[3번 봇] 향후 5거래일 예정 이벤트 + 최근 3거래일 기발생 대형 악재 동시 검증"""
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prompt = f"""
    당신은 미국 주식 단기 스윙 트레이딩 전문 리스크 매니저입니다.
    오늘 날짜({today_str}) 기준으로 '{ticker}' 종목에 대해 (A) 향후 5거래일 이내 예정된 이벤트와 (B) 최근 3거래일 이내 이미 터진 대형 악재를 실시간 구글 검색으로 검증하세요.

    [탈락(REJECT) 대상 4대 개별 종목 리스크]
    1. 실적 및 가이던스: 향후 5거래일 내 실적 발표(Earnings)·인베스터 데이 예정, OR 최근 3거래일 내 어닝 쇼크·가이던스 하향으로 급락한 경우
    2. 자본 및 지배구조: 유상증자·주식 공모(Secondary Offering)·전환사채 발행 등 지분 희석 공시, M&A 합병 표결, CEO·CFO 사임 및 회계 부정 조사
    3. 규제·법적·임상 리스크: DOJ·FTC·SEC 조사, 수출 규제, 대형 집단소송 패소, 바이오·헬스케어 FDA 승인(PDUFA) 및 임상 실패/발표
    4. 수급·배당 이벤트: 배당수익률 1% 이상의 대규모 배당락일, 주요 지수 편출입 리밸런싱

    [경고(PASS + 참고) 대상 거시경제 지표]
    - FOMC, CPI, PCE, 비농업고용(NFP) 등 대형 매크로 일정은 개별 종목 탈락 사유가 아니므로 PASS 처리하되, 5거래일 이내 일정이 있으면 둘째 줄에 '⚠️ 매크로 주의: [날짜 및 지표명]'을 함께 적어주세요.

    [출력 규칙]
    - 탈락 시: 첫 줄에 반드시 'REJECT'만 적고, 둘째 줄에 구체적인 날짜와 사유를 한 줄로 요약하세요.
    - 통과 시: 첫 줄에 반드시 'PASS'만 적고, 둘째 줄에 '이벤트 클린 (매크로 주의사항 있으면 함께 표기)'이라고 한 줄로 적으세요.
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
    print(f"[{now_str}] V6 영구기관 스캐너 가동 시작 (수동 실행: {is_manual})")

    mode, regime_msg = check_market_regime()
    print(f"[시장 국면] {mode} - {regime_msg}")

    if mode == "CASH":
        if is_manual:
            send_telegram(f"🛡️ *[하락장 방어 모드]*\n`{regime_msg}`\n신규 매수 스캔을 중단하고 현금을 보호합니다.")
        print("하락장 레짐으로 스캔 종료")
        return

    universe = get_dynamic_universe()
    if not universe:
        print("유니버스 로드 실패로 이번 턴 스킵")
        return

    candidates = filter_candidates(universe, mode=mode, top_n=25)

    if is_manual:
        mode_name = "상승·전환장 (10 EMA 눌림목)" if mode == "TREND" else "횡보·혼조장 (과매도 평균회귀)"
        send_telegram(
            f"✅ *[V6 영구기관 봇 정상 가동]*\n"
            f"• 현재 국면: `{regime_msg}`\n"
            f"• 가동 전략: *{mode_name}*\n"
            f"• 스캔 모수: `{len(universe)}종목` (S&P500 + NDX100 + S&P400)\n"
            f"• 1차 모멘텀 정예(ATR≥{MIN_ATR_PCT}%): `{', '.join(candidates[:8]) if candidates else '조건 충족 없음'}`"
        )

    found_count = 0
    for ticker in candidates:
        setup = check_technical_setup(ticker, mode=mode, is_manual=is_manual)
        if setup:
            found_count += 1
            print(f"[{ticker}] {mode} 타점 포착 -> 이벤트 리스크 검증 중...")
            is_clean, reason = check_event_risk_with_llm(ticker)
            time.sleep(2.5)  # Gemini 무료 티어 분당 요청 제한(RPM) 방어
            if is_clean:
                if mode == "TREND":
                    header = f"🚨 *[추세장 A+ 눌림목 승인]* `{ticker}`"
                    exit_guide = (
                        f"• *1차 익절 (50%, 2.0R):* `${setup['tp1']}` (`+{setup['tp1_pct']}%`) → 도달 시 손절가 본전 이동\n"
                        f"• *2차 익절 (잔여 50%):* 일봉 10 EMA 종가 이탈 시까지 트레일링 홀딩"
                    )
                else:
                    header = f"🔄 *[횡보장 과매도 평균회귀 승인]* `{ticker}`"
                    exit_guide = (
                        f"• *목표 익절가 (20 SMA 평균 회귀):* `${setup['tp1']}` (`+{setup['tp1_pct']}%`) 도달 시 전량 익절"
                    )

                msg = (
                    f"{header}\n\n"
                    f"• *현재가:* `${setup['price']}` ({setup['ref_label']})\n"
                    f"• *핵심 지표:* {setup['metric_label']} | 일일 변동성(ATR): `{setup['atr_pct']}%`\n"
                    f"• *이벤트 검증:* {reason}\n\n"
                    f"🎯 *ATR 포지션 사이징 & 대응 가이드*\n"
                    f"• *권장 투입 비중:* 총 시드의 **`{setup['pos_size_pct']}%`** (1회 리스크 {RISK_PER_TRADE_PCT}% 기준)\n"
                    f"• *손절 기준선 (1.5 ATR):* `${setup['stop_loss']}` (`{setup['stop_pct']}%`)\n"
                    f"{exit_guide}"
                )
                send_telegram(msg)
                print(f"[{ticker}] 텔레그램 알람 발송 완료")
            else:
                print(f"[{ticker}] 이벤트 리스크 탈락: {reason}")

    print(f"스캔 종료 (타점 포착 종목 수: {found_count}개)")

if __name__ == "__main__":
    main()
