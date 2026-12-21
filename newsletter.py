"""
뉴스레터 에이전트 — 부동산·주식·여행맛집 소식을 매일 아침 다섯 건으로 요약
LangGraph 그래프: collect → select → report → verify → publish
"""

import operator
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Annotated, TypedDict
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import feedparser
import requests
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field

# ── 시간대 ──────────────────────────────────────────────
KST = timezone(timedelta(hours=9))

# ── OpenAI 클라이언트 (필요할 때 초기화, OPENAI_API_KEY 환경 변수에서 읽는다) ──
_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client

# ═══════════════════════════════════════════════════════
#  소스 목록
# ═══════════════════════════════════════════════════════
RSS_SOURCES: dict[str, str] = {
    # 부동산
    "매일경제 부동산": "https://www.mk.co.kr/rss/30200030/",
    "서울경제 부동산": "https://www.sedaily.com/rss/realestate",
    "헤럴드경제 부동산": "https://biz.heraldcorp.com/rss/google/realestate",
    "연합뉴스 경제": "https://www.yna.co.kr/rss/economy.xml",
    # 주식·금융 (한국은행 발표 포함)
    "서울경제 증권": "https://www.sedaily.com/rss/market",
    "헤럴드경제 증권": "https://biz.heraldcorp.com/rss/google/stock",
    "서울경제 금융": "https://www.sedaily.com/rss/finance",
    "매일경제 증권": "https://www.mk.co.kr/rss/50200011/",
    "뉴시스 경제": "https://www.newsis.com/RSS/economy.xml",
    # 여행·맛집
    "헤럴드경제 소비자": "https://biz.heraldcorp.com/rss/google/consumer",
    "헤럴드경제 생활문화": "https://biz.heraldcorp.com/rss/google/culture",
    "뉴시스 생활문화": "https://www.newsis.com/RSS/living.xml",
    "연합뉴스 라이프": "https://www.yna.co.kr/rss/culture.xml",
    "동아일보 생활": "https://rss.donga.com/culture.xml",
}

API_SOURCES: dict[str, dict] = {}

# ═══════════════════════════════════════════════════════
#  기사 한 건의 모양 & State
# ═══════════════════════════════════════════════════════
class Article(TypedDict):
    title: str
    url: str
    source: str
    at: str        # ISO 8601
    summary: str   # RSS 요약 또는 API 초록


class NLState(TypedDict):
    hours: int                                           # 수집 기간(시간)
    collected: list[Article]                             # 수집한 기사
    picked: list[Article]                                # 고른 기사
    drafted: Annotated[list[dict], operator.add]          # 작성한 브리핑(합치기)
    verified: list[dict]                                 # 검수 통과 브리핑
    log: Annotated[list[str], operator.add]               # 실행 기록(합치기)


# ── 설정값 ──────────────────────────────────────────────
MIN_SUMMARY = 60     # 이보다 짧은 요약은 브리핑에 쓰지 않는다
BATCH_SIZE = 40      # 예선 한 묶음의 크기
PRELIM_KEEP = 8      # 예선에서 남기는 건수
FINAL_KEEP = 5       # 본선에서 남기는 건수


# ═══════════════════════════════════════════════════════
#  유틸
# ═══════════════════════════════════════════════════════
def now_kst() -> datetime:
    return datetime.now(KST)


_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; NewsletterBot/1.0)"}


def strip_utm(url: str) -> str:
    """URL에서 utm_ 꼬리표를 뗀다."""
    parsed = urlparse(url)
    qs = {k: v for k, v in parse_qs(parsed.query).items()
          if not k.startswith("utm_")}
    return urlunparse(parsed._replace(query=urlencode(qs, doseq=True)))


def intro_text(entry) -> str:
    """피드 항목에서 소개 글을 꺼낸다. content가 있으면 쓰고 없으면 summary."""
    if hasattr(entry, "content") and entry.content:
        text = entry.content[0].get("value", "")
        if text.strip():
            return re.sub(r"<[^>]+>", "", text).strip()[:1000]
    raw = getattr(entry, "summary", "") or ""
    return re.sub(r"<[^>]+>", "", raw).strip()[:1000]


# ═══════════════════════════════════════════════════════
#  ① 수집 노드
# ═══════════════════════════════════════════════════════
def collect(state: NLState) -> dict:
    hours = state["hours"]
    cutoff = now_kst() - timedelta(hours=hours)
    seen: set[str] = set()
    articles: list[Article] = []
    skipped: list[str] = []
    source_counts: dict[str, int] = {}

    # RSS
    for name, url in RSS_SOURCES.items():
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=15)
            feed = feedparser.parse(resp.content)
            if feed.bozo and not feed.entries:
                skipped.append(name)
                continue
            count = 0
            for e in feed.entries:
                pub = None
                if hasattr(e, "published_parsed") and e.published_parsed:
                    pub = datetime(*e.published_parsed[:6], tzinfo=timezone.utc)
                elif hasattr(e, "updated_parsed") and e.updated_parsed:
                    pub = datetime(*e.updated_parsed[:6], tzinfo=timezone.utc)
                if pub and pub < cutoff:
                    continue
                link = strip_utm(e.get("link", ""))
                if not link or link in seen:
                    continue
                seen.add(link)
                summary = intro_text(e)
                articles.append(Article(
                    title=e.get("title", "").strip(),
                    url=link,
                    source=name,
                    at=pub.isoformat() if pub else "",
                    summary=summary,
                ))
                count += 1
            source_counts[name] = count
        except Exception:
            skipped.append(name)

    # API: Hugging Face Daily Papers
    for name, cfg in API_SOURCES.items():
        try:
            resp = requests.get(cfg["url"], timeout=15)
            resp.raise_for_status()
            papers = resp.json()
            count = 0
            for p in papers:
                pub_str = p.get("publishedAt", "")
                if not pub_str:
                    continue
                pub = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                if pub < cutoff:
                    continue
                paper_id = p.get("paper", {}).get("id", "")
                link = f"https://huggingface.co/papers/{paper_id}"
                if link in seen:
                    continue
                upvotes = p.get("paper", {}).get("upvotes", 0)
                if upvotes < cfg["min_upvotes"]:
                    continue
                seen.add(link)
                articles.append(Article(
                    title=p.get("title", p.get("paper", {}).get("title", "")),
                    url=link,
                    source=name,
                    at=pub.isoformat(),
                    summary=p.get("paper", {}).get("summary", "")[:1000],
                ))
                count += 1
            source_counts[name] = count
        except Exception:
            skipped.append(name)

    parts = [f"{n}: {c}건" for n, c in source_counts.items() if c > 0]
    log_line = f"① 수집: {len(articles)}건 ({', '.join(parts)})"
    if skipped:
        log_line += f" / 응답 없음: {', '.join(skipped)}"
    return {"collected": articles, "log": [log_line]}


# ═══════════════════════════════════════════════════════
#  ② 선별 노드
# ═══════════════════════════════════════════════════════
class PickedArticle(BaseModel):
    index: int = Field(description="기사 번호 (0부터)")
    event: str = Field(description="이 기사가 다루는 사건을 짧게")
    reason: str = Field(description="고른 이유 한 문장")


class SelectionResult(BaseModel):
    picks: list[PickedArticle]


CRITERIA = (
    "당신은 부동산·주식·여행맛집 분야의 뉴스 편집자입니다. "
    "독자는 한국에 사는 30~40대 직장인으로, 매일 아침 5분 안에 일상과 자산에 유용한 소식을 원합니다.\n"
    "기준:\n"
    "1. 부동산: 집값, 전세, 청약 등 실생활에 직접 영향을 주는 소식을 우선합니다.\n"
    "2. 주식: 오늘 주목할 만한 종목, 시장 동향, 재테크 소식을 우선합니다.\n"
    "3. 여행·맛집: 새로운 여행지, 핫한 맛집, 가볼 만한 곳 소식을 우선합니다.\n"
    "4. 같은 사건을 다루는 기사는 하나만 고릅니다.\n"
    "5. 부동산·주식·여행맛집 세 분야가 골고루 들어가면 좋습니다."
)


def _compare_and_pick(articles: list[Article], n: int) -> list[int]:
    """기사 목록에서 비교해 n건을 고른다."""
    if len(articles) <= n:
        return list(range(len(articles)))

    numbered = "\n".join(
        f"[{i}] {a['title']} ({a['source']})\n    {a['summary'][:200]}"
        for i, a in enumerate(articles)
    )
    resp = get_client().beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": CRITERIA},
            {"role": "user", "content": (
                f"아래 기사 중 가장 중요한 {n}건을 골라 주세요. "
                f"같은 사건은 하나만 고르세요.\n\n{numbered}"
            )},
        ],
        response_format=SelectionResult,
        temperature=0,
    )
    result = resp.choices[0].message.parsed
    if not result:
        return list(range(min(n, len(articles))))
    indices = [p.index for p in result.picks if 0 <= p.index < len(articles)]
    return indices[:n]


def select(state: NLState) -> dict:
    articles = state["collected"]
    if not articles:
        return {"picked": [], "log": ["② 선별: 모은 기사 0건, 건너뜀"]}

    # 예선: BATCH_SIZE씩 나눠 PRELIM_KEEP건 남기기
    batches = [articles[i:i + BATCH_SIZE]
               for i in range(0, len(articles), BATCH_SIZE)]
    survivors: list[Article] = []
    for batch in batches:
        keep = min(PRELIM_KEEP, len(batch))
        indices = _compare_and_pick(batch, keep)
        survivors.extend(batch[i] for i in indices)

    prelim_count = len(survivors)

    # 본선: FINAL_KEEP건 남기기 (여유분 +3 뽑고 중복 제거)
    if len(survivors) > FINAL_KEEP:
        final_indices = _compare_and_pick(survivors, FINAL_KEEP + 3)
        finalists = [survivors[i] for i in final_indices]
        survivors = finalists[:FINAL_KEEP]
    else:
        survivors = survivors[:FINAL_KEEP]

    log_line = (f"② 선별: {len(articles)}건 → "
                f"예선 {prelim_count}건 → 본선 {len(survivors)}건")
    return {"picked": survivors, "log": [log_line]}


# ═══════════════════════════════════════════════════════
#  ③ 작성 노드
# ═══════════════════════════════════════════════════════
class DraftCard(BaseModel):
    headline: str = Field(description="카드 제목, 한국어 15자 안팎")
    summary: str = Field(description="받은 요약을 한국어 한두 문장으로 옮긴 것")
    why: str = Field(description="독자에게 왜 중요한지 한 문장")


WRITER_PROMPT = (
    "당신은 부동산·주식·여행맛집 뉴스를 쉽고 실용적으로 풀어 쓰는 뉴스레터 작가입니다.\n"
    "독자는 한국에 사는 30~40대 직장인으로, 바쁜 아침에 핵심만 빠르게 파악하고 싶어합니다.\n"
    "규칙:\n"
    "1. 반드시 한국어로 쓰세요.\n"
    "2. 쉽고 친근한 말투로 쓰세요. 어려운 단어는 풀어서 설명하세요.\n"
    "3. 받은 요약에 없는 숫자, 이름, 날짜를 넣지 마세요.\n"
    "4. headline은 15자 안팎으로 핵심만 담으세요.\n"
    "5. summary는 한두 문장으로 무슨 일인지 쉽게 옮기세요.\n"
    "6. why는 '나한테 왜 흥미롭거나 중요한데?'에 답하는 한 문장을 쓰세요."
)


def _draft_one(title: str, summary: str) -> DraftCard | None:
    """기사 하나의 브리핑 카드를 쓴다."""
    resp = get_client().beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": WRITER_PROMPT},
            {"role": "user", "content": f"제목: {title}\n\n요약:\n{summary}"},
        ],
        response_format=DraftCard,
        temperature=0.3,
    )
    card = resp.choices[0].message.parsed
    if not card:
        return None
    # 한국어 확인 — 한글이 거의 없으면 한 번 더 요청
    if not re.search(r"[가-힣]", card.headline + card.summary):
        resp = get_client().beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": WRITER_PROMPT},
                {"role": "user", "content": (
                    f"제목: {title}\n\n요약:\n{summary}\n\n"
                    "위 내용을 반드시 한국어로 브리핑해 주세요."
                )},
            ],
            response_format=DraftCard,
            temperature=0.3,
        )
        card = resp.choices[0].message.parsed
    return card


def report(state: NLState) -> dict:
    picked = state.get("picked", [])
    if not picked:
        return {"drafted": [], "log": ["③ 작성: 고른 기사 0건, 건너뜀"]}

    drafted: list[dict] = []
    logs: list[str] = []

    for a in picked:
        if len(a["summary"]) < MIN_SUMMARY:
            logs.append(f"③ 작성 제외: {a['title'][:30]}… (요약 {len(a['summary'])}자)")
            continue
        card = _draft_one(a["title"], a["summary"])
        if card:
            drafted.append({
                "headline": card.headline,
                "summary": card.summary,
                "why": card.why,
                "title": a["title"],
                "url": a["url"],
                "source": a["source"],
                "original_summary": a["summary"],
            })
            logs.append(f"③ 작성: {card.headline}")
        else:
            logs.append(f"③ 작성 실패: {a['title'][:30]}…")

    return {"drafted": drafted, "log": logs}


# ═══════════════════════════════════════════════════════
#  ④ 검수 노드
# ═══════════════════════════════════════════════════════
class VerifyResult(BaseModel):
    headline_ok: bool = Field(description="headline이 받은 요약에 근거하는가")
    summary_ok: bool = Field(description="summary가 받은 요약에 근거하는가")
    why_ok: bool = Field(
        description="why에 받은 요약에 없는 숫자·이름·날짜 등 사실이 새로 들어가지 않았는가"
    )
    reason: str = Field(description="불합격이면 그 이유, 합격이면 빈 문자열")


VERIFIER_PROMPT = (
    "당신은 뉴스 팩트체커입니다. "
    "받은 요약(source)과 브리핑 카드(card)를 비교해 주세요.\n\n"
    "규칙:\n"
    "- headline과 summary는 받은 요약에 있는 내용만 담아야 합니다.\n"
    "- why는 해석은 괜찮지만, 받은 요약에 없는 숫자·이름·날짜·출시 여부 "
    "같은 사실을 새로 쓰면 불합격입니다.\n"
    "- 번역하거나 단위를 바꾼 것(예: $60M → 6000만 달러)은 문제가 아닙니다.\n"
    "- 세 칸 모두 합격이면 reason을 빈 문자열로 두세요."
)


def verify(state: NLState) -> dict:
    drafted = state.get("drafted", [])
    if not drafted:
        return {"verified": [], "log": ["④ 검수: 작성된 기사 0건, 건너뜀"]}

    verified: list[dict] = []
    logs: list[str] = []

    for d in drafted:
        resp = get_client().beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": VERIFIER_PROMPT},
                {"role": "user", "content": (
                    f"[받은 요약]\n{d['original_summary']}\n\n"
                    f"[브리핑]\n"
                    f"headline: {d['headline']}\n"
                    f"summary: {d['summary']}\n"
                    f"why: {d['why']}"
                )},
            ],
            response_format=VerifyResult,
            temperature=0,
        )
        result = resp.choices[0].message.parsed
        if result and result.headline_ok and result.summary_ok and result.why_ok:
            verified.append(d)
        else:
            reason = result.reason if result else "검수 실패"
            logs.append(f"  불합격: {d['headline']} — {reason}")

    logs.insert(0, f"④ 검수: {len(drafted)}건 중 {len(verified)}건 통과")
    return {"verified": verified, "log": logs}


# ═══════════════════════════════════════════════════════
#  ⑤ 발행 노드
# ═══════════════════════════════════════════════════════
SOURCE_COLORS: dict[str, int] = {
    "부동산": 0xFF9800,   # 주황
    "증권": 0x4CAF50,     # 초록
    "경제": 0x4CAF50,     # 초록
    "라이프": 0x00BCD4,   # 하늘
    "생활": 0x00BCD4,     # 하늘
    "연예": 0xE91E63,     # 핑크
    "스타": 0xE91E63,     # 핑크
    "문화": 0x9C27B0,     # 보라
}


def _pick_color(source: str) -> int:
    for keyword, color in SOURCE_COLORS.items():
        if keyword in source:
            return color
    return 0x607D8B


def build_embeds(articles: list[dict]) -> list[dict]:
    """Discord embed 카드를 만든다."""
    today = now_kst().strftime("%Y년 %m월 %d일")

    if not articles:
        return [{
            "title": f"\U0001f4f0 {today} 아침 브리핑",
            "description": "오늘은 새 소식이 없습니다.",
            "color": 0x888888,
        }]

    headlines = "\n".join(f"• {a['headline']}" for a in articles)
    embeds: list[dict] = [{
        "title": f"\U0001f4f0 {today} 아침 브리핑 — {len(articles)}건",
        "description": headlines,
        "color": 0x2B2D31,
    }]

    for a in articles:
        embeds.append({
            "title": a["headline"],
            "url": a["url"],
            "description": f"{a['summary']}\n\n\U0001f4a1 **{a['why']}**",
            "color": _pick_color(a["source"]),
            "footer": {"text": a["source"]},
        })

    return embeds


def _send_discord(embeds: list[dict], dry_run: bool = True) -> int | None:
    if dry_run:
        print("=" * 50)
        print("[DRY RUN] 아래 카드를 보낼 예정입니다:")
        print("=" * 50)
        for e in embeds:
            print(f"\n  {e.get('title', '—')}")
            if desc := e.get("description"):
                for line in desc.split("\n"):
                    print(f"    {line}")
            if footer := e.get("footer"):
                print(f"    — {footer['text']}")
        print()
        return None

    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL", "")
    if not webhook_url:
        print("DISCORD_WEBHOOK_URL 환경 변수가 없어 보내지 않았습니다.")
        return None

    resp = requests.post(
        webhook_url,
        json={"username": "오늘의 핫뉴스 봇 🔥", "embeds": embeds[:10]},
        timeout=15,
    )
    return resp.status_code


def publish(state: NLState) -> dict:
    verified = state.get("verified", [])
    dry_run = os.environ.get("DRY_RUN", "1") != "0"

    embeds = build_embeds(verified)
    status = _send_discord(embeds, dry_run=dry_run)

    mode = "시험 실행" if dry_run else f"발행 완료 (HTTP {status})"
    return {"log": [f"⑤ 발행: {len(verified)}건 — {mode}"]}


# ═══════════════════════════════════════════════════════
#  그래프 조립
# ═══════════════════════════════════════════════════════
def build_graph():
    g = StateGraph(NLState)

    g.add_node("collect", collect)
    g.add_node("select", select)
    g.add_node("report", report)
    g.add_node("verify", verify)
    g.add_node("publish", publish)

    g.add_edge(START, "collect")
    g.add_edge("collect", "select")

    # 고른 기사가 0건이면 바로 발행으로
    def _route_after_select(state: NLState) -> str:
        if not state.get("picked"):
            return "publish"
        return "report"

    g.add_conditional_edges("select", _route_after_select,
                            {"report": "report", "publish": "publish"})
    g.add_edge("report", "verify")
    g.add_edge("verify", "publish")
    g.add_edge("publish", END)

    return g.compile()


def run(hours: int = 24) -> dict:
    """그래프를 실행하고 로그를 출력한다."""
    graph = build_graph()
    result = graph.invoke({
        "hours": hours,
        "collected": [],
        "picked": [],
        "drafted": [],
        "verified": [],
        "log": [],
    })
    print("\n" + "─" * 50)
    print("실행 로그")
    print("─" * 50)
    for line in result["log"]:
        print(line)
    print("─" * 50 + "\n")
    return result


if __name__ == "__main__":
    run()
