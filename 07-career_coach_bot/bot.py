"""
AI-консультант карьерного коуча Xenia Rokh (голый код, без фреймворков)
=======================================================================
Паттерны:
  1. База знаний  — факты из knowledge.txt попадают в системный промпт
  2. Router       — classify(): price / booking / general, у каждого типа своё поведение
  3. Tool Calling — record_lead(): модель сама вызывает функцию, когда собрала данные
  4. Memory       — история разговора уходит в модель с каждым сообщением
  5. Gradio       — веб-чат

Переменные в .env (на хостинге — в Environment):
  GOOGLE_API_KEY                          обязательно
  TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID   уведомления о заявках в Telegram
  DATABASE_URL                            хранить заявки в Postgres/Supabase, а не в leads.json
"""

import base64
import datetime
import json
import os
import re
import urllib.request

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "gemini-3.5-flash-lite"
WHATSAPP = "https://wa.me/31683284494"
MAIN_PAGE = "https://taplink.cc/xenia_rokh"
LEADS_FILE = os.path.join(HERE, "leads.json")   # уже в .gitignore: там личные данные клиентов
MAX_HISTORY = 30        # сколько последних сообщений помнит бот
MAX_MESSAGE = 4000      # защита от гигантских сообщений

with open(os.path.join(HERE, "knowledge.txt"), encoding="utf-8") as f:
    KNOWLEDGE = f.read()

client = OpenAI(
    api_key=os.getenv("GOOGLE_API_KEY") or "missing",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=40,
    max_retries=3,
)


def call_model(messages: list, **kwargs):
    return client.chat.completions.create(model=MODEL, messages=messages, **kwargs).choices[0].message


# ───────────────────────── 1. База знаний + роль ─────────────────────────
BASE_PROMPT = f"""You are the friendly assistant of job search coach Xenia Rokh. You are an AI, not Xenia herself.
Rules:
- Reply in the language of the client's LAST message.
- Use ONLY the facts below. If something is not there, say so honestly and offer to pass the question to Xenia.
- Never promise a job, invent discounts, or confirm a date or time.
- Be warm and brief: 2-5 sentences or a short list.

FACTS:
{KNOWLEDGE}"""

# ───────────────────────── 2. Router ─────────────────────────
# Для каждого типа вопроса — своя инструкция. Инструмент записи доступен только в booking.
BEHAVIOUR = {
    "price": """The client is asking about PRICES or packages.
Name exact prices in euros. If their situation is clear, recommend ONE package and explain why in one sentence;
if not, ask one short question to help them choose.""",
    "booking": """The client wants to BOOK or leave a request.
You need three things: name, contact (email, phone or Telegram @username), and the service they want.
Look for them in the whole conversation; never ask again for what is already known, and never guess.
- Something is missing: ask only for that.
- Everything is known: call record_lead right away.
- The conversation already contains a "✅" confirmation: do not record it again unless the client asks for a change.
Never say a request is saved unless record_lead returned success.""",
    "general": """The client has a GENERAL question.
Answer it from the facts. When it fits naturally, mention the one service that would help, without pressure.
If they describe a job search problem covered in XENIA'S ADVICE: show understanding in one short sentence, give her advice
for that problem as a short list, and end the way the advice says. This first answer must contain no service name and no price.
Once they answer your question, give one more useful point from the facts and suggest the service that fits.""",
}


def classify(messages: list) -> str:
    """Тип последнего сообщения. Смотрим на конец диалога: «Anna, anna@mail.com» само по себе
    непонятно, но после вопроса «как вас зовут?» это запись."""
    dialog = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in messages[-5:])
    answer = call_model([{"role": "user", "content": (
        "Classify the LAST user message of this dialog. Reply with one word:\n"
        "price - asks about cost, packages, what is included, which one to choose\n"
        "booking - wants to book, sign up, leave a request or be contacted, says yes to an offer to book, "
        "or gives the name, contact or service the assistant asked for\n"
        "general - anything else, including telling about their job search, target role, experience or language level\n\n"
        f"<dialog>\n{dialog}\n</dialog>"
    )}]).content or ""
    return next((kind for kind in BEHAVIOUR if kind in answer.lower()), "general")


# ───────────────────────── 3. Tool Calling: заявка + уведомление ─────────────────────────
RECORD_LEAD_TOOL = {
    "type": "function",
    "function": {
        "name": "record_lead",
        "description": "Save the client's request and notify Xenia. Call only when name, contact and service are known.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Client's name, as they wrote it"},
                "contact": {"type": "string", "description": "Email, phone or Telegram @username, exactly as written"},
                "service": {"type": "string", "description": "Service or package from the facts"},
                "comment": {"type": "string", "description": "Goal, situation or preferred time, if mentioned"},
            },
            "required": ["name", "contact", "service"],
        },
    },
}


def contact_problem(contact: str, user_text: str) -> str | None:
    """Модель может ошибиться или выдумать контакт, поэтому проверяем его обычным кодом."""
    digits = re.sub(r"\D", "", contact)
    if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", contact) or re.fullmatch(r"@\w{4,}", contact):
        found = contact.lower() in user_text.lower()
    elif 8 <= len(digits) <= 15:
        found = digits in re.sub(r"\D", "", user_text)
    else:
        return "The contact is not a valid email, phone or @username. Ask the client for a correct one."
    return None if found else "The client never wrote this contact. Ask them for it."


def contact_key(contact: str) -> str:
    """Один и тот же контакт, записанный по-разному («+31 6…» и «+316…»), даёт один ключ."""
    contact = contact.strip().lower()
    return contact if "@" in contact else re.sub(r"\D", "", contact)


def merge_comment(new: dict, old_service: str, old_comment: str) -> str:
    """При обновлении заявки ничего не теряем: прежняя услуга и комментарий остаются в тексте."""
    parts = [new["comment"]]
    if old_comment and old_comment not in new["comment"]:
        parts.append(old_comment)
    if old_service and old_service != new["service"]:
        parts.append(f"earlier: {old_service}")
    return " | ".join(part for part in parts if part)[:1000]


def save_lead(lead: dict) -> bool:
    """True — новая заявка. False — этот контакт уже писал за последние сутки, обновили его заявку."""
    key = contact_key(lead["contact"])
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        import psycopg2
        conn = psycopg2.connect(database_url, connect_timeout=10)
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS coach_leads (id SERIAL PRIMARY KEY, name TEXT, contact TEXT, "
                    "service TEXT, comment TEXT, created_at TIMESTAMPTZ DEFAULT NOW())"
                )
                # Закрываем таблицу от публичного ключа Supabase: внутри контакты людей
                cur.execute("ALTER TABLE coach_leads ENABLE ROW LEVEL SECURITY")
                cur.execute("SELECT id, contact, service, comment FROM coach_leads "
                            "WHERE created_at > NOW() - INTERVAL '24 hours' ORDER BY id DESC")
                for lead_id, contact, service, comment in cur.fetchall():
                    if contact_key(contact or "") == key:
                        lead["comment"] = merge_comment(lead, service or "", comment or "")
                        cur.execute("UPDATE coach_leads SET name = %s, service = %s, comment = %s WHERE id = %s",
                                    (lead["name"], lead["service"], lead["comment"], lead_id))
                        return False
                cur.execute(
                    "INSERT INTO coach_leads (name, contact, service, comment) VALUES (%s, %s, %s, %s)",
                    (lead["name"], lead["contact"], lead["service"], lead["comment"]),
                )
        finally:
            conn.close()
        return True

    leads = []
    if os.path.exists(LEADS_FILE):
        with open(LEADS_FILE, encoding="utf-8") as f:
            leads = json.load(f)
    day_ago = datetime.datetime.now().astimezone() - datetime.timedelta(hours=24)
    old = next((item for item in reversed(leads) if contact_key(item["contact"]) == key
                and datetime.datetime.fromisoformat(item["time"]) > day_ago), None)
    if old:
        lead["comment"] = merge_comment(lead, old["service"], old["comment"])
        old.update({field: lead[field] for field in ("name", "service", "comment")})
    else:
        leads.append(lead)
    # Сначала пишем рядом, потом подменяем: при сбое старые заявки не пропадут
    with open(LEADS_FILE + ".tmp", "w", encoding="utf-8") as f:
        json.dump(leads, f, ensure_ascii=False, indent=2)
    os.replace(LEADS_FILE + ".tmp", LEADS_FILE)
    return old is None


def notify(lead: dict, is_new: bool = True) -> bool:
    """Сообщение в Telegram. False — не настроено или не дошло (заявка при этом уже сохранена)."""
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("[notify] Telegram не настроен: заявка сохранена, но уведомление не отправлено")
        return False
    title = "🔔 Новая заявка" if is_new else "✏️ Клиент изменил заявку"
    text = (f"{title}\n\nИмя: {lead['name']}\nКонтакт: {lead['contact']}\n"
            f"Услуга: {lead['service']}\nКомментарий: {lead['comment'] or '—'}")
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=json.dumps({"chat_id": chat_id, "text": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status == 200
    except Exception as e:
        print(f"[notify] Telegram: ошибка {type(e).__name__} {getattr(e, 'code', '')}")
        return False


def record_lead(args: dict, user_text: str) -> tuple[dict, dict | None]:
    """Возвращает (результат для модели, сохранённая заявка или None)."""
    lead = {key: str(args.get(key) or "").strip()[:500] for key in ("name", "contact", "service", "comment")}
    if not lead["name"] or not lead["service"]:
        return {"error": "Name or service is missing. Ask the client."}, None
    problem = contact_problem(lead["contact"], user_text)
    if problem:
        return {"error": problem}, None
    lead["time"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        is_new = save_lead(lead)
    except Exception as e:
        print(f"[lead] не удалось сохранить: {type(e).__name__}: {e}")
        return {"error": f"Saving failed. Apologise and ask the client to write on WhatsApp: {WHATSAPP}"}, None
    print(f"[lead] {'новая' if is_new else 'обновлена'}, уведомление отправлено: {notify(lead, is_new)}")
    return {"success": True, "next_step": "Xenia will contact the client to agree on a time."}, lead


# ───────────────────────── 4. Memory + сборка ответа ─────────────────────────
def to_text(content) -> str:
    """Gradio 6 отдаёт текст списком блоков, а модели нужна строка."""
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if b.get("type") == "text")
    return content or ""


def chat(message: str, history: list) -> str:
    dialog = [{"role": m["role"], "content": to_text(m["content"])} for m in history][-MAX_HISTORY:]
    dialog.append({"role": "user", "content": message[:MAX_MESSAGE]})
    user_text = "\n".join(m["content"] for m in dialog if m["role"] == "user")
    saved = None

    try:
        kind = classify(dialog)
        print(f"[router] {kind}")
        messages = [{"role": "system", "content": f"{BASE_PROMPT}\n\nCURRENT TASK:\n{BEHAVIOUR[kind]}"}] + dialog
        options = {"tools": [RECORD_LEAD_TOOL]} if kind == "booking" else {}

        reply = call_model(messages, **options)
        if reply.tool_calls:
            messages.append(reply.model_dump(exclude_none=True))
            for call in reply.tool_calls:
                if saved:
                    result = {"error": "Already saved."}
                else:
                    try:
                        args = json.loads(call.function.arguments)
                    except json.JSONDecodeError:
                        args = {}
                    result, saved = record_lead(args, user_text)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
            # tool_choice="none": теперь модель должна ответить клиенту словами
            reply = call_model(messages, tool_choice="none", **options)
        # «✅» убираем из слов модели: этот знак ставит только код после сохранения
        answer = re.sub(r"(?m)^\s*✅.* · .*$", "", reply.content or "").replace("✅", "").strip()
    except RateLimitError:
        # У бесплатного Gemini есть лимит запросов в минуту
        print("[error] лимит запросов Gemini исчерпан")
        answer = "" if saved else f"I'm getting a lot of questions right now. Please try again in a minute, or write to Xenia on WhatsApp: {WHATSAPP}"
    except Exception as e:
        # Подробности — в лог, клиенту — понятный выход
        print(f"[error] {type(e).__name__}: {e}")
        answer = "" if saved else f"Sorry, I can't answer right now. Please write to Xenia on WhatsApp: {WHATSAPP}"

    if saved:
        # Подтверждение пишет код, а не модель: «✅» появляется только после реального сохранения
        answer += f"\n\n✅ {saved['name']} · {saved['contact']} · {saved['service']}"
    return answer.strip() or f"Could you rephrase that, please? Or write to Xenia on WhatsApp: {WHATSAPP}"


# ───────────────────────── 5. Gradio: веб-чат в стиле Taplink ─────────────────────────
PHOTO = os.path.join(HERE, "photo.jpg")
with open(PHOTO, "rb") as f:
    PHOTO_DATA = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

HEADER = f"""
<a class="coach-back" href="{MAIN_PAGE}">← Back to main page</a>
<div class="coach-header">
  <a class="coach-home" href="{MAIN_PAGE}" title="Back to main page">
    <img src="{PHOTO_DATA}" alt="">
    <div class="coach-text">
      <h1>Xenia Rokh</h1>
      <p>Job search coach · AI assistant</p>
    </div>
  </a>
  <a class="coach-whatsapp" href="{WHATSAPP}" target="_blank" rel="noopener">WhatsApp</a>
</div>"""

GREETING = """### Hi! I'm Xenia's AI assistant 👋
Looking for an English-speaking job in the Netherlands?
What is the hardest part of your job search right now?"""

PRIVACY = (
    '<p class="coach-note">You are chatting with an AI, and it can make mistakes. If you leave a request, '
    "your name and contact are saved so that Xenia can get back to you.</p>"
)

# Текст на кнопке → что уходит в чат
QUICK_REPLIES = {
    "😕 My CV gets ignored": "I send my CV, but companies ignore it. What can I do?",
    "🔎 I can't find English-speaking roles": "It's difficult to find English-speaking roles in the Netherlands. Can you help?",
    "📭 I never get invited to interviews": "I apply for jobs, but I never get invited to interviews. What should I change?",
    "💶 Prices": "How much does it cost?",
    "📅 Book a session": "I'd like to book a session",
}

THEME = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="slate",
    # Системные шрифты: ничего не грузим с чужих серверов. Именно Font, на строках Gradio 6.34 падает
    font=[gr.themes.Font(name) for name in ("Open Sans", "Segoe UI", "system-ui", "sans-serif")],
)

CSS = """
.gradio-container { background: #d9e6ee !important; }
.gradio-container > main, .gradio-container .main { max-width: 820px !important; margin: 0 auto !important; }
.coach-header { display: flex; align-items: center; gap: 14px; }
.coach-back { display: inline-block; padding: 4px 0 10px; color: #0a3556 !important; font-size: 14px; text-decoration: none; }
.coach-home { display: flex; justify-content: flex-start; text-align: left; padding: 0 !important; align-items: center; gap: 14px; flex: 1; min-width: 0; text-decoration: none; }
.coach-back:hover, .coach-home:hover h1 { text-decoration: underline; }
.coach-header img { width: 68px; height: 68px; border-radius: 50%; object-fit: cover; border: 3px solid #fff; flex: none; }
.coach-text { flex: 1; min-width: 0; }
.coach-header h1 { margin: 0; color: #0a3556; font: 700 26px/1.2 Merriweather, Georgia, serif; }
.coach-header p { margin: 4px 0 0; color: #34566f; font-size: 14px; line-height: 1.35; }
.coach-whatsapp { flex: none; background: #14713a; color: #fff !important; font-weight: 600; font-size: 14px;
                  padding: 10px 16px; border-radius: 10px; text-decoration: none; }
.coach-whatsapp:hover { background: #0f5a2e; }
.coach-back:focus-visible, .coach-header a:focus-visible { outline: 3px solid #0a3556; outline-offset: 2px; }
.coach-note { color: #34566f; font-size: 12px; text-align: center; margin: 0; }
#coach-chat { background: #fff; border-radius: 16px; }
#coach-chat h3 { color: #0a3556; font-family: Merriweather, Georgia, serif; }
#coach-chat .placeholder-content { padding: 20px !important; box-sizing: border-box; }
#coach-chat .examples { gap: 10px !important; padding: 0 !important; width: 100%; max-width: 560px; margin: 0 auto;
                        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)) !important; }
#coach-chat .example { background: #eef4f8 !important; border: 1px solid #b9cfdd !important; border-radius: 12px !important;
                       padding: 14px !important; min-width: 0 !important; }
#coach-chat .example, #coach-chat .example * { color: #0a3556 !important; font-weight: 600; }
#coach-chat .example:hover { background: #d9e6ee !important; }
#coach-chat .message.user { background: #0a3556 !important; border-color: #0a3556 !important; }
#coach-chat .message.user, #coach-chat .message.user * { color: #fff !important; }
#coach-chat .message.bot { background: #eef4f8 !important; border-color: #eef4f8 !important; }
@media (max-width: 480px) {
  .coach-header, .coach-home { gap: 10px; }
  .coach-header img { width: 54px; height: 54px; }
  .coach-header h1 { font-size: 21px; }
  .coach-header p { font-size: 13px; }
  .coach-whatsapp { padding: 10px 12px; font-size: 13px; }
}
"""

with gr.Blocks(title="Xenia Rokh · Job Search Coach") as demo:
    gr.HTML(HEADER)
    gr.ChatInterface(
        chat,
        chatbot=gr.Chatbot(
            elem_id="coach-chat",
            show_label=False,
            height="62dvh",
            min_height=380,
            placeholder=GREETING,
            avatar_images=(None, PHOTO),
            buttons=[],
        ),
        textbox=gr.Textbox(placeholder="Type your question…", show_label=False, submit_btn=True, max_length=MAX_MESSAGE),
        examples=list(QUICK_REPLIES.values()),
        example_labels=list(QUICK_REPLIES),
        cache_examples=False,
    )
    gr.HTML(PRIVACY)

if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("Нет GOOGLE_API_KEY: добавьте его в .env (на хостинге — в Environment).")
    port = os.getenv("PORT")   # порт задаёт хостинг; локально чат доступен только на этом компьютере
    demo.launch(
        server_name="0.0.0.0" if port else "127.0.0.1",
        server_port=int(port or 7861),
        inbrowser=not port,   # локально сразу открываем чат в браузере
        theme=THEME,
        css=CSS,
        js="() => document.body.classList.remove('dark')",   # цвета рассчитаны на светлую тему
        footer_links=[],
        favicon_path=PHOTO,
    )
