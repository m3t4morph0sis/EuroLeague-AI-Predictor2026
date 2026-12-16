import os
import asyncio
import re
import hashlib
from html import escape
from urllib.parse import urlsplit
from email.utils import parsedate_to_datetime
from datetime import datetime, timedelta, timezone
from aiogram import Bot, Dispatcher, F
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton, Message, LinkPreviewOptions, ReplyKeyboardMarkup, KeyboardButton
from aiogram.filters import Command
from data_loader import load_data, read_data
from stats_loader import download_stats
from predict import forecast
from features import Builder
from model import train
from config import DATA
from agent import analyze

UPDATE_INTERVAL = 48 * 3600
MSK = timezone(timedelta(hours=3))


# кнопки главного меню и соответствующие команды
MENU_ROWS = [
    [('🏆 Топ-3 прогнозов', '/top3'), ('📊 Топ-15 прогнозов', '/top15')],
    [('🏀 Прогноз по команде', '/predict'), ('📅 Ближайший матч', '/next')],
    [('🧠 Анализ с ИИ', '/analysis'), ('ℹ️ Состояние системы', '/status')],
    [('🔄 Обновить данные', '/update')],
]
MENU_COMMANDS = dict(pair for row in MENU_ROWS for pair in row)

# флаги по устойчивым частям названий клубов
TEAM_FLAGS = {
    '🇹🇷': ('anadolu efes', 'besiktas', 'beşiktaş', 'fenerbahce', 'fenerbahçe'),
    '🇮🇹': ('milano', 'milan', 'virtus'),
    '🇷🇸': ('crvena zvezda', 'partizan'),
    '🇦🇪': ('dubai',),
    '🇪🇸': ('barcelona', 'baskonia', 'real madrid', 'valencia'),
    '🇩🇪': ('bayern', 'alba berlin'),
    '🇮🇱': ('hapoel', 'maccabi'),
    '🇬🇷': ('olympiacos', 'panathinaikos'),
    '🇫🇷': ('asvel', 'paris basketball'),
    '🇲🇨': ('monaco',),
    '🇱🇹': ('zalgiris', 'žalgiris'),
}


def team_flag(name):
    for flag, aliases in TEAM_FLAGS.items():
        if any(alias in name.casefold() for alias in aliases):
            return flag
    return "🎯"


def team_label(name):
    flag = team_flag(name)
    return f'{flag} {name}' if flag != "🎯" else name


def main_menu():
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=label) for label, _ in row] for row in MENU_ROWS],
        resize_keyboard=True, is_persistent=True
    )


def msk_time(value):
    # даты матчей без часового пояса хранятся в utc
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(MSK)


def percent(value):
    return f'{value:.1%}'.replace('.', ',')


def format_analysis(text):
    # оформляем заголовки и экранируем текст нейросети
    headings = {'Форма': '📈 Текущая форма', 'Атака': '⚔️ Атака',
                'Защита': '🛡️ Защита', 'Площадка': '🏟️ Площадка',
                'Прогноз ML': '🎯 Прогноз ML', 'Неизвестные факторы': '⚠️ Неизвестные факторы'}
    lines = []
    for line in text.splitlines():
        match = re.match(r'^\s*(' + '|'.join(headings) + r')\s*:', line, re.I)
        if match:
            label = next(k for k in headings if k.casefold() == match[1].casefold())
            lines.append(f'<b>{headings[label]}:</b> ' + escape(line[match.end():].strip()))
        else:
            lines.append(escape(line))
    return '\n'.join(lines)


async def run():
    bot = Bot(os.environ['TELEGRAM_TOKEN'])
    dp = Dispatcher()
    cache = None
    last_update = None
    match_count = 0
    lock = asyncio.Lock()
    analysis_lock = asyncio.Lock()
    trained = None
    signature = None
    wake = asyncio.Event()

    # обновляем данные и прогнозы
    def refresh():
        h, u = load_data()
        download_stats(h)
        # переобучаем при изменении результатов или покрытия статистики
        sig = (h.to_csv(index=False), len(list((DATA / 'boxscores').glob('*.json'))))
        current = trained if sig == signature and trained is not None else train(Builder().build(h))
        return forecast(h, u, trained=current), len(h), current, sig

    async def update():
        nonlocal cache, last_update, match_count, trained, signature

        async with lock:
            cache, match_count, trained, signature = await asyncio.to_thread(refresh)
            last_update = datetime.now(timezone.utc)
            wake.set()
            print('прогнозы обновлены:', msk_time(last_update).strftime('%d.%m.%Y %H:%M МСК'), flush=True)

    # автоматически обновляем данные каждые 48 часов
    async def auto_update():
        while True:
            try:
                wake.clear()
                if last_update is None or (datetime.now(timezone.utc)-last_update).total_seconds() >= UPDATE_INTERVAL:
                    await update()
                    continue
                delay = max(0, UPDATE_INTERVAL - (datetime.now(timezone.utc)-last_update).total_seconds())
                try:
                    await asyncio.wait_for(wake.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
            except Exception as e:
                print('ошибка обновления:', e)
                await asyncio.sleep(600)

    @dp.message(Command('start'))
    async def start(m):
        await m.answer(
            '🇪🇺 🏀 EuroLeague AI Predictor 🥶 🤖\n\n'
            '/top3 — три главных фаворита\n'
            '/top15 — пятнадцать лучших прогнозов\n'
            '/predict — прогноз по команде\n'
            '/next — прогноз на ближайший матч\n'
            '/analysis — анализ ближайшего матча с ии\n'
            '/update — обновить данные\n'
            '/status — состояние системы',
            reply_markup=main_menu()
        )

    @dp.message(Command('status'))
    async def status(m):
        if last_update is None:
            return await m.answer('⏳ Первое обновление ещё не завершено')

        next_update = last_update + timedelta(hours=48)
        await m.answer(
            f'ℹ️ <b>Состояние системы</b>\n\n📊 Матчей в базе: {match_count}\n'
            f'🕒 Последнее обновление: {msk_time(last_update):%d.%m.%Y %H:%M} МСК\n'
            f'📅 Следующее плановое: {msk_time(next_update):%d.%m.%Y %H:%M} МСК', parse_mode='HTML'
        )

    @dp.message(Command('update'))
    async def manual_update(m):
        if lock.locked():
            return await m.answer('⏳ Обновление уже выполняется')

        await m.answer('🔄 Обновляю данные и прогнозы...')
        try:
            await update()
            await m.answer('✅ Обновление завершено')
        except Exception as e:
            await m.answer(f'⚠️ Ошибка обновления: {type(e).__name__}')

    # выбираем команды из актуального расписания
    def upcoming():
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        return cache[cache.date > now]

    def teams(df):
        names = sorted(set(df.home_name) | set(df.away_name), key=str.casefold)
        return {hashlib.sha256(name.encode()).hexdigest()[:24]: name for name in names}

    def team_menu(cmd, page=0):
        items = list(teams(upcoming()).items())
        page = max(0, min(page, (len(items) - 1) // 10))
        buttons = [InlineKeyboardButton(text=team_label(name), callback_data=f'team:{cmd}:{key}')
                   for key, name in items[page * 10:page * 10 + 10]]
        rows = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton(text='← назад', callback_data=f'page:{cmd}:{page - 1}'))
        if (page + 1) * 10 < len(items):
            nav.append(InlineKeyboardButton(text='далее →', callback_data=f'page:{cmd}:{page + 1}'))
        if nav:
            rows.append(nav)
        return InlineKeyboardMarkup(inline_keyboard=rows)

    @dp.message(Command('top3', 'top15', 'predict', 'next', 'analysis'))
    async def command(m):
        cmd, _, query = m.text.partition(' ')
        await show(m, cmd.split('@')[0], query.strip())

    @dp.message(F.text.in_(set(MENU_COMMANDS)))
    async def menu_command(m):
        cmd = MENU_COMMANDS[m.text]
        if cmd == '/status':
            await status(m)
        elif cmd == '/update':
            await manual_update(m)
        else:
            await show(m, cmd)

    @dp.callback_query(F.data.startswith('page:'))
    async def change_page(c):
        _, cmd, page = c.data.split(':')
        await c.answer()
        if not isinstance(c.message, Message):
            return
        if cache is None or upcoming().empty:
            return await c.message.answer('предстоящие матчи не найдены')
        await c.message.edit_reply_markup(reply_markup=team_menu(cmd, int(page)))

    @dp.callback_query(F.data.startswith('team:'))
    async def choose_team(c):
        _, cmd, key = c.data.split(':')
        await c.answer()
        if not isinstance(c.message, Message):
            return
        name = teams(upcoming()).get(key) if cache is not None else None
        if name is None:
            return await c.message.answer('список устарел, откройте меню заново')
        await show(c.message, cmd, name, exact=True)

    async def show(m, cmd, query='', exact=False):
        try:
            if cache is None:
                return await m.answer('прогнозы ещё формируются')

            df = upcoming()
            if cmd in ['/predict', '/next', '/analysis']:
                if not query and not df.empty:
                    return await m.answer('выберите команду:', reply_markup=team_menu(cmd))
                if exact:
                    df = df[(df.home_name == query) | (df.away_name == query)]
                elif query:
                    df = df[
                        df.home_name.str.contains(query, case=False, regex=False) |
                        df.away_name.str.contains(query, case=False, regex=False)
                    ]

            if df.empty:
                return await m.answer('матчи не найдены')

            # для ближайшего матча сортируем по дате, а не по уверенности
            if cmd in ['/next', '/analysis']:
                row = df.sort_values('date').iloc[0]

            if cmd == '/next':
                home_prob = row.confidence if row.winner == row.home_name else 1 - row.confidence
                away_prob = 1 - home_prob
                return await m.answer(
                    f'📅 <b>Ближайший матч</b>\n\n'
                    f'🕒 {msk_time(row.date):%d.%m.%Y %H:%M} МСК\n'
                    f'<b>{escape(team_label(row.home_name))} — {escape(team_label(row.away_name))}</b>\n\n'
                    f'📊 <b>Вероятности победы по модели:</b>\n'
                    f'{escape(row.home_name)} — <b>{percent(home_prob)}</b>\n'
                    f'{escape(row.away_name)} — <b>{percent(away_prob)}</b>\n\n'
                    f'{team_flag(row.winner)} Фаворит: {escape(row.winner)}', parse_mode='HTML' 
                )

            if cmd == '/analysis':
                async with analysis_lock:
                    text, sources = await asyncio.to_thread(
                        analyze, row.home_name, row.away_name, row.winner,
                        row.confidence, row.neutral, with_sources=True
                    )
                # убираем разметку markdown для обычных сообщений
                text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
                text = re.sub(r"(?m)^([ \t]*)\*[ \t]+", r"\1• ", text)
                header = (f'🏀 <b>Аналитический прогноз</b>\n\n'
                          f'<b>{escape(team_label(row.home_name))} — {escape(team_label(row.away_name))}</b>\n'
                          f'🕒 {msk_time(row.date):%d.%m.%Y %H:%M} МСК\n'
                          f'🎯 {escape(row.winner)} — <b>{percent(row.confidence)}</b>\n\n')
                # делим исходный текст до добавления html-разметки
                for i in range(0, len(text), 3000):
                    await m.answer((header if i == 0 else '') + format_analysis(text[i:i + 3000]),
                                   parse_mode='HTML', link_preview_options=LinkPreviewOptions(is_disabled=True))
                # отправляем источники отдельно, не разрезая html-ссылки
                if sources:
                    lines = ['📰 <b>Источники новостей</b> (проверены только заголовки):']
                    for i, item in enumerate(sources, 1):
                        title = escape(item['title'][:500])
                        url = item['url']
                        date = msk_time(parsedate_to_datetime(item['date'])).strftime('%d.%m.%Y %H:%M МСК')
                        if urlsplit(url).scheme in ('http', 'https') and urlsplit(url).netloc:
                            title = f'<a href="{escape(url, quote=True)}">{title}</a>'
                        lines.append(f'[{i}] {title} — {date}')
                    for i in range(1, len(lines), 4):
                        await m.answer(lines[0] + '\n\n' + '\n'.join(lines[i:i + 4]),
                                       parse_mode='HTML', link_preview_options=LinkPreviewOptions(is_disabled=True))
            else:
                limit = 15 if cmd == '/top15' else 3
                title = {'/top3': '🏆 Топ-3 прогнозов', '/top15': '📊 Топ-15 прогнозов',
                         '/predict': '🏀 Прогноз по команде'}[cmd]
                cards = [
                    f'<b>{i}. {escape(team_label(r.home_name))} — {escape(team_label(r.away_name))}</b>\n\n'
                    f'🕒 {msk_time(r.date):%d.%m | %H:%M} МСК\n'
                    f'{team_flag(r.winner)} Победитель: {escape(r.winner)}\n'
                    f'📊 Вероятность победы: <b>{percent(r.confidence)}</b>'
                    for i, r in enumerate(df.head(limit).itertuples(), 1)
                ]
                # отправляем прогнозы блоками, не разрезая разметку
                for i in range(0, len(cards), 5):
                    await m.answer(f'<b>{title}</b>\n\n' + '\n\n──────────\n\n'.join(cards[i:i + 5]),
                                   parse_mode='HTML')

        except Exception as e:
            await m.answer(f'ошибка: {type(e).__name__}')

    task = asyncio.create_task(auto_update())

    try:
        await dp.start_polling(bot)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
