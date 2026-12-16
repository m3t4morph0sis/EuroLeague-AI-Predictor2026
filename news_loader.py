import requests
from time import monotonic
from copy import deepcopy
from threading import Lock
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

# источники новостей
SOURCES = [
    'euroleaguebasketball.net',
    'eurohoops.net',
    'basketnews.com'
]

# исключаем букмекерские материалы
EXCLUDED = (
    'betting', 'odds', 'bookmaker',
    'sportsbook', 'betting tips'
)


# кешируем результаты поиска в памяти
_cache = {}
_cache_lock = Lock()


def search_news(team, limit=8):
    key = (team, limit)
    with _cache_lock:
        cached = _cache.get(key)
        if cached and monotonic() < cached[0]:
            return deepcopy(cached[1])
        news, failed = _search_news(team, limit)
        # при ошибке повторяем поиск не раньше чем через 5 минут
        _cache[key] = (monotonic() + (300 if failed else 3600), news)
        return deepcopy(news)


def _search_news(team, limit):
    failed = False
    news = []
    seen = set()
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)

    # сокращаем название команды для поиска
    name = team.replace('FC ', '').strip()
    aliases = [name.lower()]

    if 'bayern' in name.lower():
        aliases.append('bayern')

    if 'real madrid' in name.lower():
        aliases.append('real madrid')

    # ищем новости по каждому источнику
    for source in SOURCES:
        query = f'"{name}" basketball site:{source} when:7d'

        try:
            response = requests.get(
                'https://news.google.com/rss/search',
                params={
                    'q': query,
                    'hl': 'en-US',
                    'gl': 'US',
                    'ceid': 'US:en'
                },
                timeout=20
            )

            response.raise_for_status()
            root = ET.fromstring(response.content)

            for item in root.findall('./channel/item'):
                title = item.findtext('title', '')
                lower = title.lower()
                date = item.findtext('pubDate', '')
                url = item.findtext('link', '')

                # проверяем релевантность
                relevant = any(a in lower for a in aliases)
                injury_report = (
                        'injury report' in lower
                        and (
                                'euroleague' in lower
                                or source == 'euroleaguebasketball.net'
                        )
                )

                if not relevant and not injury_report:
                    continue

                # исключаем ставки и дубликаты
                if any(word in lower for word in EXCLUDED):
                    continue

                if lower in seen:
                    continue

                # проверяем дату публикации
                try:
                    published = parsedate_to_datetime(date)

                    if published < cutoff:
                        continue
                except (ValueError, TypeError):
                    continue

                seen.add(lower)

                news.append({
                    'title': title,
                    'date': date,
                    'source': item.findtext('source', ''),
                    'url': url
                })

        except (requests.RequestException, ET.ParseError) as e:
            failed = True
            print(f'ошибка загрузки {source}: {e}')

    # сортируем новости по дате
    news.sort(
        key=lambda n: parsedate_to_datetime(n['date']),
        reverse=True
    )

    return news[:limit], failed


def collect_news(home, away):
    # собираем новости обеих команд
    return {
        home: search_news(home),
        away: search_news(away)
    }

