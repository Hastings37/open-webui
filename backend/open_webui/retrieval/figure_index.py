"""Small, file-scoped Docling index. Only opaque preview references reach the client."""

import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import sqlite3
from contextlib import closing

log = logging.getLogger(__name__)
FIGURE = re.compile(r'(?:图|fig(?:ure)?\.?)\s*(\d+(?:[.-]\d+)*)', re.I)
INTENT = re.compile(r'图|照片|插画|\b(?:figs?|figures?|pictures?|images?|diagrams?|illustrations?)\b', re.I)


def enabled():
    return os.getenv('OWUI_FIGURE_CITATIONS') == '1'


def decode_pictures(document):
    """Extract limited raster previews from JSON. Never fetch a remote URI."""
    from PIL import Image

    texts = {item.get('self_ref'): item.get('text', '') for item in document.get('texts', []) if isinstance(item, dict)}
    previews = {}
    for picture in (document.get('pictures') or [])[:64]:
        if len(previews) >= 24:
            break
        try:
            uri = (picture.get('image') or {}).get('uri', '')
            if not uri.startswith(('data:image/png;base64,', 'data:image/jpeg;base64,')) or len(uri) > 6_000_000:
                continue
            captions = [texts.get(item.get('$ref'), '') for item in picture.get('captions', [])]
            captions += [
                item.get('text', '') for item in picture.get('annotations', []) if item.get('kind') == 'description'
            ]
            description = (picture.get('meta') or {}).get('description')
            if isinstance(description, dict):
                captions.append(description.get('text'))
            caption = ' '.join(dict.fromkeys(filter(None, captions))).strip()[:512]
            if not caption:
                continue
            binary = base64.b64decode(uri.split(',', 1)[1], validate=True)
            with Image.open(io.BytesIO(binary), formats=('PNG', 'JPEG')) as image:
                if image.width * image.height > 12_000_000:
                    continue
                image.thumbnail((1200, 1200))
                buf = io.BytesIO()
                image.convert('RGB').save(buf, 'JPEG', quality=86)
            data = buf.getvalue()
            key = hashlib.sha256(data).hexdigest()
            page = int((picture.get('prov') or [{}])[0].get('page_no') or 0)
            previews[key] = (key, caption, page, data)
        except (TypeError, ValueError, AttributeError, OSError, Image.DecompressionBombError):
            continue
    return list(previews.values())


def database():
    from open_webui.env import DATA_DIR

    return DATA_DIR / 'citation-previews.sqlite3'


def replace(path, file_id, version='', model='', pictures=(), vectors=()):
    if not pictures and not path.exists():
        return
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS figures (
            file_id TEXT, version TEXT, model TEXT, key TEXT, caption TEXT, page INTEGER,
            jpeg BLOB, vector TEXT, PRIMARY KEY(file_id, key))""")
        if file_id is None:
            db.execute('DELETE FROM figures')
            return
        db.execute('DELETE FROM figures WHERE file_id=?', (file_id,))
        db.executemany(
            'INSERT INTO figures VALUES (?,?,?,?,?,?,?,?)',
            [
                (file_id, version, model, key, caption, page, jpeg, json.dumps(vector, allow_nan=False))
                for (key, caption, page, jpeg), vector in zip(pictures, vectors, strict=True)
            ],
        )


async def forget(file_id):
    path = database()
    if path.exists():
        try:
            await asyncio.to_thread(replace, path, file_id)
        except sqlite3.Error:
            log.warning('Figure cache cleanup failed. Check local storage permissions.')


def preview(path, file_id, version, key):
    if path.exists():
        with closing(sqlite3.connect(path)) as db:
            row = db.execute(
                'SELECT jpeg FROM figures WHERE file_id=? AND version=? AND key=?', (file_id, version, key)
            ).fetchone()
            return row[0] if row else None


def candidates(path, allowed, model):
    rows = []
    if path.exists():
        with closing(sqlite3.connect(path)) as db:
            for file_id, version in allowed.items():
                rows.extend(
                    db.execute(
                        'SELECT file_id,key,page,caption,vector FROM figures WHERE file_id=? AND version=? AND model=?',
                        (file_id, version, model),
                    )
                )
    return rows


def rank(rows, query, embedding):
    refs = set(FIGURE.findall(query))
    scored = []
    norm = math.hypot(*embedding)
    for file_id, key, page, caption, vector in rows:
        matches = refs.intersection(FIGURE.findall(caption))
        if refs and not matches:
            continue
        values = json.loads(vector)
        if len(values) != len(embedding):
            continue
        divisor = norm * math.hypot(*values)
        if not divisor:
            continue
        score = sum(x * y for x, y in zip(values, embedding)) / divisor
        if matches or score > 0:
            scored.append((score, file_id, key, page, matches))
    result = []
    used = set()
    for _, file_id, key, page, matches in sorted(scored, reverse=True):
        if key in used or (refs and not refs.intersection(matches)):
            continue
        result.append({'file_id': file_id, 'key': key, 'page': page})
        used.add(key)
        refs.difference_update(matches)
        if len(result) == 3 or (matches and not refs):
            break
    return result


async def index(request, file_id, version, pictures, config, user):
    if not enabled() or not pictures:
        await forget(file_id)
        return
    try:
        vectors = await request.app.state.EMBEDDING_FUNCTION(
            [row[1] for row in pictures], prefix=config['rag.embedding_content_prefix'], user=user
        )
        await asyncio.to_thread(replace, database(), file_id, version, config['rag.embedding_model'], pictures, vectors)
    except Exception:
        await forget(file_id)
        log.warning('Unable to index figure previews. Text retrieval remains available.')


async def readable(file_id, user):
    from open_webui.models.files import Files
    from open_webui.utils.access_control.files import has_access_to_file

    file = await Files.get_file_by_id(file_id)
    if file and (file.user_id == user.id or user.role == 'admin' or await has_access_to_file(file_id, 'read', user)):
        return file.hash


async def with_previews(request, user, sources, query):
    """Enrich copies after text selection. Preview data never enters the model or consumes text Top-K."""
    if not enabled() or not sources or not isinstance(query, str) or not INTENT.search(query):
        return sources
    from open_webui.models.config import Config

    try:
        owners = {}
        for idx, source in enumerate(sources):
            for meta in source.get('metadata') or []:
                file_id = (meta or {}).get('file_id')
                if isinstance(file_id, str) and file_id and len(owners) < 8:
                    owners.setdefault(file_id, idx)
        allowed = {}
        for file_id in owners:
            version = await readable(file_id, user)
            if version:
                allowed[file_id] = version
        rows = await asyncio.to_thread(candidates, database(), allowed, await Config.get('rag.embedding_model'))
        if not rows:
            return sources
        vector = await request.app.state.EMBEDDING_FUNCTION(
            query, prefix=await Config.get('rag.embedding_query_prefix'), user=user
        )
        result = [{k: v for k, v in source.items() if k != 'figures'} for source in sources]
        for item in rank(rows, query, vector):
            result[owners[item['file_id']]].setdefault('figures', []).append(item)
        return result
    except Exception:
        log.warning('Figure lookup skipped. Retaining text citations.')
        return sources
