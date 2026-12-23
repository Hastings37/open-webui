"""Bounded recovery for numerical errors. Never log or discard a chunk."""

import math
import re


class NonFiniteEmbedding(ValueError):
    pass


def validate(rows, count):
    if not isinstance(rows, list) or len(rows) != count or not rows or not rows[0]:
        raise ValueError('Unexpected embedding count or empty embedding')
    for row in rows:
        if len(row) != len(rows[0]):
            raise ValueError('Inconsistent embedding dimensions')
        if not all(math.isfinite(value) for value in row):
            raise NonFiniteEmbedding('Non-finite embedding')
    return rows


async def recover_embeddings(texts, embed, max_calls=32):
    """Isolate a bad input, clean formatting, then pool smaller fragments in input order."""
    remaining = max_calls

    async def run(batch, depth=0, cleaned=False):
        nonlocal remaining
        if remaining <= 0:
            raise NonFiniteEmbedding('Embedding recovery budget exhausted')
        remaining -= 1
        try:
            return validate(await embed(batch), len(batch))
        except Exception as error:
            if not isinstance(error, NonFiniteEmbedding) and not re.search(
                r'(unsupported value:\s*nan|embedding contains nan)\b', str(error), re.I
            ):
                raise

        if len(batch) > 1:
            mid = len(batch) // 2
            return await run(batch[:mid]) + await run(batch[mid:])

        text = batch[0]
        if not cleaned:
            plain = re.sub(r'(?m)^[\s|:]*-{3,}[-|: \t]*$', '', text)
            plain = ' '.join(re.sub(r'[\x00|│]+', ' ', plain).split())
            if plain and plain != text:
                return await run([plain], depth, True)
        if depth >= 4 or len(text) <= 32:
            raise NonFiniteEmbedding('Unable to embed a single fragment')
        cut = len(text) // 2
        left = (await run([text[:cut]], depth + 1, True))[0]
        right = (await run([text[cut:]], depth + 1, True))[0]
        validate([left, right], 2)
        ratio = cut / len(text)
        return [[x * ratio + y * (1 - ratio) for x, y in zip(left, right)]]

    return validate(await run(texts), len(texts))
