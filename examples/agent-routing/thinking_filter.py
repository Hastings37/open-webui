"""
title: Optional thinking for compatible chat templates
version: 1.0.0
"""


class Filter:
    def __init__(self):
        self.toggle = True

    async def inlet(self, body: dict) -> dict:
        options = body.get('chat_template_kwargs')
        if not isinstance(options, dict):
            options = {}
        body['chat_template_kwargs'] = {**options, 'enable_thinking': True}
        return body
