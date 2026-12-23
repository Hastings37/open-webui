"""Offline tests. Load lightweight modules without starting the server or any providers."""

import asyncio
import base64
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(Path(name).stem, ROOT / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


router = load('backend/open_webui/utils/intent_router.py')
recovery = load('backend/open_webui/retrieval/embedding_recovery.py')
figures = load('backend/open_webui/retrieval/figure_index.py')
thinking = load('examples/agent-routing/thinking_filter.py')
question = {'role': 'user', 'content': 'Explain the retention policy'}


def reply(value):
    return {'choices': [{'message': {'content': value}}]}


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setenv('OWUI_ROUTER_ENTRY', 'assistant')
    monkeypatch.setenv('OWUI_ROUTER_READER', 'reader')
    monkeypatch.setenv('OWUI_ROUTER_CLASSIFIER', 'selector')
    monkeypatch.setenv('OWUI_ROUTER_COLLECTIONS', 'alpha, beta,alpha')
    models = {name: {'id': name} for name in ('assistant', 'reader', 'selector')}
    state = SimpleNamespace(MODELS=models)
    request = SimpleNamespace(app=SimpleNamespace(state=state), scope={'type': 'http', 'state': {'private': 'hidden'}})
    generate = AsyncMock(return_value=reply('READ'))
    access = AsyncMock()
    history = AsyncMock(return_value=[question])
    for name, module in {
        'chat': SimpleNamespace(generate_chat_completion=generate),
        'models': SimpleNamespace(check_model_access=access),
        'chat_id': load('backend/open_webui/utils/chat_id.py'),
        'middleware': SimpleNamespace(load_messages_from_db=history),
    }.items():
        monkeypatch.setitem(sys.modules, 'open_webui.utils.' + name, module)
    body = {
        'model': 'assistant',
        'messages': [question],
        'features': {'web_search': True},
        'tools': [{'type': 'function'}],
        'tool_ids': ['a', 'a'],
        'skill_ids': ['example'],
        'terminal_id': 'shell',
        'tool_choice': 'required',
        'files': [{'id': 'alpha', 'type': 'collection'}, {'id': 'doc', 'type': 'file'}],
    }
    meta = {'params': {'function_calling': 'native'}}
    args = (request, body, object(), meta, models['assistant'])
    return SimpleNamespace(args=args, generate=generate, access=access, history=history, body=body, meta=meta)


@pytest.mark.asyncio
async def test_saved_read_branch(session):
    s = session
    s.meta.update(chat_id='chat', user_message_id='turn')
    selected = await router.dispatch(*s.args)
    assert selected['id'] == 'reader' and s.meta['intent_route'] == 'read'
    assert [call.args[1]['id'] for call in s.access.await_args_list] == ['selector', 'reader']
    s.history.assert_awaited_once_with('chat', 'turn')
    assert [f['id'] for f in s.body['files']] == ['alpha', 'doc', 'beta']
    assert s.body['tools'] == [] and s.body['features'] == {}
    assert not {'tool_ids', 'terminal_id', 'skill_ids', 'tool_choice'}.intersection(s.body)
    isolated, payload, _ = s.generate.await_args.args
    assert isolated.scope['state'] == {} and 'private' in s.args[0].scope['state']
    assert set(payload) == {'stream', 'temperature', 'max_tokens', 'model', 'messages'}


@pytest.mark.asyncio
async def test_action_keeps_selected_tools(session):
    session.generate.return_value = reply(' ACT ')
    model = await router.dispatch(*session.args)
    assert model['id'] == 'assistant'
    assert session.body['tool_ids'] == ['a']
    assert session.meta['params']['function_calling'] == 'native'


@pytest.mark.asyncio
@pytest.mark.parametrize('marker', ['internal', 'automation_id', 'tool_approval_resume', 'assistant_message_id'])
async def test_no_nested_routing(session, marker):
    session.meta[marker] = True
    await router.dispatch(*session.args)
    session.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_disabled_and_callback(session, monkeypatch):
    session.body['messages'] = [{'role': 'tool', 'content': 'ok'}]
    await router.dispatch(*session.args)
    monkeypatch.delenv('OWUI_ROUTER_ENTRY')
    session.body['messages'] = [question]
    await router.dispatch(*session.args)
    session.generate.assert_not_awaited()
    assert 'intent_route' not in session.meta


@pytest.mark.asyncio
async def test_reader_denied(session):
    session.access.side_effect = [None, PermissionError()]
    with pytest.raises(PermissionError):
        await router.dispatch(*session.args)


@pytest.mark.asyncio
async def test_continuation(session):
    session.meta['assistant_message_id'] = 'answer'
    await router.dispatch(*session.args, previous='read')
    session.generate.assert_not_awaited()
    assert session.body['tools'] == []


@pytest.mark.asyncio
async def test_ambiguous_or_timeout(session):
    session.generate.return_value = reply('READ or ACT')
    await router.dispatch(*session.args)
    assert session.meta['intent_route'] == 'fallback' and session.body['tools'] == []
    assert await router.classify([question], 'selector', lambda _: asyncio.sleep(5), 0.001) == 'fallback'


def test_text_budget():
    messages = [
        {'role': 'system', 'content': 'hidden'},
        {'role': 'assistant', 'content': 'a' * 200},
        {'role': 'user', 'content': [{'type': 'image_url', 'url': 'hidden'}, {'type': 'text', 'text': 'hi'}]},
    ]
    turns = router.recent_dialogue(messages, 20)
    assert [len(t['text']) for t in turns] == [18, 2]
    assert 'hidden' not in json.dumps(turns)


@pytest.mark.asyncio
async def test_filter():
    data = await thinking.Filter().inlet({'chat_template_kwargs': {'other': True}})
    assert data['chat_template_kwargs'] == {'other': True, 'enable_thinking': True}


@pytest.mark.asyncio
async def test_nan_isolation_and_cleanup():
    async def embed(batch):
        if any('|' in text for text in batch):
            raise ValueError('unsupported value: NaN')
        return [[len(t)] for t in batch]

    assert await recovery.recover_embeddings(['one', 'A | B', 'last'], embed) == [[3], [3], [4]]


@pytest.mark.asyncio
async def test_non_finite_recovery():
    async def embed(batch):
        return [[float('nan') if len(t) > 32 else 1, 2] for t in batch]

    assert await recovery.recover_embeddings(['x' * 64], embed) == [[1, 2]]
    with pytest.raises(recovery.NonFiniteEmbedding):
        await recovery.recover_embeddings(['x' * 64], embed, max_calls=1)


@pytest.mark.asyncio
async def test_auth_failure_and_bad_shape():
    fail = AsyncMock(side_effect=PermissionError())
    with pytest.raises(PermissionError):
        await recovery.recover_embeddings(['one', 'two'], fail)
    fail.assert_awaited_once()
    with pytest.raises(ValueError):
        await recovery.recover_embeddings(['one', 'two'], AsyncMock(return_value=[[1], [2, 3]]))


def sample():
    output = io.BytesIO()
    Image.new('RGB', (8, 8), 'green').save(output, 'PNG')
    uri = 'data:image/png;base64,' + base64.b64encode(output.getvalue()).decode()
    picture = {'image': {'uri': uri}, 'captions': [{'$ref': '#/texts/1'}], 'prov': [{'page_no': 3}]}
    return figures.decode_pictures(
        {
            'texts': [{'self_ref': '#/texts/1', 'text': '图 2 流程'}],
            'pictures': [picture, picture, {'image': {'uri': 'file:///ignored'}}],
        }
    )


def test_previews(tmp_path):
    db = tmp_path / 'preview.db'
    pics = sample()
    assert len(pics) == 1
    key, caption, page, data = pics[0]
    assert (caption, page) == ('图 2 流程', 3)
    figures.replace(db, 'doc', 'v1', 'local', pics, [[0, 1]])
    assert figures.preview(db, 'doc', 'v1', key) == data
    assert not figures.preview(db, 'doc', 'v2', key)
    assert not figures.preview(db, 'another', 'v1', key)
    assert not figures.candidates(db, {'doc': 'v1'}, 'other')
    rows = figures.candidates(db, {'doc': 'v1'}, 'local')
    assert not figures.rank(rows, '图 20', [0, 1])
    assert figures.rank(rows, 'Figure 2', [0, 1]) == [{'file_id': 'doc', 'key': key, 'page': 3}]
    figures.replace(db, 'doc')
    assert not figures.preview(db, 'doc', 'v1', key)


@pytest.mark.asyncio
async def test_text_unchanged_and_acl(monkeypatch, tmp_path):
    monkeypatch.setenv('OWUI_FIGURE_CITATIONS', '1')
    monkeypatch.setattr(figures, 'database', lambda: tmp_path / 'preview.db')
    config = {'rag.embedding_model': 'local', 'rag.embedding_content_prefix': '', 'rag.embedding_query_prefix': ''}
    monkeypatch.setitem(
        sys.modules,
        'open_webui.models.config',
        SimpleNamespace(Config=SimpleNamespace(get=AsyncMock(side_effect=config.get))),
    )
    embed = AsyncMock(side_effect=[[[1, 2]], [1, 2]])
    req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(EMBEDDING_FUNCTION=embed)))
    await figures.index(req, 'doc', 'v1', sample(), config, None)
    sources = [{'metadata': [{'file_id': 'doc'}], 'document': ['text']}]
    monkeypatch.setattr(figures, 'readable', AsyncMock(side_effect=[None, 'v1', 'v1']))
    assert await figures.with_previews(req, None, sources, '图2') == sources
    display = await figures.with_previews(req, None, sources, '图2')
    assert 'figures' not in sources[0] and display[0]['figures'][0]['page'] == 3
    assert '流程' not in str(display)
    assert await figures.with_previews(req, None, sources, '图2') == sources
    assert await figures.with_previews(req, None, sources, 'explain') is sources


@pytest.mark.asyncio
async def test_branch_isolation(session):
    from starlette.requests import Request

    parent = Request({'type': 'http', 'state': {'metadata': {'tool_ids': ['keep']}, 'filter_context': 'parent'}})
    original_messages = session.body['messages']
    original_params = session.meta['params']
    await router.dispatch(*session.args)
    branch = router.branch_request(parent, session.meta)
    session.body['messages'][0]['content'] = 'local change'
    assert original_messages == [question] and original_params['function_calling'] == 'native'
    assert branch.state.metadata['tool_ids'] == [] and not hasattr(branch.state, 'filter_context')
    assert parent.state.metadata['tool_ids'] == ['keep'] and parent.state.filter_context == 'parent'


@pytest.mark.asyncio
async def test_missing_route_on_continue_is_read_only(session):
    session.meta['assistant_message_id'] = 'answer'
    await router.dispatch(*session.args)
    assert session.meta['intent_route'] == 'fallback' and session.body['tools'] == []


@pytest.mark.asyncio
async def test_revocation(monkeypatch):
    files = SimpleNamespace(get_file_by_id=AsyncMock(return_value=SimpleNamespace(user_id='owner', hash='v2')))
    acl = AsyncMock(side_effect=[True, False])
    monkeypatch.setitem(sys.modules, 'open_webui.models.files', SimpleNamespace(Files=files))
    monkeypatch.setitem(sys.modules, 'open_webui.utils.access_control.files', SimpleNamespace(has_access_to_file=acl))
    reader = SimpleNamespace(id='reader', role='user')
    assert await figures.readable('doc', reader) == 'v2'
    assert await figures.readable('doc', reader) is None
