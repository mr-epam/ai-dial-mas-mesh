import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aidial_client.types.chat.response import ChatCompletionMessageDelta
from aidial_sdk.chat_completion import CustomContent, Message, Role, ToolCall

from task.agents.base_agent import BaseAgent
from task.tools.deployment.base_agent_tool import BaseAgentTool
from task.tools.models import ToolCallParams


class AgentTool(BaseAgentTool):
    deployment_name = 'peer-deployment'
    name = 'peer_agent'
    description = 'Peer agent'
    parameters = {}


def make_params(arguments, messages=None):
    return ToolCallParams(
        tool_call=ToolCall(
            index=0, id='call-1', type='function',
            function={'name': 'peer_agent', 'arguments': json.dumps(arguments)},
        ),
        stage=Mock(),
        choice=Mock(),
        api_key='request-key',
        conversation_id='conversation-1',
        messages=messages or [],
    )


class BaseAgentToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tool = AgentTool('https://dial.example')

    def test_prepare_messages_selects_peer_history_and_preserves_input(self):
        user = Message(role=Role.USER, content='previous request')
        assistant = Message(
            role=Role.ASSISTANT,
            content='previous response',
            custom_content=CustomContent(state={
                'peer_agent': {'tool_call_history': [{'role': 'tool', 'content': 'peer result'}]},
                'other_agent': {'tool_call_history': []},
            }),
        )
        current = Message(
            role=Role.USER, content='current request',
            custom_content=CustomContent(attachments=[{'url': 'files/example.txt'}]),
        )
        params = make_params({'prompt': 'ask peer', 'propagate_history': True}, [user, assistant, current])

        messages = self.tool._prepare_messages(params)

        self.assertEqual([message['role'] for message in messages], ['user', 'assistant', 'user'])
        self.assertEqual(messages[1]['custom_content']['state'], assistant.custom_content.state['peer_agent'])
        self.assertIn('other_agent', assistant.custom_content.state)
        self.assertEqual(messages[2]['content'], 'ask peer')
        self.assertEqual(messages[2]['custom_content']['attachments'][0]['url'], 'files/example.txt')

        params.tool_call.function.arguments = json.dumps({'prompt': 'one shot'})
        self.assertEqual(len(self.tool._prepare_messages(params)), 1)

    def test_invalid_propagation_flag_is_rejected(self):
        params = make_params({'prompt': 'question', 'propagate_history': 'false'})
        with self.assertRaises(ValueError):
            self.tool._prepare_messages(params)

    async def test_streams_content_state_and_attachments(self):
        async def chunks():
            for delta in [
                {'content': 'Hello '},
                {'content': 'peer', 'custom_content': {'attachments': [{'url': 'files/result.txt'}]}},
                {'custom_content': {'state': {'tool_call_history': [{'role': 'tool', 'content': 'result'}]}}},
            ]:
                yield SimpleNamespace(choices=[SimpleNamespace(delta=ChatCompletionMessageDelta(**delta))])

        create = AsyncMock(return_value=chunks())
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = make_params({'prompt': 'question'})
        with patch('task.tools.deployment.base_agent_tool.AsyncDial', return_value=client) as factory:
            result = await self.tool._execute(params)

        factory.assert_called_once_with(base_url='https://dial.example', api_key='request-key',
                                        api_version='2025-01-01-preview')
        create.assert_awaited_once_with(
            messages=[{'role': 'user', 'content': 'question'}], stream=True,
            deployment_name='peer-deployment', extra_headers={'x-conversation-id': 'conversation-1'},
        )
        self.assertEqual(result.content, 'Hello peer')
        self.assertEqual(result.tool_call_id, 'call-1')
        self.assertEqual(result.custom_content.state['tool_call_history'][0]['content'], 'result')
        self.assertEqual(params.stage.append_content.call_count, 2)
        self.assertEqual(params.choice.add_attachment.call_args.args[0].url, 'files/result.txt')

    def test_parent_agent_accumulates_repeated_peer_history(self):
        agent = BaseAgent(endpoint='https://dial.example', system_prompt='', tools=[])
        for content in ('first', 'second'):
            agent._gather_tool_history_to_state(
                'peer_agent',
                Message(role=Role.TOOL, custom_content=CustomContent(
                    state={'tool_call_history': [{'role': 'tool', 'content': content}]},
                )),
            )
        self.assertEqual(
            [entry['content'] for entry in agent.state['peer_agent']['tool_call_history']],
            ['first', 'second'],
        )


if __name__ == '__main__':
    unittest.main()
