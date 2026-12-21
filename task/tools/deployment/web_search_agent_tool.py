from typing import Any

from task.tools.deployment.base_agent_tool import BaseAgentTool
from task.utils.constants import DEPLOYMENT_NAME

class WebSearchAgentTool(BaseAgentTool):

    #TODO:
    # Provide implementations of deployment_name (in core config), name, description and parameters.
    # Don't forget to mark them as @property
    # Parameters:
    #   - prompt: string. Required.
    #   - propagate_history: boolean
    # raise NotImplementedError()
    
    @property
    def deployment_name(self) -> str:
        return DEPLOYMENT_NAME

    @property
    def name(self) -> str:
        return "web_search_agent"

    @property
    def description(self) -> str:
        return "Agent for performing web searches."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "prompt": {"type": "string", "required": True},
            "propagate_history": {"type": "boolean", "required": False}
        }
