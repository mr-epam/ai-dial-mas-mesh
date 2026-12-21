from typing import Any

from task.tools.deployment.base_agent_tool import BaseAgentTool
from task.utils.constants import DEPLOYMENT_NAME

class ContentManagementAgentTool(BaseAgentTool):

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
        return "content_management_agent"

    @property
    def description(self) -> str:
        return "Agent for managing content."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "prompt": {"type": "string", "required": True},
            "propagate_history": {"type": "boolean", "required": False}
        }
