"""Explicit deterministic LLM double. It does not understand images or prove model quality."""
from agent_tools import ToolPlan
from llm import LLMError

class DemoLLM:
    def __init__(self, scenario='consistent'):
        self.scenario=scenario
        self.calls=[]
    def __call__(self,messages,output_schema):
        self.calls.append(output_schema.__name__)
        if self.scenario=='error': raise LLMError('RATE_LIMITED','Simulated unavailable model.',True)
        if output_schema is ToolPlan:
            return ToolPlan(tools=['get_claim','get_policy','get_documents','get_document_content'],note='Simulated tool selection.')
        if self.scenario=='inconsistent':
            return output_schema(detected_damage=['Simulated bumper damage'],description_consistent=False,
                explanation='SIMULATED: evidence differs from reported damage.',missing_information=['Employee verification'],proposed_action='REVIEW')
        return output_schema(detected_damage=['Simulated bumper damage'],description_consistent=True,
            explanation='SIMULATED: example assessment, not a real image finding.',missing_information=[],proposed_action='APPROVE')
