"""A bounded, claim-scoped tool registry. Models choose names, never URLs or IDs."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from models import Claim
from mock_services import ServiceError
from risk_service import MAX_IMAGES, MAX_TOTAL_IMAGE_BYTES, SUPPORTED_IMAGES

ToolName = Literal['get_claim', 'get_policy', 'get_documents', 'get_document_content']
TOOL_DESCRIPTIONS = {
    'get_claim': 'Read current authoritative claim and confirm analysis round.',
    'get_policy': 'Read policy validity and coverage for the current claim.',
    'get_documents': 'List document metadata for the current claim.',
    'get_document_content': 'Load available JPEG/PNG attachments for the recommendation agent; do not send binary data to data agent.',
}

class ToolPlan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    tools: list[ToolName] = Field(max_length=4)
    note: str = Field(max_length=1000)

class ClaimTools:
    def __init__(self, services, claim: Claim):
        self.services, self.claim = services, claim
        self.used = []
    def get_claim(self):
        current = self.services.get_claim(self.claim.claimId)
        if current.model_dump() != self.claim.model_dump():
            raise ServiceError('CLAIM_CHANGED', 'Current claim differs from submission snapshot.')
        return current
    def get_policy(self): return self.services.get_policy(self.claim)
    def get_documents(self): return self.services.get_documents(self.claim)
    def get_document_content(self):
        metadata = self.services.get_documents(self.claim)
        eligible = [d for d in metadata if d.available and d.contentType in SUPPORTED_IMAGES]
        if len(eligible) > MAX_IMAGES or sum(d.size for d in eligible) > MAX_TOTAL_IMAGE_BYTES:
            raise ServiceError('IMAGE_LIMIT', 'Too many images or image bytes for configured provider.')
        images = [self.services.get_document_content(self.claim, d.name) for d in eligible]
        if sum(map(len, images)) > MAX_TOTAL_IMAGE_BYTES:
            raise ServiceError('IMAGE_LIMIT', 'Image byte limit exceeded.')
        return images
    def run(self, name):
        if name not in TOOL_DESCRIPTIONS:
            raise ServiceError('TOOL_FORBIDDEN', 'Tool is not allowed.')
        self.used.append(name)
        return getattr(self, name)()
