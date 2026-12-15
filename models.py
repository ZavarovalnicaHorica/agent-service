"""Wire contracts from ClaimsService; internal mock contracts are separate."""
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Literal
from uuid import uuid4, uuid5, NAMESPACE_URL
from pydantic import BaseModel, ConfigDict, Field, field_validator, field_serializer

SUBMITTED = 'claim.submitted.v1'
RECOMMENDATION = 'claim.recommendation.created.v1'
REVIEW_REQUESTED = 'review.requested.v1'
REVIEW_COMPLETED = 'review.completed.v1'

class Wire(BaseModel):
    model_config = ConfigDict(extra='ignore', populate_by_name=True, allow_inf_nan=False)

class Claim(Wire):
    claimId: str = Field(min_length=1, max_length=128)
    policyNumber: str | None = None
    policyId: str | None = None
    customerId: str | None = None
    claimant: str | dict | None = None
    type: str | None = None
    incidentDate: date | None = None
    claimedAmount: Decimal | None = Field(default=None, gt=0)
    currency: str | None = None
    description: str = Field(default='', max_length=10000)
    documents: list[str] = Field(default_factory=list, max_length=20)
    analysisRound: int = Field(default=1, ge=1)
    reanalysis: bool = False
    submittedAt: datetime | None = None

    @field_serializer('claimedAmount', when_used='json')
    def amount_as_number(self, value):
        return float(value) if value is not None else None

    @field_validator('documents')
    @classmethod
    def valid_names(cls, names):
        if any(not n or n in ('.','..') or '/' in n or '\\' in n or len(n)>255 or '\x00' in n for n in names):
            raise ValueError('invalid document name')
        if len(names) != len(set(names)):
            raise ValueError('duplicate document names')
        return names

    def snapshot(self):
        # What must not change between the Kafka event and the claim read back from ClaimsService.
        # submittedAt is the time the event was published, ClaimsService does not return it.
        return self.model_dump(exclude={'submittedAt'})

    def public_context(self):
        # No claimant name, customer ID, policy number or document names sent to LLM.
        return {'type': self.type, 'description': self.description,
                'amount': str(self.claimedAmount) if self.claimedAmount is not None else None,
                'currency': self.currency, 'documentCount': len(self.documents)}

class Policy(Wire):
    policyId: str
    policyNumber: str
    customerId: str
    type: str = 'CAR'
    validFrom: date
    validTo: date
    active: bool = True
    coversVehicleDamage: bool = True

class Document(Wire):
    name: str
    contentType: str
    size: int = Field(ge=0)
    available: bool = True
    # Trusted mock service metadata, NOT a field supplied by the claim or LLM.
    evidenceVerified: bool = False

class RiskResult(Wire):
    score: float = Field(ge=0, le=1)
    reasons: list[str]
    policyValid: bool
    documentsComplete: bool
    autoEligible: bool
    evidenceVerified: bool
    rulesVersion: str = 'mock-v1'

class AgentCheck(Wire):
    agent: str
    outcome: Literal['PASS','FLAG','FAIL']
    note: str

class Recommendation(Wire):
    claimId: str
    recommendation: Literal['APPROVE','REVIEW','REJECT']
    summary: str
    riskScore: float | None = Field(default=None, ge=0, le=1)
    riskReasons: list[str] = Field(default_factory=list)
    agents: list[AgentCheck] = Field(default_factory=list)
    policyValid: bool | None = None
    documentsComplete: bool | None = None
    analysisRound: int = Field(ge=1)

class CloudEvent(Wire):
    specversion: Literal['1.0'] = '1.0'
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    type: str
    time: datetime | None = None
    datacontenttype: str = 'application/json'
    data: dict

    @classmethod
    def create(cls, kind, data, source, event_id=None):
        return cls(id=event_id or str(uuid4()), source=source, type=kind,
                   time=datetime.now(timezone.utc), data=data)


def decode_submission(payload: dict) -> tuple[CloudEvent, Claim]:
    if 'data' in payload or 'specversion' in payload:
        event = CloudEvent.model_validate(payload)
        if event.type != SUBMITTED:
            raise ValueError('unexpected event type')
        claim = Claim.model_validate(event.data)
    else:
        claim = Claim.model_validate(payload)
        # Legacy bare payload accepted by ClaimsService as well. One event per round.
        event = CloudEvent.create(SUBMITTED, payload, '/legacy/claims-service',
            str(uuid5(NAMESPACE_URL, f'claim:{claim.claimId}:{claim.analysisRound}')))
    return event, claim


def recommendation_event(incoming: CloudEvent, result: Recommendation) -> CloudEvent:
    return CloudEvent.create(RECOMMENDATION, result.model_dump(mode='json'), '/agent-service',
        str(uuid5(NAMESPACE_URL, f'{incoming.source}:{incoming.id}:{RECOMMENDATION}')))
