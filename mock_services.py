"""Standalone mocks of Claims, Policy, Document, Risk and Review services.
No teammate code is imported. In-memory state is intentionally local to a demo.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import json
import hashlib
from uuid import uuid4
from models import (Claim, Policy, Document, RiskResult, Recommendation, CloudEvent,
                    SUBMITTED, REVIEW_REQUESTED, REVIEW_COMPLETED)
from risk_service import evaluate_risk, MAX_AMOUNT, MAX_RISK, MAX_IMAGE_BYTES

ROOT = Path(__file__).resolve().parent / 'data'

class ServiceError(Exception):
    def __init__(self, code, message, retryable=False):
        super().__init__(message)
        self.code, self.retryable = code, retryable

class PolicyService:
    def __init__(self, policies):
        self.policies = {p.policyNumber: p for p in policies}
    def get(self, number):
        return self.policies.get(number)

class DocumentService:
    def __init__(self, registry, root=ROOT/'images'):
        self.registry = deepcopy(registry)
        self.root = Path(root).resolve()
    def _entry(self, claim_id, name):
        entry = self.registry.get(claim_id, {}).get(name)
        if not entry:
            raise ServiceError('DOCUMENT_NOT_FOUND', 'Document not found for this claim.')
        path = (self.root / entry['file']).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ServiceError('DOCUMENT_NOT_FOUND', 'Document file unavailable.')
        return entry, path
    def content(self, claim_id, name):
        _, path = self._entry(claim_id, name)
        with path.open('rb') as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise ServiceError('DOCUMENT_SIZE', 'Empty or oversized document.')
        return data
    def list(self, claim):
        output = []
        for name in claim.documents:
            try:
                entry, path = self._entry(claim.claimId, name)
                size = path.stat().st_size
                with path.open('rb') as stream:
                    header = stream.read(8)
                mime = ('image/png' if header.startswith(b'\x89PNG\r\n\x1a\n') else
                        'image/jpeg' if header.startswith(b'\xff\xd8\xff') else 'application/octet-stream')
                # Verification is an explicit trusted fixture flag. Bind to claim round and description.
                verified = (entry.get('evidenceVerified') is True
                    and entry.get('verifiedRound') == claim.analysisRound
                    and entry.get('verifiedDescription') == claim.description
                    and size <= MAX_IMAGE_BYTES
                    and entry.get('verifiedSha256') == hashlib.sha256(path.read_bytes()).hexdigest())
                output.append(Document(name=name, contentType=mime, size=size,
                    available=True, evidenceVerified=verified))
            except ServiceError:
                output.append(Document(name=name, contentType='application/octet-stream',
                    size=0, available=False))
        return output

class RiskService:
    def evaluate(self, claim, policy, documents):
        return evaluate_risk(claim, policy, documents)

class ReviewService:
    def __init__(self):
        self.tasks = {}
    def request(self, event):
        if event.type != REVIEW_REQUESTED: raise ValueError('unexpected review event type')
        data = event.data
        key = (data['claimId'], data['analysisRound'])
        if key not in self.tasks:
            self.tasks[key] = {'reviewId': str(uuid4()), **data, 'status': 'OPEN'}
        return deepcopy(self.tasks[key])
    def decide(self, claim_id, round_no, decision, reason):
        if decision not in ('Approved','Rejected','NeedsMoreInfo') or not reason.strip():
            raise ValueError('A valid employee decision and reason are required')
        task = self.tasks[(claim_id, round_no)]
        if task['status'] != 'OPEN':
            raise ValueError('Review already completed')
        task.update(status='COMPLETED', decision=decision, reason=reason)
        return CloudEvent.create(REVIEW_COMPLETED, {'claimId': claim_id, 'decision': decision,
            'reason': reason, 'reviewId': task['reviewId'], 'reviewerId': 'mock-employee',
            'reviewerName': 'Mock employee', 'decidedAt': datetime.now(timezone.utc).isoformat()}, '/review-service')

class ClaimsService:
    def __init__(self, claims):
        self.claims = {c.claimId: c for c in claims}
        self.status = {c.claimId: 'SUBMITTED' for c in claims}
        self.history = {c.claimId: [] for c in claims}
        self.processed = set()
        self.active_review_ids = {}
    def get(self, claim_id):
        if claim_id not in self.claims:
            raise ServiceError('CLAIM_NOT_FOUND', 'Claim is not in mock ClaimsService.')
        return self.claims[claim_id]
    def submission(self, claim_id):
        return CloudEvent.create(SUBMITTED, self.get(claim_id).model_dump(mode='json'), '/claims-service')
    def apply_recommendation(self, event, risk, reviews):
        if event.type != 'claim.recommendation.created.v1': raise ValueError('unexpected recommendation event type')
        rec = Recommendation.model_validate(event.data)
        claim = self.get(rec.claimId)
        key = (event.source, event.id)
        if key in self.processed or self.status[claim.claimId] != 'SUBMITTED' or rec.analysisRound != claim.analysisRound:
            return self.status[claim.claimId]
        # Independent final guard, stricter than the teammate's null-tolerant contract.
        approved = (rec.recommendation == 'APPROVE' and rec.policyValid is True
            and rec.documentsComplete is True and rec.riskScore is not None and rec.riskScore <= MAX_RISK
            and claim.claimedAmount is not None and claim.claimedAmount <= MAX_AMOUNT
            and bool(claim.documents) and all(c.outcome == 'PASS' for c in rec.agents)
            and risk.autoEligible and risk.policyValid and risk.documentsComplete and risk.score <= MAX_RISK)
        status = 'APPROVED' if approved else 'NEEDS_REVIEW'
        self.status[claim.claimId] = status
        self.history[claim.claimId].append({'event': event.type, 'status': status, 'recommendation': rec.model_dump(mode='json')})
        self.processed.add(key)
        if not approved:
            task = reviews.request(CloudEvent.create(REVIEW_REQUESTED, {'claimId': claim.claimId,
                'policyId': claim.policyId, 'customerId': claim.customerId,
                'claimedAmount': float(claim.claimedAmount) if claim.claimedAmount is not None else None,
                'currency': claim.currency, 'riskScore': rec.riskScore, 'riskReasons': rec.riskReasons,
                'reviewReasons': rec.riskReasons, 'recommendation': rec.recommendation,
                'summary': rec.summary, 'analysisRound': claim.analysisRound}, '/claims-service'))
            self.active_review_ids[claim.claimId] = task['reviewId']
        return status
    def apply_review(self, event):
        if event.type != REVIEW_COMPLETED: raise ValueError('unexpected review event type')
        claim_id = event.data['claimId']
        if self.status[claim_id] != 'NEEDS_REVIEW':
            return self.status[claim_id]
        key = (event.source, event.id)
        if key in self.processed or event.data.get('reviewId') != self.active_review_ids.get(claim_id):
            return self.status[claim_id]
        status = {'Approved':'APPROVED','Rejected':'REJECTED','NeedsMoreInfo':'NEEDS_INFO'}[event.data['decision']]
        self.status[claim_id] = status
        self.active_review_ids.pop(claim_id, None)
        self.processed.add(key)
        self.history[claim_id].append({'event': event.type, 'status': status, 'decision': event.data})
        return status
    def supplement(self, claim_id, documents):
        if self.status[claim_id] != 'NEEDS_INFO':
            raise ValueError('Claim is not awaiting evidence')
        claim = self.get(claim_id)
        data = claim.model_dump()
        data.update(documents=list(dict.fromkeys(claim.documents + documents)), analysisRound=claim.analysisRound+1, reanalysis=True)
        self.claims[claim_id] = Claim.model_validate(data)
        self.status[claim_id] = 'SUBMITTED'
        return self.submission(claim_id)

class MockServices:
    """Service adapter used by the graph; swap this adapter for network clients later."""
    def __init__(self, root=ROOT):
        root = Path(root)
        claims = [Claim.model_validate_json(p.read_text()) for p in sorted((root/'claims').glob('*.json'))]
        policies = [Policy.model_validate(p) for p in json.loads((root/'policies.json').read_text())]
        registry = json.loads((root/'documents.json').read_text())
        self.claims = ClaimsService(claims)
        self.policies = PolicyService(policies)
        self.documents = DocumentService(registry, root/'images')
        self.risk = RiskService()
        self.reviews = ReviewService()
    def get_claim(self, claim_id): return self.claims.get(claim_id)
    def get_policy(self, claim): return self.policies.get(claim.policyNumber)
    def get_documents(self, claim): return self.documents.list(claim)
    def get_document_content(self, claim, name):
        if name not in claim.documents:
            raise ServiceError('DOCUMENT_FORBIDDEN', 'Document is not attached to this claim.')
        return self.documents.content(claim.claimId, name)
    def evaluate_risk(self, claim, policy, documents): return self.risk.evaluate(claim, policy, documents)
    def apply_recommendation(self, event):
        claim = self.get_claim(event.data['claimId'])
        risk = self.evaluate_risk(claim, self.get_policy(claim), self.get_documents(claim))
        return self.claims.apply_recommendation(event, risk, self.reviews)
