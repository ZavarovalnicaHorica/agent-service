"""Deterministic mock risk rules. No LLM and no mutation of claims."""
from decimal import Decimal
from models import Claim, Policy, Document, RiskResult

MAX_AMOUNT = Decimal('300')
MAX_RISK = 0.20
SUPPORTED_IMAGES = {'image/jpeg', 'image/png'}
MAX_IMAGES = 3   # Groq Qwen default; conservative for all providers.
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 10 * 1024 * 1024


def evaluate_risk(claim: Claim, policy: Policy | None, documents: list[Document]) -> RiskResult:
    reasons = []
    points = Decimal('0.05')  # illustrative mock scoring, not actuarial risk
    policy_valid = bool(policy and claim.incidentDate and claim.customerId
        and policy.active and policy.type == 'CAR' and policy.coversVehicleDamage
        and policy.customerId == claim.customerId
        and (not claim.policyId or claim.policyId == policy.policyId)
        and (not claim.policyNumber or claim.policyNumber == policy.policyNumber)
        and policy.validFrom <= claim.incidentDate <= policy.validTo)
    if not policy_valid:
        reasons.append('Policy invalid, unverified, wrong owner or coverage not applicable.')
        points += Decimal('0.55')
    by_name = {d.name: d for d in documents}
    complete = bool(claim.documents and len(claim.documents) <= MAX_IMAGES
        and len(by_name) == len(claim.documents)
        and set(by_name) == set(claim.documents)
        and all(d.available and d.contentType in SUPPORTED_IMAGES and 0 < d.size <= MAX_IMAGE_BYTES for d in documents)
        and sum(d.size for d in documents) <= MAX_TOTAL_IMAGE_BYTES)
    if not complete:
        reasons.append('Required image evidence is missing, unsupported or exceeds limits.')
        points += Decimal('0.30')
    verified = complete and all(d.evidenceVerified for d in documents)
    if complete and not verified:
        reasons.append('Visual evidence needs semantic assessment; presence alone is insufficient.')
        points += Decimal('0.15')
    if claim.type != 'CAR':
        reasons.append('Only vehicle damage claims (CAR) are supported.')
        points += Decimal('0.40')
    if claim.claimedAmount is None or claim.currency != 'EUR':
        reasons.append('Amount or EUR currency not verified.')
        points += Decimal('0.40')
    elif claim.claimedAmount > MAX_AMOUNT:
        reasons.append('Claim amount exceeds EUR 300.')
        points += Decimal('0.25')
    if not claim.description.strip():
        reasons.append('Claim description is missing.')
        points += Decimal('0.20')
    score = float(min(points, Decimal('1')))
    eligible = (policy_valid and complete and verified and claim.type == 'CAR'
        and claim.claimedAmount is not None and claim.claimedAmount <= MAX_AMOUNT
        and claim.currency == 'EUR' and bool(claim.description.strip()) and score <= MAX_RISK)
    return RiskResult(score=score, reasons=reasons or ['All mock business checks passed.'],
        policyValid=policy_valid, documentsComplete=complete, autoEligible=eligible,
        evidenceVerified=verified)
