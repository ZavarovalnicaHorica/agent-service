"""Network adapter for the real Horica services, used with `python main.py --real-services`.

Same interface as MockServices and HTTPServices (get_claim, get_policy, get_documents,
get_document_content, evaluate_risk), so the workflow does not change. Every call only reads:
the agent never changes a claim, it only publishes its recommendation to Kafka.

- ClaimsService   REST  GET /claims/{id}
- PolicyService   REST  GET /policies/{number}, POST /policies/{number}/coverage-check
- DocumentService REST  GET /api/documents/claim/{claimId}, GET /api/documents/{id}
- RiskService     gRPC  EvaluateRisk over TLS with a service token (risk-service/contracts)

REST calls use the token of the AgentService account (role AGENT) from auth-service.
"""
import json
import logging
import os
import threading
import time
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from pydantic import ValidationError

from mock_services import ServiceError
from models import Claim, Document, Policy, RiskResult
from risk_service import MAX_IMAGE_BYTES, SUPPORTED_IMAGES

logger = logging.getLogger(__name__)

# Which PolicyService coverage code a claim of each type is checked against.
DEFAULT_COVERAGE_CODES = {'CAR': 'COLLISION', 'HOME': 'WATER_DAMAGE', 'TRAVEL': 'BAGGAGE_LOSS', 'HEALTH': 'MEDICAL_COSTS'}
MAX_JSON_BYTES = 1024 * 1024


class ServiceToken:
    """Signs in to auth-service with the AgentService account and renews the token before it expires."""

    def __init__(self, auth_url, email, password, timeout=10):
        if not email or not password:
            raise ValueError('AGENT_EMAIL and AGENT_PASSWORD are required for --real-services.')
        self.auth_url, self.email, self.password, self.timeout = auth_url.rstrip('/'), email, password, timeout
        self._token, self._expires_at = None, 0.0
        self._lock = threading.Lock()

    def get(self, force=False):
        with self._lock:
            if force or not self._token or time.time() > self._expires_at - 60:
                self._login()
            return self._token

    def _login(self):
        body = json.dumps({'email': self.email, 'password': self.password}).encode('utf-8')
        request = Request(self.auth_url + '/auth/login', data=body, method='POST',
                          headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read(MAX_JSON_BYTES))
        except HTTPError as exc:
            raise ServiceError('AUTH_' + str(exc.code), 'AgentService could not sign in.', exc.code >= 500) from None
        except (URLError, TimeoutError, ConnectionError):
            raise ServiceError('AUTH_UNAVAILABLE', 'auth-service is unavailable.', True) from None
        self._token = data['accessToken']
        self._expires_at = time.time() + int(data.get('expiresIn', 300))
        logger.info('Signed in to auth-service as %s', self.email)


class RealServices:
    def __init__(self, claims_url, policies_url, documents_url, token, risk_client, coverage_codes=None, timeout=10):
        self.claims_url = claims_url.rstrip('/')
        self.policies_url = policies_url.rstrip('/')
        self.documents_url = documents_url.rstrip('/')
        self.token, self.risk_client, self.timeout = token, risk_client, timeout
        self.coverage_codes = coverage_codes or DEFAULT_COVERAGE_CODES
        self._document_ids = {}

    @classmethod
    def from_env(cls):
        token = ServiceToken(os.getenv('AUTH_URL', 'http://localhost:8081'),
                             os.getenv('AGENT_EMAIL', ''), os.getenv('AGENT_PASSWORD', ''))
        return cls(os.getenv('CLAIMS_URL', 'http://localhost:5081'),
                   os.getenv('POLICIES_URL', 'http://localhost:5083'),
                   os.getenv('DOCUMENTS_URL', 'http://localhost:5082'),
                   token, RiskAdapter.from_env())

    # ----- HTTP -----

    def _request(self, url, data=None, binary=False, not_found_ok=False):
        for attempt in range(3):
            force_login = False
            try:
                body = None if data is None else json.dumps(data).encode('utf-8')
                headers = {'Authorization': 'Bearer ' + self.token.get(), 'Accept': '*/*' if binary else 'application/json'}
                if body is not None:
                    headers['Content-Type'] = 'application/json'
                request = Request(url, data=body, headers=headers, method='GET' if body is None else 'POST')
                with urlopen(request, timeout=self.timeout) as response:
                    limit = MAX_IMAGE_BYTES if binary else MAX_JSON_BYTES
                    result = response.read(limit + 1)
                    if len(result) > limit:
                        raise ServiceError('RESPONSE_SIZE', 'Service response exceeds size limit.')
                    return result if binary else json.loads(result)
            except HTTPError as exc:
                if exc.code == 404 and not_found_ok:
                    return None
                force_login = exc.code == 401
                retryable = exc.code in (401, 408, 429, 500, 502, 503, 504)
                error = ServiceError('HTTP_' + str(exc.code), f'Service request failed ({exc.code}).', retryable)
            except (URLError, TimeoutError, ConnectionError):
                error = ServiceError('SERVICE_UNAVAILABLE', 'Service unavailable.', True)
            except ValueError as exc:
                raise ServiceError('INVALID_SERVICE_RESPONSE', 'Invalid service response.') from exc
            if not error.retryable or attempt == 2:
                raise error
            if force_login:
                self.token.get(force=True)
            time.sleep(0.5 * (attempt + 1))

    # ----- ClaimsService -----

    def get_claim(self, claim_id):
        dto = self._request(self.claims_url + '/claims/' + quote(claim_id, safe=''))
        try:
            return Claim.model_validate({
                'claimId': dto['id'],
                'policyNumber': dto.get('policyNumber'),
                # ClaimsService sends the policy number as policyId in its events.
                'policyId': dto.get('policyNumber'),
                'customerId': dto.get('customerId'),
                'claimant': dto.get('claimant'),
                'type': dto.get('type'),
                'incidentDate': dto.get('incidentDate'),
                'claimedAmount': dto.get('amount'),
                'currency': dto.get('currency'),
                'description': dto.get('description') or '',
                'documents': [d['name'] for d in dto.get('documents', [])],
                'analysisRound': dto.get('analysisRound', 1),
                'reanalysis': dto.get('analysisRound', 1) > 1,
            })
        except (KeyError, TypeError, ValidationError) as exc:
            raise ServiceError('INVALID_SERVICE_RESPONSE', 'Invalid ClaimsService response.') from exc

    # ----- PolicyService -----

    def get_policy(self, claim):
        if not claim.policyNumber:
            return None
        number = quote(claim.policyNumber, safe='')
        raw = self._request(self.policies_url + '/policies/' + number, not_found_ok=True)
        if raw is None:
            return None
        valid, covered = False, False
        if claim.incidentDate is not None:
            code = self.coverage_codes.get((claim.type or raw.get('type') or '').upper(), 'COLLISION')
            check = self._request(self.policies_url + '/policies/' + number + '/coverage-check',
                                  {'incidentDate': claim.incidentDate.isoformat(), 'coverageCode': code})
            valid, covered = bool(check.get('policyValid')), bool(check.get('covered'))
        try:
            return Policy.model_validate({
                'policyId': raw['number'], 'policyNumber': raw['number'], 'customerId': raw['holderId'],
                'type': raw.get('type') or 'CAR', 'validFrom': raw['validFrom'], 'validTo': raw['validTo'],
                # Both facts come from PolicyService's coverage check on the incident date.
                'active': valid, 'coversVehicleDamage': covered,
            })
        except (KeyError, ValidationError) as exc:
            raise ServiceError('INVALID_SERVICE_RESPONSE', 'Invalid PolicyService response.') from exc

    # ----- DocumentService -----

    def get_documents(self, claim):
        raw = self._request(self.documents_url + '/api/documents/claim/' + quote(claim.claimId, safe=''))
        latest = {}
        for item in sorted(raw or [], key=lambda d: d.get('uploadedAt') or ''):
            latest[item.get('fileName')] = item
        documents = []
        for name in claim.documents:
            item = latest.get(name)
            if item is None:
                # Listed on the claim but not uploaded (yet).
                documents.append(Document(name=name, contentType='application/octet-stream', size=0, available=False))
                continue
            self._document_ids[(claim.claimId, name)] = item['id']
            documents.append(Document(name=name, contentType=(item.get('contentType') or '').lower(),
                                      size=int(item.get('fileSize') or 0), available=True))
        return documents

    def get_document_content(self, claim, name):
        if name not in claim.documents:
            raise ServiceError('DOCUMENT_FORBIDDEN', 'Not attached to claim.')
        if (claim.claimId, name) not in self._document_ids:
            self.get_documents(claim)
        document_id = self._document_ids.get((claim.claimId, name))
        if document_id is None:
            raise ServiceError('DOCUMENT_NOT_FOUND', 'Document not uploaded.')
        return self._request(self.documents_url + '/api/documents/' + quote(str(document_id), safe=''), binary=True)

    # ----- RiskService -----

    def evaluate_risk(self, claim, policy, documents):
        policy_valid = bool(policy is not None and policy.active and policy.customerId == claim.customerId)
        covered = bool(policy is not None and policy.coversVehicleDamage)
        present = any(d.available for d in documents)
        complete = bool(claim.documents) and bool(documents) and all(d.available for d in documents)
        images = [d for d in documents if d.available and d.contentType in SUPPORTED_IMAGES]
        # Photos count as verified only after the recommendation agent compared them with the description
        # (see AGENT_TRUST_VISUAL_CHECK in agent.py). Other files (PDF) are not checked visually.
        verified = complete and bool(images) and all(d.evidenceVerified for d in images)
        return self.risk_client.evaluate(claim, policy_valid, covered, present, complete, verified)


class RiskAdapter:
    """Builds the RiskService gRPC request from the collected facts and maps the answer to RiskResult."""

    def __init__(self, client, contract):
        self.client, self.contract = client, contract

    @classmethod
    def from_env(cls):
        import risk_assessment_pb2 as contract
        from risk_client import RiskGrpcClient

        token = os.getenv('RISK_AGENT_TOKEN', '')
        ca_path = os.getenv('RISK_CA_FILE')
        root = Path(ca_path).read_bytes() if ca_path else None
        client = RiskGrpcClient(os.getenv('RISK_TARGET', 'localhost:7262'), token,
                                timeout_seconds=float(os.getenv('RISK_TIMEOUT_SECONDS', '5')), root_certificates=root)
        return cls(client, contract)

    def evaluate(self, claim, policy_valid, covered, present, complete, verified):
        from risk_client import RiskReviewRequired

        c = self.contract
        amount = claim.claimedAmount if claim.claimedAmount is not None else Decimal('0')
        request = c.EvaluateRiskRequest(
            claim_id=claim.claimId,
            analysis_round=claim.analysisRound,
            amount=c.ClaimAmount(amount_minor_units=int((amount * 100).to_integral_value()),
                                 currency_code=claim.currency or 'EUR'),
            policy=c.PolicyFacts(policy_valid=policy_valid, covered=covered),
            evidence=c.EvidenceFacts(evidence_present=present, documents_complete=complete, evidence_verified=verified),
        )
        try:
            response = self.client.evaluate(request)
        except RiskReviewRequired as exc:
            # No score: the workflow turns this into a REVIEW recommendation with the error code.
            raise ServiceError(exc.code, str(exc), False) from None
        return RiskResult(
            score=response.score,
            reasons=[f'{r.code}: {r.description}' for r in response.reasons],
            policyValid=policy_valid and covered,
            documentsComplete=complete,
            autoEligible=response.auto_eligible,
            evidenceVerified=verified,
            rulesVersion=response.rules_version,
        )
