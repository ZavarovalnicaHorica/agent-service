"""HTTP adapter for local mock APIs. REST contracts here are provisional.
Kafka event shapes are the team's published contracts, unlike these mock HTTP paths.
"""
import json
import time
from urllib.parse import quote
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from pydantic import ValidationError
from models import Claim, Policy, Document, RiskResult
from mock_services import ServiceError
from risk_service import MAX_IMAGE_BYTES

class HTTPServices:
    def __init__(self, base_url='http://127.0.0.1:8001', timeout=10):
        self.base_url, self.timeout = base_url.rstrip('/'), timeout

    def request(self, path, data=None, binary=False):
        for attempt in range(2):
            try:
                body = None if data is None else json.dumps(data).encode('utf-8')
                req = Request(self.base_url+path, data=body, headers={'Content-Type':'application/json'},
                              method='GET' if body is None else 'POST')
                with urlopen(req,timeout=self.timeout) as response:
                    limit = MAX_IMAGE_BYTES if binary else 1024*1024
                    result = response.read(limit+1)
                    if len(result)>limit:
                        raise ServiceError('RESPONSE_SIZE','Service response exceeds size limit.')
                    return result if binary else json.loads(result)
            except HTTPError as exc:
                retryable = exc.code in (408,429,500,502,503,504)
                error = ServiceError('HTTP_'+str(exc.code),'Mock service request failed.',retryable)
            except (URLError,TimeoutError,ConnectionError) as exc:
                error = ServiceError('SERVICE_UNAVAILABLE','Mock service unavailable.',True)
            except (ValueError,ValidationError) as exc:
                raise ServiceError('INVALID_SERVICE_RESPONSE','Invalid mock service response.') from exc
            if not error.retryable or attempt == 1:
                raise error
            time.sleep(0.2)

    def get_claim(self, claim_id):
        return Claim.model_validate(self.request('/claims/'+quote(claim_id,safe='')))
    def get_policy(self, claim):
        if not claim.policyNumber: return None
        raw = self.request('/policies/'+quote(claim.policyNumber,safe=''))
        return Policy.model_validate(raw) if raw is not None else None
    def get_documents(self, claim):
        return [Document.model_validate(d) for d in self.request('/claims/'+quote(claim.claimId,safe='')+'/documents')]
    def get_document_content(self, claim, name):
        if name not in claim.documents:
            raise ServiceError('DOCUMENT_FORBIDDEN','Not attached to claim.')
        return self.request('/claims/'+quote(claim.claimId,safe='')+'/documents/'+quote(name,safe='')+'/content',binary=True)
    def evaluate_risk(self, claim, policy, documents):
        return RiskResult.model_validate(self.request('/risk/evaluate',{'claim':claim.model_dump(mode='json'),
            'policy':policy.model_dump(mode='json') if policy else None,
            'documents':[d.model_dump(mode='json') for d in documents]}))
    def apply_recommendation(self, event):
        return self.request('/recommendations',event.model_dump(mode='json'))['status']
