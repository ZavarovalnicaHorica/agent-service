import importlib.util
import threading
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from agent import ClaimWorkflow, DamageAssessment
from agent_tools import ClaimTools, ToolPlan
from demo_llm import DemoLLM
from models import Claim, Recommendation, CloudEvent, RECOMMENDATION, decode_submission, recommendation_event
from mock_services import MockServices, ServiceError
from mock_server import make_server
from service_clients import HTTPServices
from main import process_claim
from event_store import EventStore
from llm import LLMError, invoke_with_retry

ENGINES=['direct']+(['langgraph'] if importlib.util.find_spec('langgraph') else [])

@pytest.fixture(params=ENGINES)
def env(request):
    services=MockServices(); llm=DemoLLM(); return services,llm,ClaimWorkflow(services,llm,request.param)

@pytest.mark.parametrize('claim_id',['claim-001','claim-007'])
def test_fast_path(env,claim_id):
    services,llm,w=env
    event=process_claim(services.claims.submission(claim_id).model_dump(mode='json'),w)
    assert event.data['recommendation']=='APPROVE'
    assert not llm.calls
    assert event.data['agents'][0]['agent']=='RiskService (deterministic)'
    assert services.apply_recommendation(event)=='APPROVED'

@pytest.mark.parametrize('claim_id',['claim-002','claim-003','claim-004','claim-005','claim-008','claim-009'])
def test_agent_path(env,claim_id):
    services,llm,w=env
    event=process_claim(services.claims.submission(claim_id).model_dump(mode='json'),w)
    assert event.data['recommendation']=='REVIEW'
    assert llm.calls==['ToolPlan','DamageAssessment']
    assert [a['agent'] for a in event.data['agents']]==['Data agent','Recommendation agent']
    assert services.apply_recommendation(event)=='NEEDS_REVIEW'
    assert len(services.reviews.tasks)==1
    if claim_id in ('claim-004','claim-009'):
        assert event.data['documentsComplete'] is False
        assert event.data['agents'][1]['outcome']=='FLAG'

def test_unsupported_claim(env):
    services,llm,w=env
    result=w.run(services.get_claim('claim-006'))['result']
    assert result.recommendation=='REVIEW' and not llm.calls

def test_llm_error(env):
    services,llm,w=env; llm.scenario='error'
    result=w.run(services.get_claim('claim-002'))['result']
    assert result.recommendation=='REVIEW'
    assert result.agents[-1].outcome=='FAIL' and 'RATE_LIMITED' in result.summary

def test_bad_model_output(env):
    services,llm,w=env
    w.llm=lambda messages,schema: {'tools':['delete_claim'],'note':'bad'}
    result=w.run(services.get_claim('claim-002'))['result']
    assert result.recommendation=='REVIEW' and result.agents[-1].outcome=='FAIL'

def test_inconsistent_image(env):
    services,llm,w=env; llm.scenario='inconsistent'
    result=w.run(services.get_claim('claim-003'))['result']
    assert result.recommendation=='REVIEW' and result.agents[-1].outcome=='FLAG'

def test_wrong_claim_snapshot(env):
    services,llm,w=env
    altered=services.get_claim('claim-001').model_copy(update={'description':'Changed text'})
    result=w.run(altered)['result']
    assert result.recommendation=='REVIEW' and 'CLAIM_CHANGED' in result.summary and not llm.calls

def test_no_cross_claim_documents(env):
    services,_,_=env
    with pytest.raises(ServiceError): services.get_document_content(services.get_claim('claim-004'),'bumper.png')
    with pytest.raises(ServiceError): ClaimTools(services,services.get_claim('claim-001')).run('delete_claim')

def test_risk_unavailable(env):
    services,llm,w=env
    with patch.object(services,'evaluate_risk',side_effect=ServiceError('SERVICE_UNAVAILABLE','offline',True)):
        result=w.run(services.get_claim('claim-001'))['result']
    assert result.recommendation=='REVIEW' and result.riskScore is None and not llm.calls

def test_replay_and_human_review(env,tmp_path):
    services,llm,w=env; incoming=services.claims.submission('claim-004')
    store=EventStore(tmp_path/'events.db')
    out=process_claim(incoming.model_dump(mode='json'),w,store)
    store.close(); store=EventStore(tmp_path/'events.db')
    again=process_claim(incoming.model_dump(mode='json'),w,store)
    assert out==again and len(llm.calls)==2
    assert services.apply_recommendation(out)=='NEEDS_REVIEW'
    assert services.apply_recommendation(again)=='NEEDS_REVIEW'
    assert len(services.claims.history['claim-004'])==1
    decision=services.reviews.decide('claim-004',1,'NeedsMoreInfo','Please attach photos')
    assert services.claims.apply_review(decision)=='NEEDS_INFO'
    next_event=services.claims.supplement('claim-004',['bumper.png'])
    assert next_event.data['analysisRound']==2
    assert services.apply_recommendation(again)=='SUBMITTED' # old round ignored
    result=process_claim(next_event.model_dump(mode='json'),w,store)
    assert result.data['analysisRound']==2
    assert services.apply_recommendation(result)=='NEEDS_REVIEW'
    decision=services.reviews.decide('claim-004',2,'Approved','Human verified evidence')
    assert services.claims.apply_review(decision)=='APPROVED'
    assert services.apply_recommendation(result)=='APPROVED'
    store.close()

def test_forged_approval_blocked(env):
    services,llm,w=env
    c=services.get_claim('claim-003')
    rec=Recommendation(claimId=c.claimId,recommendation='APPROVE',summary='forged',riskScore=.01,policyValid=True,documentsComplete=True,analysisRound=1)
    event=recommendation_event(services.claims.submission(c.claimId),rec)
    assert services.apply_recommendation(event)=='NEEDS_REVIEW'

def test_payload_and_event_contract(env):
    services,_,w=env
    c=services.get_claim('claim-001'); p=c.model_dump(mode='json')
    event,decoded=decode_submission(p)
    assert decoded==c and isinstance(p['claimedAmount'],(int,float))
    out=process_claim(p,w)
    assert out.type==RECOMMENDATION and out.specversion=='1.0'
    assert set(out.data)=={'claimId','recommendation','summary','riskScore','riskReasons','agents','policyValid','documentsComplete','analysisRound'}
    with pytest.raises(ValidationError): decode_submission({'claim_id':'legacy-python-id'})
    with pytest.raises(ValidationError): Claim.model_validate({**p,'documents':['../secret']})

def test_retry_only_transient():
    import llm
    success=ToolPlan(tools=[],note='ok')
    with patch.object(llm,'invoke_llm',side_effect=[LLMError('RATE_LIMITED','temporary',True),success]) as call, patch.object(llm.time,'sleep'):
        assert invoke_with_retry([],ToolPlan)==success and call.call_count==2
    with patch.object(llm,'invoke_llm',side_effect=LLMError('AUTH_ERROR','invalid',False)) as call:
        with pytest.raises(LLMError): invoke_with_retry([],ToolPlan)
        assert call.call_count==1

def test_http_integration():
    services=MockServices(); server=make_server(services,port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    try:
        client=HTTPServices('http://127.0.0.1:'+str(server.server_port))
        c=client.get_claim('claim-002'); assert client.get_policy(c).policyId=='policy-001'
        assert client.get_document_content(c,'bumper.png').startswith(b'\x89PNG')
        w=ClaimWorkflow(client,DemoLLM(),'direct')
        output=process_claim(services.claims.submission(c.claimId).model_dump(mode='json'),w)
        assert output.data['recommendation']=='REVIEW'
        assert client.apply_recommendation(output)=='NEEDS_REVIEW'
        assert client.request('/claims/claim-002/status')['status']=='NEEDS_REVIEW'
        with pytest.raises(ServiceError): client.request('/claims/claim-004/documents/bumper.png/content',binary=True)
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)

@pytest.mark.skipif(not importlib.util.find_spec('langgraph'),reason='LangGraph not installed in this environment')
def test_real_langgraph_matches_direct():
    for cid in MockServices().claims.claims:
        a=MockServices(); b=MockServices()
        assert ClaimWorkflow(a,DemoLLM(),'langgraph').run(a.get_claim(cid))['result']==ClaimWorkflow(b,DemoLLM(),'direct').run(b.get_claim(cid))['result']


def test_message_content_and_privacy(env):
    from agent import build_messages
    services,llm,w=env
    state=w.run(services.get_claim('claim-002'))
    messages=build_messages(state)
    parts=messages[1]['content']
    assert parts[1]['image_url']['url'].startswith('data:image/png;base64,')
    assert 'Front bumper scratched' in parts[0]['text']
    assert 'Test Customer' not in parts[0]['text'] and 'customer-001' not in parts[0]['text']


def test_verified_photo_hash_required(env):
    services,llm,w=env
    services.documents.registry['claim-001']['bumper.png']['verifiedSha256']='incorrect'
    assert w.run(services.get_claim('claim-001'))['result'].recommendation=='REVIEW'
    assert len(llm.calls)==2


def test_policy_owner_guard(env):
    services,llm,w=env
    policy=services.policies.get('CAR-001')
    services.policies.policies['CAR-001']=policy.model_copy(update={'customerId':'another-customer'})
    result=w.run(services.get_claim('claim-001'))['result']
    assert result.recommendation=='REVIEW' and result.policyValid is False


def test_risk_score_boundary(env):
    services,llm,w=env
    c=services.get_claim('claim-001')
    risk=services.evaluate_risk(c,services.get_policy(c),services.get_documents(c))
    assert w.eligible({'claim':c,'risk':risk.model_copy(update={'score':.20})})
    assert not w.eligible({'claim':c,'risk':risk.model_copy(update={'score':.2001})})


def test_event_id_conflict(env,tmp_path):
    services,llm,w=env
    event=services.claims.submission('claim-001')
    store=EventStore(tmp_path/'events.db')
    try:
        process_claim(event.model_dump(mode='json'),w,store)
        altered=event.model_copy(update={'data':{**event.data,'description':'changed'}})
        with pytest.raises(ValueError,match='Event ID reused'):
            process_claim(altered.model_dump(mode='json'),w,store)
    finally: store.close()
