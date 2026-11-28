"""Run visual claims through the existing Kafka worker and check correlated responses."""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4, uuid5, NAMESPACE_URL

from dotenv import load_dotenv
from models import Claim, CloudEvent, Recommendation, SUBMITTED, RECOMMENDATION
from mock_services import MockServices
from service_clients import HTTPServices

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')


def validate_fixtures(cases):
    services = MockServices(ROOT / 'data')
    for case in cases:
        claim = services.get_claim(case['claimId'])
        documents = services.get_documents(claim)
        risk = services.evaluate_risk(claim, services.get_policy(claim), documents)
        if not (risk.policyValid and risk.documentsComplete and not risk.evidenceVerified and not risk.autoEligible and abs(risk.score-case['expectedRiskScore']) < 1e-8):
            raise RuntimeError(f"Fixture risk checks differ for {claim.claimId}: {risk.model_dump()}")
        for d in documents:
            content = services.get_document_content(claim, d.name)
            if d.contentType != 'image/jpeg' or not content.startswith(b'\xff\xd8\xff'):
                raise RuntimeError(f'Invalid JPEG: {d.name}')
    print(f'Local validation: {len(cases)} claims passed (schema, registry, JPEG, risk and routing).', flush=True)
    return services


def check_result(case, event, status):
    """Hard integration assertions and a separate, deliberately limited LLM outcome check."""
    rec = Recommendation.model_validate(event.data)
    errors = []
    if event.type != RECOMMENDATION or event.source != '/agent-service': errors.append('unexpected CloudEvent type/source')
    if rec.claimId != case['claimId'] or rec.analysisRound != 1: errors.append('claim ID or analysis round mismatch')
    if rec.recommendation not in case['expectedRecommendations']: errors.append(f'unexpected recommendation {rec.recommendation}')
    if rec.policyValid is not True or rec.documentsComplete is not True: errors.append('policy or documents check failed')
    if rec.riskScore is None or abs(rec.riskScore-case['expectedRiskScore']) > 1e-8: errors.append('unexpected risk score')
    if status != case['expectedStatus']: errors.append(f'unexpected ClaimsService status {status}')
    data_agents = [a for a in rec.agents if a.agent == 'Data agent']
    visual_agents = [a for a in rec.agents if a.agent == 'Recommendation agent']
    if len(data_agents)!=1 or data_agents[0].outcome != case['expectedDataOutcome']: errors.append('Data agent missing or did not PASS')
    if len(visual_agents)!=1 or visual_agents[0].outcome not in ('PASS','FLAG'): errors.append('Recommendation agent missing or failed')
    if any(a.outcome=='FAIL' for a in rec.agents): errors.append('technical agent failure')
    if 'Agent-supported path; no automatic approval.' not in rec.riskReasons: errors.append('agent-supported routing reason missing')
    if not rec.summary.strip(): errors.append('empty summary')
    visual = visual_agents[0] if len(visual_agents)==1 else None
    outcome = visual.outcome if visual else None
    signal = 'NOT_EVALUATED' if errors else ('EXPECTED' if outcome in case['expectedRecommendationAgentOutcomes'] else 'UNEXPECTED')
    return {'claimId':case['claimId'],'category':case['category'],'image':case['image'],'workflow':'FAIL' if errors else 'PASS','errors':errors,'semanticSignal':signal,'recommendation':rec.recommendation,'riskScore':rec.riskScore,'dataAgentOutcome':data_agents[0].outcome if len(data_agents)==1 else None,'recommendationAgentOutcome':outcome,'claimsServiceStatus':status,'manualImageCheck':case['manualImageCheck'],'assessment':visual.note if visual else rec.summary,'event':event.model_dump(mode='json')}


def write_reports(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
    keys=['claimId','category','image','workflow','semanticSignal','recommendation','riskScore','dataAgentOutcome','recommendationAgentOutcome','claimsServiceStatus','errors','manualImageCheck','assessment']
    with (directory/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore'); writer.writeheader()
        for row in rows:
            writer.writerow({**row,'errors':'; '.join(row.get('errors',[]))})


def await_status(client, claim_id, timeout=15):
    deadline = time.monotonic()+timeout
    while True:
        status=client.request(f'/claims/{claim_id}/status')['status']
        if status!='SUBMITTED' or time.monotonic()>=deadline: return status
        time.sleep(.25)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only',action='store_true',help='No Kafka or API calls; check local fixtures')
    parser.add_argument('--claim',action='append',help='Optional claim ID to run; repeat for multiple claims')
    parser.add_argument('--delay',type=float,default=8,help='Seconds between claims to reduce API rate pressure')
    parser.add_argument('--timeout',type=float,default=180,help='Maximum seconds waiting for a recommendation per claim')
    args=parser.parse_args()
    if args.delay<0 or args.timeout<=0: parser.error('delay must be >=0 and timeout >0')
    cases=json.loads((ROOT/'visual_claim_expectations.json').read_text())
    if args.claim:
        known={c['claimId'] for c in cases}
        if set(args.claim)-known: parser.error('Unknown claim ID(s): '+', '.join(sorted(set(args.claim)-known)))
        cases=[c for c in cases if c['claimId'] in args.claim]
    local=validate_fixtures(cases)
    if args.validate_only: return 0
    from confluent_kafka import Consumer, Producer, TopicPartition
    from confluent_kafka.admin import AdminClient
    from main import KAFKA_SERVER, INPUT_TOPIC, OUTPUT_TOPIC, publish
    if INPUT_TOPIC==SUBMITTED: parser.error('Set KAFKA_TOPIC_PREFIX to your dedicated test prefix before running.')
    client=HTTPServices(os.getenv('MOCK_SERVICES_URL','http://127.0.0.1:8001'))
    if client.request('/health').get('status')!='ok': raise RuntimeError('Mock server is not healthy.')
    for case in cases:
        cid=case['claimId']
        claim=local.get_claim(cid)
        if client.get_claim(cid).model_dump()!=claim.model_dump(): raise RuntimeError(f'{cid}: mock snapshot differs; restart mock server.')
        if client.get_documents(claim)!=local.get_documents(claim): raise RuntimeError(f'{cid}: mock documents differ; restart mock server.')
        if client.request(f'/claims/{cid}/status')['status']!='SUBMITTED':
            raise RuntimeError(f'{cid}: already processed; restart mock_server.py before rerunning the suite.')
    metadata=AdminClient({'bootstrap.servers':KAFKA_SERVER}).list_topics(timeout=10)
    for topic in (INPUT_TOPIC,OUTPUT_TOPIC):
        if topic not in metadata.topics or metadata.topics[topic].error: raise RuntimeError(f'Kafka topic unavailable: {topic}')
    consumer=Consumer({'bootstrap.servers':KAFKA_SERVER,'group.id':'visual-suite-'+str(uuid4()),'enable.auto.commit':False,'auto.offset.reset':'error'})
    producer=Producer({'bootstrap.servers':KAFKA_SERVER,'enable.idempotence':True,'acks':'all'})
    directory=ROOT/'visual_test_results'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    rows=[]
    try:
        # Begin at explicit end offsets BEFORE sending any requests: no old outputs,
        # and no subscription/rebalance race. Match exact deterministic response IDs.
        starts=[]
        for p in sorted(metadata.topics[OUTPUT_TOPIC].partitions):
            tp=TopicPartition(OUTPUT_TOPIC,p)
            _, high=consumer.get_watermark_offsets(tp,timeout=10,cached=False)
            starts.append(TopicPartition(OUTPUT_TOPIC,p,high))
        consumer.assign(starts)
        print(f'Kafka: {INPUT_TOPIC} -> {OUTPUT_TOPIC}\nReports: {directory}',flush=True)
        for index,case in enumerate(cases,1):
            cid=case['claimId']; claim=local.get_claim(cid)
            incoming=CloudEvent.create(SUBMITTED,claim.model_dump(mode='json'),'/claims-service')
            expected_id=str(uuid5(NAMESPACE_URL,f'{incoming.source}:{incoming.id}:{RECOMMENDATION}'))
            print(f'[{index:02d}/{len(cases):02d}] {cid} ({case["category"]}) ...',flush=True)
            start=time.monotonic()
            try:
                publish(producer,INPUT_TOPIC,cid,incoming.model_dump_json().encode())
                deadline=time.monotonic()+args.timeout; output=None
                while time.monotonic()<deadline:
                    message=consumer.poll(min(1,max(0,deadline-time.monotonic())))
                    if message is None: continue
                    if message.error(): raise RuntimeError(str(message.error()))
                    try: payload=json.loads(message.value())
                    except (ValueError,UnicodeError): continue
                    if not isinstance(payload,dict) or payload.get('id')!=expected_id: continue
                    output=CloudEvent.model_validate(payload); break
                if output is None: raise TimeoutError('No correlated recommendation before timeout')
                row=check_result(case,output,await_status(client,cid))
            except Exception as exc:
                row={'claimId':cid,'category':case['category'],'image':case['image'],'workflow':'FAIL','semanticSignal':'NOT_EVALUATED','errors':[f'{type(exc).__name__}: {exc}'],'manualImageCheck':case['manualImageCheck']}
            row['inputEventId']=incoming.id; row['expectedOutputEventId']=expected_id
            row['elapsedSeconds']=round(time.monotonic()-start,2)
            rows.append(row); write_reports(rows,directory)
            print(f"  {row['workflow']} | {row.get('recommendation','-')} | visual={row.get('recommendationAgentOutcome','-')} | signal={row['semanticSignal']} | {row['elapsedSeconds']}s",flush=True)
            for err in row['errors']: print('  ERROR: '+err,flush=True)
            if index<len(cases): time.sleep(args.delay)
    except KeyboardInterrupt:
        print('\nInterrupted; completed results saved.',flush=True)
    finally:
        consumer.close()
        write_reports(rows,directory)
    passed=sum(r['workflow']=='PASS' for r in rows)
    unexpected=sum(r['semanticSignal']=='UNEXPECTED' for r in rows)
    print(f'\nWorkflow: {passed}/{len(cases)} passed; {len(rows)}/{len(cases)} completed.')
    print(f'Unexpected model-outcome signals: {unexpected}. Review the image notes for actual semantic quality.')
    print(f'JSON: {directory / "results.json"}\nCSV:  {directory / "results.csv"}')
    return 0 if passed==len(cases) and unexpected==0 else 1

if __name__=='__main__':
    sys.exit(main())
