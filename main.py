"""Kafka worker; compatible with Horica CloudEvents contracts."""
import argparse
import json
import logging
import os
from uuid import uuid5, NAMESPACE_URL
from pydantic import ValidationError
from dotenv import load_dotenv
from models import SUBMITTED, RECOMMENDATION, CloudEvent, decode_submission, recommendation_event
from agent import ClaimWorkflow
from service_clients import HTTPServices
from mock_services import MockServices
from event_store import EventStore

load_dotenv()
logger=logging.getLogger(__name__)
KAFKA_SERVER=os.getenv('KAFKA_BOOTSTRAP_SERVERS','localhost:9092')
TOPIC_PREFIX=os.getenv('KAFKA_TOPIC_PREFIX','')
INPUT_TOPIC=TOPIC_PREFIX+SUBMITTED
OUTPUT_TOPIC=TOPIC_PREFIX+RECOMMENDATION


def process_claim(payload, workflow, store=None):
    incoming, claim=decode_submission(payload)
    if store:
        cached=store.get(incoming)
        if cached: return cached
    result=workflow.run(claim)['result']
    output=recommendation_event(incoming,result)
    if store: store.put(incoming,output)
    return output


def publish(producer, topic, key, value):
    errors=[]
    def on_delivery(err,msg):
        if err is not None: errors.append(str(err))
    producer.produce(topic=topic,key=key,value=value,on_delivery=on_delivery)
    remaining=producer.flush(15)
    if remaining or errors: raise RuntimeError('Kafka delivery not confirmed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mock-llm',action='store_true',help='Explicit simulated model responses, not live AI')
    parser.add_argument('--engine',choices=['langgraph','direct'],default='langgraph')
    parser.add_argument('--apply-mock',action='store_true',help='Also apply recommendation to mock ClaimsService for local demos')
    parser.add_argument('--local-services',action='store_true',help='Use in-process mocks instead of mock HTTP APIs')
    parser.add_argument('--real-services',action='store_true',help='Use the real Claims, Policy, Document and Risk services (see real_services.py)')
    parser.add_argument('--db',default=os.getenv('EVENT_DB','agent_events.sqlite3'))
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    from confluent_kafka import Consumer, Producer
    from llm import invoke_with_retry
    from demo_llm import DemoLLM
    if args.real_services:
        from real_services import RealServices
        services=RealServices.from_env()
    else:
        services=MockServices() if args.local_services else HTTPServices(os.getenv('MOCK_SERVICES_URL','http://127.0.0.1:8001'))
    workflow=ClaimWorkflow(services,DemoLLM() if args.mock_llm else invoke_with_retry,args.engine)
    store=EventStore(args.db)
    consumer=Consumer({'bootstrap.servers':KAFKA_SERVER,'group.id':os.getenv('KAFKA_GROUP_ID','agent-service'),
        'auto.offset.reset':'earliest','enable.auto.commit':False,'max.poll.interval.ms':900000})
    producer=Producer({'bootstrap.servers':KAFKA_SERVER,'enable.idempotence':True,'acks':'all'})
    consumer.subscribe([INPUT_TOPIC])
    logger.info('Listening on %s (engine=%s, simulated_llm=%s)',INPUT_TOPIC,args.engine,args.mock_llm)
    try:
        while True:
            msg=consumer.poll(1)
            if msg is None: continue
            if msg.error():
                logger.error('Kafka consumer error: %s',msg.error().code()); continue
            try:
                payload=json.loads(msg.value().decode('utf-8'))
                if not isinstance(payload,dict): raise ValueError('Expected JSON object')
                output=process_claim(payload,workflow,store)
            except (ValueError,ValidationError,UnicodeError,AttributeError) as exc:
                # Bad event is not a valid claim. Publish metadata only, avoid PII in DLQ.
                failure=CloudEvent.create(SUBMITTED+'.dlq',{'reason':'INVALID_EVENT','partition':msg.partition(),
                    'offset':msg.offset()},'/agent-service',str(uuid5(NAMESPACE_URL,f'{msg.topic()}:{msg.partition()}:{msg.offset()}')))
                publish(producer,INPUT_TOPIC+'.dlq',str(msg.offset()),failure.model_dump_json().encode())
                logger.warning('Malformed input sent to DLQ (partition=%s offset=%s)',msg.partition(),msg.offset())
            else:
                publish(producer,OUTPUT_TOPIC,output.data['claimId'],output.model_dump_json().encode())
                if args.apply_mock:
                    logger.info('Mock ClaimsService status: %s',services.apply_recommendation(output))
                logger.info('Published claim=%s round=%s action=%s event=%s',output.data['claimId'],output.data['analysisRound'],output.data['recommendation'],output.id)
            # Never commit if publishing or applying the mock decision failed.
            committed=consumer.commit(message=msg,asynchronous=False)
            if committed and any(part.error is not None for part in committed):
                raise RuntimeError("Kafka offset commit failed")
    except KeyboardInterrupt: logger.info('Stopping AgentService')
    finally:
        consumer.close(); store.close()

if __name__=='__main__': main()
