"""Publish fixture claims using the team's CloudEvents envelope (or print JSON)."""
import argparse
import json
from pathlib import Path
from dotenv import load_dotenv
import os
from main import INPUT_TOPIC, KAFKA_SERVER, publish
from service_clients import HTTPServices
from urllib.parse import quote
from models import Claim, CloudEvent, SUBMITTED

if __name__=='__main__':
    load_dotenv()
    p=argparse.ArgumentParser(); p.add_argument('claim',nargs='?',default='claim-002'); p.add_argument('--print-only',action='store_true'); p.add_argument('--from-mock',action='store_true',help='Fetch current claim round from mock server')
    args=p.parse_args()
    root=Path(__file__).resolve().parent/'data'/'claims'
    path=(root/(args.claim+'.json')).resolve()
    if not path.is_relative_to(root.resolve()): p.error('invalid fixture name')
    if args.from_mock:
        client=HTTPServices(os.getenv('MOCK_SERVICES_URL','http://127.0.0.1:8001'))
        event=CloudEvent.model_validate(client.request('/claims/'+quote(args.claim,safe='')+'/submission'))
        claim=Claim.model_validate(event.data)
    else:
        claim=Claim.model_validate_json(path.read_text())
        event=CloudEvent.create(SUBMITTED,claim.model_dump(mode='json'),'/claims-service')
    if args.print_only: print(event.model_dump_json(indent=2))
    else:
        from confluent_kafka import Producer
        producer=Producer({'bootstrap.servers':KAFKA_SERVER,'enable.idempotence':True,'acks':'all'})
        publish(producer,INPUT_TOPIC,claim.claimId,event.model_dump_json().encode())
        print(f'Published {claim.claimId} to {INPUT_TOPIC}; event ID {event.id}')
