"""End-to-end local simulation, no Kafka or API credentials required with --mock-llm."""
import argparse
import json
import logging
from pathlib import Path
from agent import ClaimWorkflow
from mock_services import MockServices
from demo_llm import DemoLLM
from llm import invoke_with_retry
from main import process_claim


def main():
    p=argparse.ArgumentParser(); p.add_argument('--engine',choices=['langgraph','direct'],default='langgraph')
    p.add_argument('--mock-llm',action='store_true'); p.add_argument('--claim',default='all')
    p.add_argument('--output',type=Path); p.add_argument('--scenario',choices=['consistent','inconsistent','error'],default='consistent')
    args=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    services=MockServices(); llm=DemoLLM(args.scenario) if args.mock_llm else invoke_with_retry
    workflow=ClaimWorkflow(services,llm,args.engine)
    ids=list(services.claims.claims) if args.claim=='all' else [args.claim]
    results=[]
    for claim_id in ids:
        incoming=services.claims.submission(claim_id)
        prior=len(llm.calls) if args.mock_llm else None
        out=process_claim(incoming.model_dump(mode='json'),workflow)
        status=services.apply_recommendation(out)
        result={'event':out.model_dump(mode='json'),'finalStatus':status,
                'modelMode':'SIMULATED' if args.mock_llm else 'LIVE_CONFIGURED',
                'engine':args.engine}
        if args.mock_llm: result['modelCalls']=llm.calls[prior:]
        results.append(result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.output: args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__': main()
