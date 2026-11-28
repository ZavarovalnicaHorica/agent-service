"""Run all mock business services over local HTTP (no external teammate code)."""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote
from pydantic import ValidationError
from models import CloudEvent, Claim, Policy, Document
from mock_services import MockServices, ServiceError
from agent import detect_image_mime


def make_server(services=None, host='127.0.0.1', port=8001):
    services = services or MockServices()
    lock = threading.RLock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Avoid printing claim IDs, file names or request paths.
            pass
        def respond(self, value, status=200, mime='application/json'):
            body = value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def parts(self):
            return [unquote(s) for s in urlsplit(self.path).path.strip('/').split('/')]
        def get_json(self):
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= 1024*1024: raise ValueError('invalid request size')
            return json.loads(self.rfile.read(size))
        def do_GET(self):
            try:
                with lock:
                    p=self.parts()
                    if p==['health']: return self.respond({'status':'ok','mode':'mock'})
                    if len(p)==2 and p[0]=='policies':
                        policy=services.policies.get(p[1]); return self.respond(policy.model_dump(mode='json') if policy else None)
                    if len(p)>=2 and p[0]=='claims':
                        claim=services.get_claim(p[1])
                        if len(p)==2: return self.respond(claim.model_dump(mode='json'))
                        if p[2:]==['status']: return self.respond({'status':services.claims.status[p[1]],'analysisRound':claim.analysisRound})
                        if p[2:]==['history']: return self.respond(services.claims.history[p[1]])
                        if p[2:]==['documents']: return self.respond([d.model_dump(mode='json') for d in services.get_documents(claim)])
                        if len(p)==5 and p[2]=='documents' and p[4]=='content':
                            content=services.get_document_content(claim,p[3]); return self.respond(content,mime=detect_image_mime(content))
                        if p[2:]==['submission']: return self.respond(services.claims.submission(p[1]).model_dump(mode='json'))
                    if p==['reviews']: return self.respond(list(services.reviews.tasks.values()))
                    return self.respond({'error':'NOT_FOUND'},404)
            except ServiceError as exc: return self.respond({'error':exc.code},404)
            except (ValueError,KeyError): return self.respond({'error':'INVALID_REQUEST'},400)
        def do_POST(self):
            try:
                with lock:
                    p=self.parts(); data=self.get_json()
                    if p==['risk','evaluate']:
                        claim=Claim.model_validate(data['claim']); policy=Policy.model_validate(data['policy']) if data.get('policy') else None
                        documents=[Document.model_validate(d) for d in data['documents']]
                        # Risk calculation is pure. Caller supplied checks are re-read at final approval.
                        return self.respond(services.evaluate_risk(claim,policy,documents).model_dump(mode='json'))
                    if p==['recommendations']:
                        event=CloudEvent.model_validate(data); return self.respond({'status':services.apply_recommendation(event)})
                    if p==['reviews','decision']:
                        claim=services.get_claim(data['claimId'])
                        if services.claims.status[claim.claimId]!='NEEDS_REVIEW' or data['analysisRound']!=claim.analysisRound:
                            raise ValueError('wrong review round')
                        event=services.reviews.decide(claim.claimId,claim.analysisRound,data['decision'],data['reason'])
                        return self.respond({'status':services.claims.apply_review(event),'event':event.model_dump(mode='json')})
                    if p==['claims','supplement']:
                        return self.respond(services.claims.supplement(data['claimId'],data['documents']).model_dump(mode='json'))
                    return self.respond({'error':'NOT_FOUND'},404)
            except ServiceError as exc: return self.respond({'error':exc.code},404)
            except (ValueError,KeyError,TypeError,ValidationError): return self.respond({'error':'INVALID_REQUEST'},400)
    return ThreadingHTTPServer((host,port),Handler)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8001)
    args=parser.parse_args(); server=make_server(port=args.port)
    print(f'Mock business services listening on http://127.0.0.1:{args.port}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
