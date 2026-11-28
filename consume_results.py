"""Inspect resulting CloudEvents from Kafka. This is a demo observer, not ClaimsService."""
import argparse
import json
from uuid import uuid4
from main import KAFKA_SERVER, OUTPUT_TOPIC

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=1); args=p.parse_args()
    from confluent_kafka import Consumer
    c=Consumer({'bootstrap.servers':KAFKA_SERVER,'group.id':'horica-inspector-'+str(uuid4()),'auto.offset.reset':'earliest','enable.auto.commit':False})
    c.subscribe([OUTPUT_TOPIC]); seen=0
    try:
        while seen<args.count:
            m=c.poll(1)
            if m is None: continue
            if m.error(): raise RuntimeError(str(m.error()))
            print(json.dumps(json.loads(m.value()),indent=2,ensure_ascii=False)); seen+=1
    except KeyboardInterrupt: pass
    finally: c.close()
